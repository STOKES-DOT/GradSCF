"""Batched qsGW endpoint actions and derivatives at coincident transfers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw._memory import plan_qsgw
from gradscf.gw.qsgw import _static_self_energy
from test_qsgw_streaming import _array_shapes, _full_reference, _inputs, _with_arrays


@pytest.mark.parametrize("eta", [0., .02])
def test_equal_transfer_frequencies_keep_independent_tangents(eta):
    # The two active off-diagonal transfers coincide at t=0 and split in
    # opposite directions. The raw left and right RI vertices differ.
    kw = _inputs(eta=eta)
    energy = jnp.array([-1.75, -1., .25, 1.])
    direction = jnp.array([.04, -.02, -.01, .03])
    weights = jnp.arange(1., 17.).reshape(4, 4)

    def value(t, batch):
        inputs = _with_arrays(kw, energy+t*direction, (1.+.1*t)*kw["b_mn"])
        matrix = (_static_self_energy(**inputs, retarded_config=gw.RetardedBatch(size=3))
                  if batch else _full_reference(inputs))
        return jnp.sum(matrix*weights)

    def evaluate(t, batch):
        loss = lambda x: value(x, batch)
        return jax.jvp(jax.value_and_grad(loss), (t,), (jnp.ones_like(t),))

    compiled = jax.jit(evaluate, static_argnums=1)
    actual, oracle = compiled(0., True), compiled(0., False)
    np.testing.assert_allclose(actual, oracle, atol=1.e-10, rtol=1.e-9)
    step = 1.e-4
    fd = (value(step, True)-value(-step, True))/(2*step)
    np.testing.assert_allclose(actual[0][1], fd, atol=1.e-9, rtol=1.e-6)


def test_no_off_diagonal_poles_keeps_one_shared_half_pole_solve(monkeypatch):
    from gradscf.gw import qsgw
    kw = _inputs(nw=5)
    kw.update(nocc=1)
    kw = _with_arrays(kw, jnp.array([-.68, .28]), kw["b_mn"][:, :2, :2])
    expected = _full_reference(kw)
    calls = []
    solve = qsgw._response_solve_one

    def observe(frequency, *args, **kwargs):
        jax.debug.callback(lambda w: calls.append(float(w)), frequency, ordered=True)
        return solve(frequency, *args, **kwargs)

    monkeypatch.setattr(qsgw, "_response_solve_one", observe)
    qsgw._static_self_energy_kernel.clear_cache()
    try:
        matrix = _static_self_energy(**kw, retarded_config=gw.RetardedBatch(size=4))
        np.testing.assert_allclose(matrix, expected, rtol=1e-10, atol=2e-13)
        jax.effects_barrier()
        assert calls == [0.]
    finally:
        qsgw._static_self_energy_kernel.clear_cache()


def test_batched_qsgw_bounds_workspace_and_keeps_streaming_shapes():
    inputs = _inputs()
    b, ov = inputs["b_mn"], inputs["b_ov"]
    naux, nmo, _ = b.shape
    settings = dict(nw=len(inputs["freqs"]), retarded_config=gw.RetardedBatch(size=3))
    large = plan_qsgw(b, ov, **settings)
    budget = (large.resident_bytes + large.working_bytes - 1) / 800_000
    small = plan_qsgw(b, ov, max_memory=budget, **settings)
    assert 0 < small.retarded_batch_size < large.retarded_batch_size == 3
    assert small.resident_bytes + small.working_bytes <= budget * 800_000

    def loss(factors, panel=settings["retarded_config"]):
        kw = _with_arrays(inputs, inputs["mo_energy"], factors)
        return jnp.sum(_static_self_energy(**kw, retarded_config=panel)**2)

    for fn in (loss, jax.grad(loss)):
        shapes = set(_array_shapes(jax.make_jaxpr(fn)(b)))
        assert (nmo, nmo, nmo) not in shapes
        assert (nmo*nmo, nmo) not in shapes
        # The diagonal half-poles must not gather two full copies of the RI tensor.
        assert (nmo, naux, nmo) not in shapes
        # Retarded Pi contracts real and imaginary parts as a two-channel tile.
        assert not any(shape[-2:] == (naux, naux) and np.prod(shape[:-2]) > 3
                       and shape[:-2] != (3, 2) for shape in shapes)
    wide = lambda f: loss(f, gw.RetardedBatch(size=nmo*nmo))
    wide_shapes = set(_array_shapes(jax.make_jaxpr(wide)(b)))
    assert (nmo*nmo, nmo) not in wide_shapes
    assert (nmo*nmo, naux, naux) not in wide_shapes


def test_batched_qsgw_implicit_fock_and_preconditioned_derivative():
    from gradscf.scf.autodiff import SCFDifferentiationConfig
    from test_qsgw_preconditioner import _inputs as trial
    inputs = trial()
    ad = SCFDifferentiationConfig(tolerance=1.e-10, max_iter=40, restart=6)

    def objective(scale, panel):
        kw = dict(inputs, df_factors=scale*inputs["df_factors"])
        state = gw.qsgw_cd_restricted(**kw, differentiation=ad,
                                     response_preconditioner=True,
                                     retarded_config=panel)
        return state.mo_energy[0] + .1*state.mo_coeff[0, 0]**2

    run = jax.jit(jax.value_and_grad(objective), static_argnums=1)
    expected = run(1., None)
    actual = run(1., gw.RetardedBatch(size=2))
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)
