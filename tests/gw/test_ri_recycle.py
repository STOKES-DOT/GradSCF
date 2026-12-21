"""Moving-W spectral preconditioning never freezes the physical gaps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _ri_panel as ri
from gradscf.gw._ev_response import on_shell_model, residual_columns
from gradscf.gw._memory import GWExecutionPlan
from gradscf.gw._ri_recycle import prepare_recycler
from gradscf.gw.freq import scaled_legendre_grid


def _case(spin):
    e = jnp.array([-0.8, -0.31, 0.12, 0.61, 1.15])
    factors = jnp.array(np.random.default_rng(129).normal(size=(5, 5, 5))) * 0.05
    factors = factors + factors.swapaxes(1, 2)

    def vertex(b, n):
        return dict(b_ov=b[:, :n, n:], b_mp=b, b_pm=b)

    counts = (2, 1) if spin else 2
    vertices = (vertex(factors, 2), vertex(0.91 * factors, 1)) if spin else vertex(factors, 2)
    levels = jnp.stack([e, e + 0.03]) if spin else e
    plan = GWExecutionPlan(100.0, 0, 0, 1, 12, ri_panel_size=4)
    data = dict(
        vertices=vertices, grid=scaled_legendre_grid(8), plan=plan, delta_v=jnp.zeros_like(levels)
    )
    return data, counts, levels


@pytest.mark.parametrize("spin", [False, True])
def test_spectral_recycling_updates_gaps_and_refines_against_physical_ri(spin, monkeypatch):
    data, nocc, energy = _case(spin)
    eta = 0.01
    monkeypatch.setattr(ri, "spectral_fits", lambda *args: True)
    recycle = prepare_recycler(data, nocc, eta)
    seed = energy.ravel()
    _, frame = recycle(seed, None)
    counts = jnp.asarray(nocc).reshape(-1, 1)
    virtual = (jnp.arange(5) >= counts).ravel()
    drift = seed + 0.5 * eta * virtual + jnp.linspace(0.0, 0.01 * eta, seed.size)
    panel, reused = jax.jit(recycle)(drift, frame)
    np.testing.assert_array_equal(reused.gaps, frame.gaps)
    np.testing.assert_array_equal(reused.projection, frame.projection)
    assert jnp.min(panel.gaps - frame.gaps) >= 0.49 * eta
    assert 0.49 * eta <= panel.inverse[2] <= 0.52 * eta

    options = dict(nocc=nocc, update_w=True, eta=eta, reference=seed, nw=8)
    direction = jnp.sin(jnp.arange(seed.size) + 0.1)[None, :]

    def compare(x, state):
        err, model = on_shell_model(x, data, panel=state, **options)
        jv = residual_columns(x, direction, data, panel=state, **options)
        return err, model, jv

    measured = jax.jit(compare)(drift, panel)
    expected = jax.jit(compare)(drift, None)
    for actual, oracle in zip(measured, expected):
        np.testing.assert_allclose(actual, oracle, atol=1.0e-10, rtol=1.0e-9)
    h = 1.0e-6

    def residual(x):
        return on_shell_model(x, data, panel=recycle(x, frame)[0], **options)[0]

    fd = (residual(drift + h * direction[0]) - residual(drift - h * direction[0])) / (2 * h)
    np.testing.assert_allclose(measured[2][0], fd, atol=2.0e-8, rtol=1.0e-6)


def test_recycle_guards_and_accumulated_drift(monkeypatch):
    data, nocc, e = _case(False)
    assert prepare_recycler(data, nocc, 0.01) is None
    monkeypatch.setattr(ri, "spectral_fits", lambda *args: True)
    f = prepare_recycler(data, nocc, 0.01)
    _, source = f(e, None)
    first, retained = f(e.at[-1].add(0.0009), source)
    assert first.inverse[2] == 0.0
    np.testing.assert_array_equal(retained.gaps, source.gaps)
    # Each individual displacement fits. The cumulative spread from the
    # actual factorization violates the bound on the third increment.
    rebuilt, frame = f(e.at[-1].add(0.0027), retained)
    np.testing.assert_allclose(frame.gaps, rebuilt.gaps, atol=1.0e-14, rtol=0.0)
    assert rebuilt.inverse[2] == 0.0
    assert not np.array_equal(frame.gaps, source.gaps)
    large, newer = f(e.at[nocc:].add(0.02), source)
    np.testing.assert_array_equal(large.gaps, newer.gaps)
    assert large.inverse[2] == 0.0


def test_rejected_step_does_not_replace_the_accepted_frame():
    from gradscf.gw._adaptive import _correct_on_shell

    seed = jnp.array([-0.5, 0.5])
    target = seed.at[0].add(0.0004)
    visits = []

    def recycle(x, frame):
        if frame is not None:
            jax.debug.callback(lambda y: visits.append(np.array(y)), frame, ordered=True)
        return x, x

    def evaluate(x, *, panel):
        return panel - target, jnp.diag(jnp.array([-1.0, 1.0]))

    def columns(x, axes, *, panel):
        return axes

    x, *rest = _correct_on_shell(
        evaluate, seed, 1, 0.001, 0.3, 1.0e-12, 4, None, columns=columns, recycle=recycle
    )
    jax.effects_barrier()
    # First two rejected, then an exact column refresh and a trial step.
    np.testing.assert_array_equal(np.stack(visits), jnp.tile(seed, (4, 1)))
    assert x[0] > seed[0]


@pytest.mark.parametrize("spin", [False, True])
def test_moving_screen_recycling_preserves_implicit_pullback(spin, monkeypatch):
    from gradscf import gw
    from gradscf.gw import _memory, _adaptive
    from test_gw_outer_response import _inputs, _open_shell_inputs, _AD

    inputs = _open_shell_inputs() if spin else _inputs()
    b = inputs.pop("df_factors")
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted

    def energy(t):
        solution = driver(
            **inputs,
            df_factors=(1.0 + t) * b,
            ev_solver="adaptive",
            update_w=True,
            differentiation=_AD,
            retarded_config=gw.RetardedBatch(4),
        )
        return jnp.sum(solution.mo_energy**2)

    reference = jax.jit(jax.value_and_grad(energy))(0.0)
    monkeypatch.setattr(_memory, "_ri_layout", lambda *a, **kw: (3, 4096))
    monkeypatch.setattr(_adaptive, "_stream_pairs", lambda *args: True)
    monkeypatch.setattr(ri, "spectral_fits", lambda *args: True)
    called = []
    original = ri.spectral_modes

    def record(*args, **kwargs):
        called.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ri, "spectral_modes", record)
    result = jax.jit(jax.value_and_grad(lambda x: energy(x)))(0.0)
    assert called
    np.testing.assert_allclose(result, reference, rtol=2.0e-8, atol=1.0e-10)


def test_recycling_reserves_accepted_frame_during_rebuild(monkeypatch):
    monkeypatch.setattr("gradscf._memory.available_memory_bytes", lambda device: None)
    q, n, no = 1184, 231, 49
    plan = GWExecutionPlan(20900.0, 1903572272, 14696073216, 1, 7623, ri_panel_size=256)
    vertices = dict(
        b_mp=jax.ShapeDtypeStruct((q, n, n), jnp.float64),
        b_ov=jax.ShapeDtypeStruct((q, no, n - no), jnp.float64),
    )
    # A fresh single spectrum fits, but a pending frame and retained
    # accepted frame together would exceed the host-independent budget.
    assert ri.spectral_fits(plan, q, no * (n - no), n * n)
    assert prepare_recycler(dict(plan=plan, vertices=vertices), no, 0.001) is None
    allowed = GWExecutionPlan(
        22500.0, plan.resident_bytes, plan.working_bytes, 1, 7623, ri_panel_size=256
    )
    assert prepare_recycler(dict(plan=allowed, vertices=vertices), no, 0.001) is not None
