"""Mode-A RI panels share static screening and preserve both endpoint derivatives."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gradscf.gw import _ri_panel, qsgw
from gradscf.gw._memory import plan_qsgw
from gradscf.gw._retarded import RetardedBatch
from gradscf.scf.autodiff import SCFDifferentiationConfig
from gradscf.solvers import LinearSolverConfig
from test_qsgw_preconditioner import _inputs as outer_inputs
from test_qsgw_streaming import _array_shapes, _full_reference, _inputs, _with_arrays


def _panel(inputs, width):
    plan = plan_qsgw(inputs["b_mn"], inputs["b_ov"], nw=len(inputs["freqs"]))
    args = (inputs[name] for name in ("b_mn", "b_ov", "mo_energy", "ef", "freqs", "wts", "eta"))
    return qsgw._static_self_energy_kernel(*args, nocc=inputs["nocc"],
                                          plan=replace(plan, ri_panel_size=width))


def test_qsgw_panel_reuses_static_cholesky_and_one_retarded_own_solve(monkeypatch):
    kw = _inputs()
    prepared, own, rhs = [], [], []
    make = _ri_panel.prepare_ri_panel
    action = _ri_panel.ri_action
    zero = qsgw._response_solve_one

    def prepare(channels, eta, *, cholesky=None):
        assert cholesky is not None
        prepared.append(cholesky.shape)
        return make(channels, eta, cholesky=cholesky)

    def apply(state, w, b):
        rhs.append(b.shape)
        return action(state, w, b)

    def solve(frequency, *args, **kwargs):
        own.append(kwargs["right"].shape)
        return zero(frequency, *args, **kwargs)

    def duplicate(*args, **kwargs):
        raise AssertionError("A shared imaginary Wc cannot trigger per-vertex solves")

    monkeypatch.setattr(qsgw, "solve_linear", duplicate)
    monkeypatch.setattr(_ri_panel, "prepare_ri_panel", prepare)
    monkeypatch.setattr(_ri_panel, "ri_action", apply)
    monkeypatch.setattr(qsgw, "_response_solve_one", solve)
    qsgw._static_self_energy_kernel.clear_cache()
    try:
        result = _panel(kw, 3)
        assert prepared == [(5, 5)] and own == [(5, 4)]
        assert rhs and set(rhs) == {(3, 5, 2)}
        np.testing.assert_allclose(result, _full_reference(kw), atol=2.e-12, rtol=1.e-10)
    finally:
        qsgw._static_self_energy_kernel.clear_cache()


def test_qsgw_ri_unequal_vertices_and_coincident_transfer_response():
    kw = _inputs(nw=5)
    # Coincident occupied/occupied and virtual/virtual transfers split at t != 0.
    e = jnp.array([-1.75, -1., .25, 1.])
    direction = jnp.array([.04, -.02, -.01, .03])
    delta = jnp.asarray(np.random.default_rng(421).normal(size=kw["b_mn"].shape))*.01
    weights = jnp.arange(1., 17.).reshape(4, 4) / 16

    def objective(t, panel):
        data = _with_arrays(kw, e+t*direction, kw["b_mn"]+t*delta)
        data["eta"] = .02+.01*t
        potential = _panel(data, 3) if panel else _full_reference(data)
        return jnp.sum(weights*potential)

    def derivatives(t, panel):
        return jax.jvp(jax.value_and_grad(lambda x: objective(x, panel)),
                       (t,), (jnp.ones_like(t),))

    evaluate = jax.jit(derivatives, static_argnums=1)
    actual, oracle = evaluate(0., True), evaluate(0., False)
    np.testing.assert_allclose(actual, oracle, atol=3.e-11, rtol=1.e-8)
    h = 1.e-4
    fd = (objective(h, True)-objective(-h, True))/(2*h)
    np.testing.assert_allclose(actual[0][1], fd, atol=2.e-9, rtol=1.e-6)


def test_qsgw_ri_shape_budget_and_explicit_gmres():
    q, n, no = 1184, 231, 49
    b = jax.ShapeDtypeStruct((q, n, n), jnp.float64)
    ov = jax.ShapeDtypeStruct((q, no, n-no), jnp.float64)
    options = dict(nw=100, max_memory=22500.)
    plan = plan_qsgw(b, ov, retarded_config=RetardedBatch(8), **options)
    assert 1 < plan.ri_panel_size <= n
    assert 8*plan.ri_panel_size*q*n <= 128 << 20
    assert plan.working_bytes + plan.resident_bytes <= 22500 * 800000
    gmres = LinearSolverConfig(method="gmres", restart=4)
    for settings in (dict(screening_config=gmres), dict(retarded_config=gmres)):
        assert not plan_qsgw(b, ov, **options, **settings).ri_panel_size

    # Inspect the actual lowering shape on a small asymmetric model.
    kw = _inputs()
    def loss(factors):
        return jnp.sum(_panel(_with_arrays(kw, kw["mo_energy"], factors), 3)**2)
    for f in (loss, jax.grad(loss)):
        shapes = set(_array_shapes(jax.make_jaxpr(f)(kw["b_mn"])))
        assert not shapes.intersection({(4, 4, 4), (16, 4), (3, 5, 5)})


def test_qsgw_ri_implicit_fock_response(monkeypatch):
    args = outer_inputs()
    ad = SCFDifferentiationConfig(tolerance=1.e-10, max_iter=40, restart=6)
    def loss(t):
        result = qsgw.qsgw_cd_restricted(**dict(args, df_factors=args["df_factors"]*(1.+.03*t)),
                                         differentiation=ad)
        return result.mo_energy[0]+.1*result.mo_coeff[0, 0]**2

    ref = jax.jit(jax.value_and_grad(loss))(0.)
    def planner(*args, **kwargs):
        return replace(plan_qsgw(*args, **kwargs), ri_panel_size=2)
    monkeypatch.setattr(qsgw, "plan_qsgw", planner)
    actual = jax.jit(jax.value_and_grad(loss))(0.)
    np.testing.assert_allclose(actual, ref, atol=2.e-10, rtol=1.e-8)
