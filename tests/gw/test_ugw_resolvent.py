"""Bounded full-orbital UGW retarded screening against direct CD, float64 Ha."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _memory, g0w0, poles
from gradscf.gw.polarizability import rho_response_real
from test_ugw_program_reuse import _inputs


def _full(scale=1.):
    return {**_inputs(scale), "orbs": None}


def _compare(actual, expected):
    for name in ("mo_energy", "sigma_qp", "qp_residual", "qp_weight",
                 "qp_on_shell", "qp_linearized", "screening_energy"):
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                   rtol=2e-9, atol=2e-10, equal_nan=True)
    for name in ("converged", "converged_mask", "qp_computed_mask",
                 "qp_candidate_count", "qp_branch_valid"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_full_qp_multiple_candidates_and_failed_roots(monkeypatch):
    calls = []
    original = poles.factor_shifted

    def count(matrix):
        calls.append(matrix.shape)
        return original(matrix)

    monkeypatch.setattr(poles, "factor_shifted", count)
    g0w0._run_ugw_numerics.clear_cache()
    # This stress test compares multiple corrected roots. The strong-coupling
    # roots lie outside the default graphical window.
    for scale in (1., 20., 100.):
        inputs = dict(_full(scale), qp_solver="newton")
        expected = g0w0.g0w0_cd_unrestricted(**inputs)
        actual = g0w0.g0w0_cd_unrestricted(**inputs, resolvent_expansion=True)
        _compare(actual, expected)
        if scale == 20.:
            assert np.max(np.asarray(expected.qp_candidate_count)) > 1
        if scale == 100.:
            assert not bool(expected.converged)
    assert calls == [(4, 4)]  # two alpha and two beta transitions, one shared frame


def test_ill_conditioned_basis_uses_direct_cd(monkeypatch):
    original = poles.factor_shifted
    calls = []

    def invalid(matrix):
        state = original(matrix)
        calls.append(matrix.shape)
        return state._replace(spectral_valid=jnp.array(False), vectors=state.vectors*jnp.nan)

    expected = g0w0.g0w0_cd_unrestricted(**_full())
    monkeypatch.setattr(poles, "factor_shifted", invalid)
    g0w0._run_ugw_numerics.clear_cache()
    try:
        result = g0w0.g0w0_cd_unrestricted(**_full(), resolvent_expansion=True)
        _compare(result, expected)
        assert calls == [(4, 4)]
    finally:
        g0w0._run_ugw_numerics.clear_cache()


def test_ordered_pairs_near_poles_and_degenerate_transition_response():
    # Four equal bare transition energies. The two low-rank auxiliary
    # vectors leave a degenerate dark subspace. PM and MP are independent.
    rng = np.random.default_rng(12)
    left, right = (jnp.asarray(rng.normal(size=(2, 2, 3, 3))*.23) for _ in range(2))
    energies = (jnp.array([-.4, -.4, .6]), jnp.array([-.6, .4, .4]))
    ov = (left[0, :, :2, 2:], left[1, :, :1, 1:])
    index = jnp.arange(3)
    frequency = jnp.array([.99993, 1.00007, 1.054])

    def evaluate(t, projected):
        eta = .001 + t*.003
        channels = tuple((e + t*jnp.arange(3)*.03, b*(1.+.07*t), 1.)
                         for e, b in zip(energies, ov))
        vertices = tuple(dict(b_pm=l*(1.+t), b_mp=r) for l, r in zip(left, right))
        w = frequency + .02*t
        if projected:
            valid, models = poles.spin_retarded_resolvent(channels, vertices, eta)
            result = jnp.stack([poles.screened_w_real_resolvent(model, w, pairs=3+index)
                                for model in models])
            return jnp.where(valid, result, jnp.nan)

        def direct(omega, m):
            pi = sum(rho_response_real(omega, e, b, eta=eta, spin_factor=1.)
                     for e, b, _ in channels)
            wc = jnp.linalg.solve(jnp.eye(2)-pi, pi)
            return jnp.stack([v["b_pm"][:, 1, m] @ wc @ v["b_mp"][:, 1, m] for v in vertices])

        return jax.vmap(direct, out_axes=1)(w, index)

    def values(fast):
        return jax.jvp(lambda t: evaluate(t, fast), (0.,), (1.,))
    actual, tangent = values(True)
    expected, derivative = values(False)
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=1e-10)
    np.testing.assert_allclose(tangent, derivative, rtol=2e-8, atol=2e-9)


def test_qp_and_weight_joint_jvp_vjp(monkeypatch):
    # Independent G and W perturbations, RI factors and finite eta.
    weights = jnp.array([[.1, .3, -.2], [.5, .9, -.1]])
    calls = []
    original = poles.spin_retarded_resolvent

    def trace(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(poles, "spin_retarded_resolvent", trace)
    g0w0._run_ugw_numerics.clear_cache()

    def loss(x, fast):
        args = _full(1.+x[0])
        a, b = args["mo_energy"]
        result = g0w0.g0w0_cd_unrestricted(
            **args, eta=.021+x[5], resolvent_expansion=fast,
            screening_energy=(a.at[2].add(.07+x[1]), b.at[2].add(-.03+x[2])),
            mo_energy_poles=(a.at[1].add(.017+x[3]), b.at[1].add(-.017+x[4])))
        return jnp.sum(weights*(result.mo_energy+.1*result.qp_weight))

    point = jnp.zeros(6)
    direction = jnp.arange(1, 7)*.13
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        projected = lambda x: loss(x, True)
        direct = lambda x: loss(x, False)
        value, jvp = jax.jit(lambda x: jax.jvp(projected, (x,), (direction,)))(point)
        derivative = jax.jit(jax.grad(projected))(point)
        reference, gradient = jax.jit(jax.value_and_grad(direct))(point)
        assert calls
        np.testing.assert_allclose(value, reference, rtol=0., atol=2e-11)
        np.testing.assert_allclose(derivative, gradient, rtol=1e-7, atol=2e-11)
        np.testing.assert_allclose(jvp, gradient @ direction, rtol=1e-7, atol=2e-11)


def test_two_spin_working_memory_and_dimension_limits():
    plan = _memory.GWExecutionPlan(2048., 5_000_000, 10_000_000, 1, 1)
    assert _memory.spin_resolvent_fits(plan, 45, 99, 364)
    assert not _memory.spin_resolvent_fits(plan, 65, 143, 769)
    assert not _memory.spin_resolvent_fits(plan, 80, 143, 760)
    small = _memory.GWExecutionPlan(256., 5_000_000, 10_000_000, 1, 1)
    assert not _memory.spin_resolvent_fits(small, 45, 99, 364)


def test_explicit_request_checks_full_layout_gmres_and_device(monkeypatch):
    from gradscf.solvers import LinearSolverConfig

    monkeypatch.setattr(g0w0, "_run_ugw_numerics", lambda **kw: kw["resolvent_expansion"])

    def selected(**kw):
        return g0w0.g0w0_cd_unrestricted(**{**_full(), **kw}, resolvent_expansion=True)

    assert selected()
    assert not selected(orbs=(0, 1))
    assert not selected(orbs=(1, 0, 2))
    assert not selected(screening_config=LinearSolverConfig(method="gmres"))
    assert not selected(df_factors=np.asarray(_full()["df_factors"]))
    # Override only this module's policy view. No GPU backend is initialized.
    class GPUDefault:
        config = SimpleNamespace(jax_default_device=SimpleNamespace(platform="gpu"))

        def __getattr__(self, name):
            return getattr(jax, name)

    monkeypatch.setattr(g0w0, "jax", GPUDefault())
    assert not selected()


@pytest.mark.parametrize("platforms,expected", [("cpu", True), ("cuda,cpu", False), (None, False)])
def test_tracer_without_default_device_requires_cpu_only_process(monkeypatch, platforms, expected):
    # Exercise the low-level JIT policy without changing process backends.
    monkeypatch.setattr(_memory, "jax", SimpleNamespace(
        core=jax.core, tree=jax.tree, Array=jax.Array,
        config=SimpleNamespace(jax_platforms=platforms)))

    @jax.jit
    def choose(energy):
        return _memory.cpu_resolvent_inputs((energy,), None, allow_traced=True)

    assert bool(choose(jnp.ones(2))) is expected
