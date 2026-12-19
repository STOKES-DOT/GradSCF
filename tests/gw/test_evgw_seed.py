"""Full-space evGW seeds are numerical branch choices, validated by native CD."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw.evgw import evgw_cd_restricted
from gradscf.gw.evgw_seed import evgw_branch_seed
from gradscf.scf.autodiff import SCFDifferentiationConfig


def _inputs():
    energy = np.array([-.6, .7])
    return dict(mo_energy=energy, mo_coeff=np.eye(2), nocc=1,
                df_factors=np.array([[[.16, .08], [.08, .12]], [[.07, -.04], [-.04, .11]]]),
                fock_matrix=np.diag(energy), hcore_matrix=np.diag(energy),
                density_matrix=np.diag([2., 0.]), nw=12)


def test_seed_matches_direct_cd_and_implicit_derivative_of_reconverged_branch():
    kw = _inputs()
    e = kw["mo_energy"]
    seed = evgw_branch_seed(**kw, initial_guess=e)
    config = SCFDifferentiationConfig(tolerance=1.e-10, max_iter=30, restart=10)
    direction = np.array([.04, -.02])

    def energy(t, guess):
        inputs = dict(kw, mo_energy=e + t*direction)
        result = evgw_cd_restricted(**inputs, initial_guess=guess, differentiation=config,
                                    diis_space=4, max_iter=60, tol=1.e-10)
        return result.mo_energy, result.qp_weight, result.qp_residual, result.converged

    forward = jax.jit(energy)
    values, z, residual, done = forward(0., seed)
    assert bool(done) and np.all(np.asarray(z) > 0)
    np.testing.assert_allclose(values, seed, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(residual, 0., atol=1.e-10, rtol=0)

    def tracked(t):
        tracked_seed = evgw_branch_seed(**dict(kw, mo_energy=e + t*direction), previous=seed)
        return forward(t, tracked_seed)[0]

    def observable(t):
        return energy(t, seed)[0]

    step = 1.e-4
    fd = (tracked(step)-tracked(-step))/(2*step)
    _, tangent = jax.jit(lambda t: jax.jvp(observable, (t,), (jnp.ones_like(t),)))(0.)
    weights = jnp.array([.4, -.1])
    grad = jax.jit(jax.grad(lambda t: observable(t) @ weights))(0.)
    np.testing.assert_allclose(tangent, fd, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(grad, fd @ weights, atol=1e-8, rtol=1e-6)
    with pytest.raises(ArithmeticError, match="max_shift"):
        evgw_branch_seed(**kw, previous=seed+.001, max_shift=1.e-6)


@pytest.mark.parametrize("rng_seed, search", [
    (10, {}), (3, dict(backend="direct", max_evaluations=40, points=65)),
])
def test_local_scan_recovers_a_positive_weight_branch(rng_seed, search):
    # Asymmetric level spacing, two occupied levels and four virtual levels.
    e = np.array([-.63, -.38, .22, .74, 1.21, 1.9])
    raw = np.random.default_rng(rng_seed).normal(size=(5, 6, 6))*.17
    kw = dict(mo_energy=e, mo_coeff=np.eye(6), nocc=2,
              df_factors=.5*(raw + raw.transpose(0, 2, 1)), fock_matrix=np.diag(e),
              hcore_matrix=np.diag(e), density_matrix=np.diag([2., 2., 0., 0., 0., 0.]),
              v_mf_matrix=np.zeros((6, 6)), nw=20)
    with pytest.raises(ArithmeticError, match="positive-weight"):
        evgw_branch_seed(**kw, max_sweeps=0, **search)
    with pytest.raises(ArithmeticError, match="positive-weight"):
        evgw_branch_seed(**kw, previous=e, max_shift=1., **search)
    seed = evgw_branch_seed(**kw, **search)
    outcome = evgw_cd_restricted(**kw, initial_guess=seed, tol=1.e-9)
    assert bool(outcome.converged) and outcome.converged_mask.all()
    assert outcome.qp_computed_mask.all() and np.all(np.asarray(outcome.qp_weight) > 0)
    np.testing.assert_allclose(outcome.mo_energy, seed, atol=1.e-9, rtol=0)


def test_seed_rejects_untracked_changes_invalid_layouts_and_tracers():
    inputs = _inputs()
    with pytest.raises(ValueError, match="max_transitions"):
        evgw_branch_seed(**dict(inputs, mo_energy=np.array([-.6, .7, .9])), max_transitions=1)
    with pytest.raises(ValueError, match="memory"):
        evgw_branch_seed(**inputs, max_memory=1.e-6)
    with pytest.raises(ValueError, match="initial_guess"):
        evgw_branch_seed(**inputs, initial_guess=inputs["mo_energy"], previous=inputs["mo_energy"])
    with pytest.raises(ValueError, match="symmetric"):
        evgw_branch_seed(**dict(inputs, df_factors=np.tril(inputs["df_factors"])))
    with pytest.raises(ValueError, match="real"):
        evgw_branch_seed(**dict(inputs, mo_coeff=np.eye(2, dtype=complex)))
    with pytest.raises(ValueError, match="gap"):
        evgw_branch_seed(**dict(inputs, mo_energy=np.array([.7, -.6])))
    with pytest.raises(TypeError, match="host-only"):
        jax.jit(lambda x: evgw_branch_seed(**dict(inputs, mo_energy=x)))(inputs["mo_energy"])


def test_direct_tracking_above_spectral_limit(monkeypatch):
    from gradscf.gw import RetardedBatch, evgw_seed
    monkeypatch.setattr(evgw_seed, "_screen", lambda *a: pytest.fail("spectral path"))
    # 289 transitions with a small auxiliary space; no transition-square matrix.
    n = 34
    e = np.r_[np.linspace(-.79, -.45, 17), np.linspace(.21, .49, 17)]
    raw = np.random.default_rng(981).normal(size=(2, n, n))*.002
    kw = dict(mo_energy=e, mo_coeff=np.eye(n), nocc=17, df_factors=raw + raw.swapaxes(1, 2),
              fock_matrix=np.diag(e), hcore_matrix=np.diag(e), density_matrix=np.zeros((n, n)),
              nw=8, max_memory=32.)
    with pytest.raises(ValueError, match="max_transitions"):
        evgw_branch_seed(**kw, previous=e)
    seed = evgw_branch_seed(**kw, backend="direct", previous=e, max_evaluations=8,
                            retarded_config=RetardedBatch(size=3))
    result = evgw_cd_restricted(**kw, initial_guess=seed, tol=1e-9)
    assert result.qp_computed_mask.all() and result.converged_mask.all()
    assert np.all(np.asarray(result.qp_weight) > 0.)
    np.testing.assert_allclose(result.mo_energy, seed, atol=1.e-9, rtol=0.)


def test_direct_continuation_checks_and_limits():
    kw = _inputs()
    previous = evgw_branch_seed(**kw)
    trial = evgw_branch_seed(**kw, backend="direct", previous=previous+.001)
    np.testing.assert_allclose(trial, previous, atol=1e-9, rtol=0.)
    with pytest.raises(ArithmeticError, match="max_shift"):
        evgw_branch_seed(**kw, previous=previous+.001, backend="direct", max_shift=1e-6)
    with pytest.raises(ValueError, match="memory"):
        evgw_branch_seed(**kw, backend="direct", max_memory=1e-6)
    with pytest.raises(ValueError, match="gap"):
        evgw_branch_seed(**kw, backend="direct", initial_guess=previous[::-1])
    with pytest.raises(ValueError, match="backend"):
        evgw_branch_seed(**kw, backend="unsupported")


def test_repair_splits_mask_changes_and_reuses_grid_endpoints():
    from gradscf.gw.evgw_seed import _repair

    calls = []
    def jump(context, indices, x):
        calls.extend(x)
        return np.where(x < 0, -1., 1.), np.ones_like(x)
    trial = np.array([0.])
    np.testing.assert_equal(_repair(None, trial, [0], .1, 4, 1.e-9, jump), trial)
    # Four samples plus the two one-sided limits and the half pole. There
    # must be no Brent refinement across a step.
    assert len(calls) == 7

    calls.clear()
    def continuous(context, indices, x):
        calls.extend(x)
        return x - .073, np.ones_like(x)
    np.testing.assert_allclose(_repair(None, trial, [0], .1, 4, 1.e-9, continuous), [.073])
    assert len(set(calls)) == len(calls)
