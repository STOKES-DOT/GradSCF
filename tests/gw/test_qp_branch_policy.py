"""Fixed-G/W molecular branches, in Ha. Independent analytic pole models."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import qp
from gradscf.solvers.nonlinear import ScalarRootConfig


CFG = ScalarRootConfig(method="newton", ftol=1e-10, xtol=1e-10, step_cap=.05)


def dyson(w):
    return w - .05 - .01 / (w - .20)


@pytest.mark.parametrize("scan", [False, True])
def test_branch_policy_is_independent_of_iteration(scan):
    cfg = ScalarRootConfig(method="newton", ftol=1e-10, xtol=1e-10)
    reference = jnp.array([.24])
    nearest = qp.solve_quasiparticle_roots(dyson, reference, config=cfg, scan=scan)
    primary = qp.solve_quasiparticle_roots(dyson, reference, config=cfg, scan=scan,
                                          policy="largest_weight")
    np.testing.assert_allclose(nearest.roots, .25, atol=1e-10)
    np.testing.assert_allclose(nearest.weight, .2, atol=1e-10)
    np.testing.assert_allclose(primary.roots, 0., atol=1e-10)
    np.testing.assert_allclose(primary.weight, .8, atol=1e-10)
    c = primary.candidates
    np.testing.assert_array_equal(c.valid.sum(-1), primary.candidate_count)
    np.testing.assert_allclose(jnp.sort(c.energies[c.valid]), [0., .25], atol=1e-10)
    assert np.all(np.abs(c.residuals[c.valid]) < cfg.ftol)
    assert np.allclose(c.weights[0, c.selected_index[0]], .8)
    assert not c.tracks(nearest.candidates, max_shift=.4)[0]


def test_weak_single_candidate_triggers_search_but_strong_control_does_not():
    def residual(w):
        return jnp.stack([dyson(w[0]), w[1] - .30])
    # All six starting guesses in lane zero are on the high side of .20.
    ref = jnp.array([.26, .33])
    basic = qp.solve_quasiparticle_roots(residual, ref, policy="largest_weight", config=CFG)
    np.testing.assert_allclose(basic.roots, [.25, .30], atol=1e-10)
    scan = qp.QPScan(half_width=.30, points=24, max_brackets=4)
    result = jax.jit(lambda r: qp.solve_quasiparticle_roots(
        residual, r, policy="largest_weight", root_scan=scan, config=CFG))(ref)
    np.testing.assert_array_equal(result.candidates.scanned, [True, False])
    np.testing.assert_array_equal(result.candidate_count, [2, 1])
    np.testing.assert_allclose(result.roots, [0., .30], atol=1e-10)
    np.testing.assert_array_equal(result.candidates.tracks(basic.candidates, max_shift=.01),
                                  [False, True])
    assert np.all(result.converged)


def test_finite_grid_reports_overflow_and_rejects_a_pole_crossing():
    scan = qp.QPScan(half_width=.4, points=26, max_brackets=1)
    result = qp.solve_quasiparticle_roots(dyson, jnp.array([.24]), policy="largest_weight",
                                         root_scan=scan, config=CFG)
    assert result.candidates.truncated[0] and not result.branch_valid[0]
    assert result.candidates.selected_index[0] == -1
    pole = qp.solve_quasiparticle_roots(lambda w: .01/w, jnp.array([.1]),
                                       root_scan=scan, policy="largest_weight", config=CFG)
    assert pole.candidates.scanned[0] and not pole.converged[0]
    assert pole.candidate_count[0] == 0


def test_weight_tie_and_explicit_continuation():
    def residual(w):
        return w - .20 - .01 / (w - .20)
    def select(target=None):
        return qp.solve_quasiparticle_roots(residual, jnp.array([.24]),
                                             target=target, policy="largest_weight", config=CFG)
    equal = select()
    assert equal.candidate_count[0] == 2
    assert not equal.branch_valid[0] and equal.candidates.ambiguous[0]
    assert equal.candidates.selected_index[0] == -1
    near = select(jnp.array([.12]))
    np.testing.assert_allclose(near.roots, .1, atol=1e-10)
    assert near.branch_valid[0] and not near.candidates.ambiguous[0]
    assert not near.candidates.tracks(equal.candidates, max_shift=.1)[0]


def test_tracked_implicit_gradient_and_weight_exchange(monkeypatch):
    # Moving the static part through .20 exchanges the weights of two
    # distinct branches. Their derivatives remain local to each branch.
    monkeypatch.setattr(qp, "sigma_cd", lambda w, ctx: .01/(w-.20))
    ref = jnp.array([.24])
    def solve(base, anchor=None):
        return qp.solve_qp_batch(ref, jnp.atleast_1d(base)-ref, {}, {},
                                 occupied=jnp.array([False]), method="newton", tol=1e-11,
                                 initial_guess=anchor, policy="largest_weight",
                                 return_diagnostics=True)
    plus = solve(.201)[2]
    minus = solve(.199)[2]
    assert not plus.candidates.tracks(minus.candidates, max_shift=.3)[0]
    tracked = solve(.201, minus.roots)[2]
    assert tracked.candidates.tracks(minus.candidates, max_shift=.01)[0]
    assert not solve(.2)[1][0]
    with pytest.raises(ArithmeticError, match="branch ambiguous"):
        jax.jvp(lambda b: solve(b)[0], (.2,), (1.,))
    anchor = solve(.05)[0]
    value = lambda b: solve(b, anchor)[0][0]
    tangent = jax.jvp(value, (.05,), (1.,))[1]
    pullback = jax.vjp(value, .05)[1](jnp.array(1.))[0]
    fd = (value(.05001)-value(.04999))/2e-5
    np.testing.assert_allclose([tangent, pullback, fd], .8, atol=2e-8, rtol=0.)


@pytest.mark.parametrize("mode", ["implicit", "explicit"])
def test_scan_only_root_has_the_physical_derivative(monkeypatch, mode):
    monkeypatch.setattr(qp, "sigma_cd", lambda w, ctx: .01/(w-.20))
    ref = jnp.array([.26])

    def energy(base):
        root, _ = qp.solve_qp_batch(
            ref, jnp.atleast_1d(base)-ref, {}, {}, occupied=jnp.array([False]),
            method="newton", tol=1e-11, policy="largest_weight", diff_mode=mode,
            root_scan=qp.QPScan(half_width=.30, points=24, max_brackets=4))
        return root[0]

    value, grad = jax.jit(jax.value_and_grad(energy))(.05)
    np.testing.assert_allclose([value, grad], [0., .8], atol=2e-9, rtol=0.)


@pytest.mark.parametrize("kwargs", [{"points": 1}, {"points": 2.5}, {"half_width": 0.},
                                   {"weight_threshold": np.nan}, {"max_brackets": 65},
                                   {"max_brackets": True}])
def test_scan_validation(kwargs):
    with pytest.raises(ValueError):
        qp.QPScan(**kwargs)


def test_on_shell_pole_does_not_disqualify_a_weight_ranked_root(monkeypatch):
    # F(reference) diverges, but both true roots have regular local slopes.
    ref = jnp.array([.20])
    nearest = qp.solve_quasiparticle_roots(dyson, ref, config=CFG)
    assert not nearest.converged[0]
    weighted = jax.jit(lambda r: qp.solve_quasiparticle_roots(
        dyson, r, config=CFG, policy="largest_weight"))(ref)
    assert not jnp.isfinite(weighted.on_shell[0])
    assert weighted.candidate_count[0] == 2
    assert weighted.converged[0] and weighted.branch_valid[0]
    np.testing.assert_allclose(weighted.roots, 0., atol=1e-10)
    np.testing.assert_allclose(weighted.weight, .8, atol=1e-10)

    monkeypatch.setattr(qp, "sigma_cd", lambda w, ctx: .01/(w-.20))
    def solve(reference, mode):
        return qp.solve_qp_batch(
            reference, jnp.array([-.15]), {}, {}, occupied=jnp.array([False]),
            method="newton", tol=1e-10, policy="largest_weight", diff_mode=mode)

    assert not solve(ref, "explicit")[1][0]
    energy = lambda p: solve(p, "implicit")[0][0]
    direction = jnp.ones_like(ref)
    tangent = jax.jvp(energy, (ref,), (direction,))[1]
    gradient = jax.jit(jax.grad(energy))(ref)
    np.testing.assert_allclose([tangent, gradient[0]], .8, atol=1e-9, rtol=0.)


def test_explicit_vjp_ignores_a_discarded_seed_on_a_pole(monkeypatch):
    # At reference .25 the displaced seed ref - .05 is exactly singular.
    # A grid interval supplies the accepted root. The other lane selects
    # an ordinary seed and should have the same local derivative.
    monkeypatch.setattr(qp, "sigma_cd", lambda w, ctx: (.01/(w-.20)).astype(jnp.complex128))

    def solve(ref):
        return qp.solve_qp_batch(
            ref, jnp.array([-.20, -.19]), {}, {}, occupied=jnp.array([False, False]),
            method="newton", tol=1e-11, policy="largest_weight", diff_mode="explicit",
            root_scan=qp.QPScan(half_width=.30, points=25, max_brackets=4),
            return_diagnostics=True)

    ref = jnp.array([.25, .24])
    value, done, info = solve(ref)
    assert done.all()
    assert info.candidates.selected_index[0] >= 6
    np.testing.assert_allclose(value, 0., atol=1e-10)
    energy = lambda r: solve(r)[0]
    grad = jax.jit(jax.grad(lambda r: energy(r).sum()))(ref)
    tangent = jax.jvp(energy, (ref,), (jnp.ones_like(ref),))[1]
    fd = (energy(ref + 1e-5) - energy(ref - 1e-5)) / 2e-5
    np.testing.assert_allclose([grad, tangent, fd], .8, atol=2e-8, rtol=0.)


def test_adaptive_newton_skips_only_clear_roots_and_masks_every_extra_trial(monkeypatch):
    # Count actual active CD evaluations, including JVP primals. The first
    # equation is linear, the second converges to a satellite on its first try.
    reference = jnp.array([.3, .24])
    calls = []

    def sigma(w, ctx):
        lane = ctx["p_index"]
        jax.debug.callback(lambda i: calls.append(int(i)), lane, ordered=True)
        return jnp.where(lane == 0, .01, .01/(w-.20)).astype(jnp.complex128)

    monkeypatch.setattr(qp, "sigma_cd", sigma)

    def run(options):
        calls.clear()
        result = jax.jit(lambda r: qp.solve_qp_batch(
            r, jnp.array([0., -.19]), {}, {}, occupied=jnp.zeros(2, bool),
            method="newton", tol=1e-10, policy="largest_weight", root_scan=options,
            return_diagnostics=True))(reference)[2]
        jax.effects_barrier()
        return result, np.bincount(calls)

    baseline, full = run(None)
    result, adaptive = run(qp.QPScan(adaptive=True, points=None))
    np.testing.assert_allclose(result.roots, [.31, 0.], atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.roots, baseline.roots, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(result.candidate_count, [1, 2])
    assert np.all(result.branch_valid) and not np.any(result.candidates.scanned)
    assert result.candidates.energies.shape == (2, 6)
    assert np.isnan(result.candidates.energies[0, 1:]).all()
    assert np.isfinite(result.candidates.energies[1]).all()
    assert adaptive[0] * 3 < full[0] and adaptive[1] == full[1]


@pytest.mark.parametrize("mode", ["implicit", "explicit"])
def test_adaptive_derivatives_and_grid_recovery(monkeypatch, mode):
    # The three lanes need one start, six starts and a grid search respectively.
    monkeypatch.setattr(qp, "sigma_cd", lambda w, ctx: (.01/(w-.20)).astype(jnp.complex128))
    reference = jnp.array([.02, .24, .26])

    def solve(base):
        return qp.solve_qp_batch(
            reference, base-reference, {}, {}, occupied=jnp.zeros(3, bool),
            method="newton", tol=1e-11, policy="largest_weight", diff_mode=mode, return_diagnostics=True,
            root_scan=qp.QPScan(adaptive=True, points=24, half_width=.30, max_brackets=4))

    base = jnp.full((3,), .05)
    values, done, info = jax.jit(solve)(base)
    assert done.all()
    np.testing.assert_allclose(values, 0., atol=1e-10)
    assert np.isnan(info.candidates.energies[0, 1:]).all()
    np.testing.assert_array_equal(info.candidates.scanned, [False, True, True])
    assert info.candidates.selected_index[2] >= 6
    roots = jax.jit(lambda b: solve(b)[0])
    tangent = jax.jit(lambda b: jax.jvp(roots, (b,), (jnp.ones_like(b),))[1])(base)
    gradient = jax.jit(jax.grad(lambda b: roots(b).sum()))(base)
    fd = (roots(base + 1e-5) - roots(base - 1e-5)) / 2e-5
    np.testing.assert_allclose([tangent, gradient, fd], .8, atol=2e-8, rtol=0.)


def test_adaptive_preserves_ambiguity_invalid_initial_guess_and_continuation():
    options = dict(config=CFG, policy="largest_weight", root_scan=qp.QPScan(adaptive=True, points=None))
    reference = jnp.array([.24])
    tied = lambda w: w - .20 - .01 / (w - .20)
    result = qp.solve_quasiparticle_roots(tied, reference, **options)
    assert result.candidates.ambiguous[0] and not result.branch_valid[0]
    failed_seed = qp.solve_quasiparticle_roots(dyson, reference, initial_guess=jnp.array([.2]), **options)
    assert failed_seed.branch_valid[0]
    np.testing.assert_allclose(failed_seed.roots, 0., atol=1e-10)
    tracked = qp.solve_quasiparticle_roots(dyson, reference, target=jnp.array([.25]), **options)
    np.testing.assert_allclose(tracked.roots, .25, atol=1e-10)


def test_adaptive_search_controls():
    with pytest.raises(ValueError, match="adaptive"):
        qp.QPScan(points=None)
    with pytest.raises(TypeError, match="adaptive"):
        qp.QPScan(adaptive=1)
    with pytest.raises(ValueError, match="largest_weight"):
        qp.solve_quasiparticle_roots(dyson, jnp.array([.24]), root_scan=qp.QPScan(adaptive=True))
