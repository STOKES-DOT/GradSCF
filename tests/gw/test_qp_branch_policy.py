"""Fixed-G/W molecular branches, in Ha. Independent analytic pole models."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import qp
from gradscf.solvers.nonlinear import ScalarRootConfig


CFG = ScalarRootConfig(method="secant", ftol=1e-10, xtol=1e-10, step_cap=.05)


def dyson(w):
    return w - .05 - .01 / (w - .20)


@pytest.mark.parametrize("method", ["secant", "newton", "hybrid"])
def test_branch_policy_is_independent_of_iteration(method):
    cfg = ScalarRootConfig(method=method, ftol=1e-10, xtol=1e-10)
    reference = jnp.array([.24])
    nearest = qp.solve_quasiparticle_roots(dyson, reference, config=cfg)
    primary = qp.solve_quasiparticle_roots(dyson, reference, config=cfg, policy="largest_weight")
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
                                 occupied=jnp.array([False]), tol=1e-11,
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
            tol=1e-11, policy="largest_weight", diff_mode=mode,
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
            tol=1e-10, policy="largest_weight", diff_mode=mode)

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
            tol=1e-11, policy="largest_weight", diff_mode="explicit",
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
