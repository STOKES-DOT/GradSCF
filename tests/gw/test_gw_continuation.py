"""RI evGW and qsGW continuation is numerical and preserves endpoint response."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw._continuation import continuation_seed
from gradscf.scf.autodiff import SCFDifferentiationConfig


def _inputs():
    e = jnp.array([-.7, .6])
    return dict(mo_energy=e, mo_coeff=jnp.eye(2), nocc=1, hcore_matrix=jnp.diag(e),
                df_factors=jnp.array([[[.16, .08], [.08, .12]], [[.07, -.04], [-.04, .11]]]),
                nw=12, tol=1e-11, damping=.25, max_iter=50)


def test_continuation_bisects_and_retries_without_reusing_failed_trial():
    # First trial at 1/2 fails. After accepting 1/4, a secant predictor is
    # essential to stay inside this corrector's basin for the next step.
    def correct(seed, strength):
        allowed = jnp.where(strength <= .25, .3, .01)
        ok = jnp.abs(seed[0] - strength) < allowed
        return jnp.where(ok, jnp.array([strength]), jnp.array([42.])), ok, jnp.where(ok, 0., 42.)

    value = continuation_seed(jnp.zeros(1), correct, lambda x: jnp.array([.8]),
                              steps=2, tol=1.e-10, method="test")
    np.testing.assert_array_equal(value, [1.])


def test_failure_distinguishes_invalid_slope_from_small_residual():
    with pytest.raises((jax.errors.JaxRuntimeError, ArithmeticError), match="QP slope check"):
        continuation_seed(jnp.zeros(1), lambda x, s: (x, False, 0.),
                          lambda x: x, steps=2, tol=1.e-10, method="evGW")


def test_first_predictor_rejects_a_converged_distant_branch():
    # The direct jump to 1 accepts a remote root by residual alone.
    # Retrying at 1/2 gives a secant that predicts the local root exactly.
    def correct(seed, strength):
        remote = (strength == 1.) & (seed[0] < .75)
        return jnp.where(remote, jnp.array([2.]), jnp.array([strength])), True, 0.

    value = continuation_seed(jnp.zeros(1), correct, lambda x: jnp.array([.5]),
                              steps=1, tol=1.e-10, method="test")
    np.testing.assert_array_equal(value, [1.])


@pytest.mark.parametrize("method", ["evgw", "qsgw"])
@pytest.mark.parametrize("mode,start", [
    ("coupling", None), ("arclength", None), ("arclength", .02)])
def test_full_coupling_matches_native_ad_and_reconverged_finite_difference(method, mode, start):
    inputs = _inputs()
    config = SCFDifferentiationConfig(tolerance=1e-11, max_iter=40)

    def solve(t, track):
        kw = dict(inputs, hcore_matrix=inputs["hcore_matrix"] + t*jnp.array([[.1, .2], [.2, -.03]]),
                  df_factors=inputs["df_factors"] * (1 + .3*t), diis_space=4 if track else 0,
                  continuation_steps=3 if track else 0, differentiation=config if track else None,
                  continuation_method=mode if track else "coupling",
                  continuation_eta=start if track else None,
                  response_preconditioner=track)
        if method == "evgw":
            result = gw.evgw_cd_restricted(**kw, fock_matrix=jnp.diag(inputs["mo_energy"]),
                                           density_matrix=jnp.diag(jnp.array([2., 0.])))
            return result.mo_energy
        result = gw.qsgw_cd_restricted(**kw, tol_density=1e-11)
        occ = result.mo_coeff[:, 0]
        return jnp.array([result.mo_energy[0], 2*occ[0]*occ[1]])

    weights = jnp.array([.7, -.4])
    fun = lambda t: solve(t, True)
    value, tangent = jax.jit(lambda t: jax.jvp(fun, (t,), (jnp.ones_like(t),)))(0.)
    derivative = jax.jit(jax.grad(lambda t: weights @ fun(t)))
    grad = derivative(0.)
    step = 1.e-4
    fd = (solve(step, False) - solve(-step, False))/(2*step)
    np.testing.assert_allclose(value, solve(0., False), rtol=0., atol=3.e-11)
    np.testing.assert_allclose(tangent, fd, atol=2.e-8, rtol=2.e-6)
    np.testing.assert_allclose(grad, weights @ tangent, atol=1.e-10, rtol=1.e-9)
    if mode == "arclength":
        # Differentiate the compiled pullback. The HF anchor and rejected
        # continuation trials must stay outside the nested derivative.
        _, curvature = jax.jvp(derivative, (0.,), (1.,))
        difference = (derivative(step)-derivative(-step))/(2*step)
        np.testing.assert_allclose(curvature, difference, atol=1.e-7, rtol=1.e-6)


@pytest.mark.parametrize("bad_z", [-1., jnp.nan])
def test_evgw_retries_a_converged_root_with_invalid_partial_slope(bad_z):
    from gradscf.gw.evgw import _continue_evgw

    base = jnp.array([-2., 1.])

    def residual(energy):
        # The first predicted point x=.5 hits a spurious zero of the full
        # residual. Half a step lands at x=1/3 and predicts x=2/3 next.
        x = energy[0] - base[0]
        return jnp.array([jnp.where(x == .5, 0., .5 * (x - 1.)), 0.])

    def weight(energy):
        return jnp.array([jnp.where(energy[0] == -1.5, bad_z, .8), jnp.nan])

    seed = _continue_evgw(
        base, jnp.array([True, False]), 1, residual, weight, lambda e, s: lambda x: x,
        steps=1, tol=1.e-11, max_iter=60, damping=0., diis_space=0, memory={})
    np.testing.assert_allclose(seed, [-1., 1.], rtol=0., atol=3.e-11)


@pytest.mark.parametrize("mode", ["coupling", "arclength"])
def test_evgw0_continuation_preserves_frozen_orbitals_and_reference_screening(mode):
    kw = _inputs()
    kw.update(fock_matrix=jnp.diag(kw["mo_energy"]), density_matrix=jnp.diag(jnp.array([2., 0.])),
              orbs=(0,), update_w=False)
    result = gw.evgw_cd_restricted(**kw, continuation_steps=2, continuation_method=mode)
    if mode == "arclength":
        path = result.continuation_trace
        assert path.coupling[path.accepted][-1] == 1.
    else:
        assert result.continuation_trace is None
    np.testing.assert_array_equal(result.qp_computed_mask, [True, False])
    np.testing.assert_array_equal(result.screening_energy, kw["mo_energy"])
    assert result.mo_energy[1] == kw["mo_energy"][1]
    assert abs(result.qp_residual[0]) < kw["tol"]
    assert result.qp_weight[0] > 0
    with pytest.raises(ValueError, match="initial_guess"):
        gw.evgw_cd_restricted(**kw, continuation_steps=1, initial_guess=kw["mo_energy"])


def test_unconverged_anchor_or_trajectory_never_returns_a_result():
    kw = dict(_inputs(), max_iter=1, continuation_steps=2)
    with pytest.raises((jax.errors.JaxRuntimeError, ArithmeticError), match="exchange anchor"):
        gw.qsgw_cd_restricted(**kw)
    with pytest.raises((jax.errors.JaxRuntimeError, ArithmeticError), match="evGW continuation"):
        gw.evgw_cd_restricted(**kw, fock_matrix=jnp.diag(kw["mo_energy"]),
                              density_matrix=jnp.diag(jnp.array([2., 0.])))


@pytest.mark.parametrize("steps", [-1, True, 2.5])
def test_invalid_continuation_steps(steps):
    kw = dict(_inputs(), continuation_steps=steps)
    with pytest.raises(ValueError, match="continuation_steps"):
        gw.qsgw_cd_restricted(**kw)
    with pytest.raises(ValueError, match="continuation_steps"):
        gw.evgw_cd_restricted(**kw, fock_matrix=jnp.diag(kw["mo_energy"]),
                              density_matrix=jnp.diag(jnp.array([2., 0.])))
