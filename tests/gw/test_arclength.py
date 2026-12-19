"""Continuation in the combined state and coupling, including actual folds."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw._arclength import arclength_seed


def cubic(x, strength):
    # Two simple folds, at x=1/3 and 2/3, between lambda=0 and 1.
    return x*(6*x**2-9*x+4)-strength


def test_two_turns_at_fixed_positive_parameter_and_endpoint():
    result, trace = jax.jit(lambda: arclength_seed(
        jnp.zeros(1), cubic, lambda x: jnp.full_like(x, .25),
        steps=12, max_iter=12, tol=1.e-10, method="cubic"))()
    path = trace.coupling[trace.accepted]
    assert np.min(np.diff(path)) < -.01
    assert path[-1] == 1.
    assert np.all(trace.residual[trace.accepted] < 1.e-10)
    np.testing.assert_allclose(result, [1.], atol=1.e-10, rtol=0)


def test_invalid_stage_never_becomes_a_converged_endpoint():
    with pytest.raises((jax.errors.JaxRuntimeError, ArithmeticError), match="physical check on MO 1"):
        arclength_seed(jnp.zeros(1), lambda x, s: x-s, jnp.ones_like,
                       steps=3, max_iter=8, tol=1.e-10, method="test",
                       slope_check=lambda x, s: (.6-s, jnp.int32(0)))


def test_stopped_trajectory_has_no_parameter_derivative():
    def run(a):
        return arclength_seed(jnp.zeros(1), lambda x, s: x-a*s, lambda x: a[None],
                              steps=3, max_iter=8, tol=1.e-10, method="test")[0].sum()
    value, grad = jax.jit(jax.value_and_grad(run))(2.)
    np.testing.assert_allclose([value, grad], [2., 0.], atol=1.e-10, rtol=0)


def test_tiny_fold_requires_a_corrector_even_below_user_tolerance():
    # lambda = 1/2 - 2000*x^2. The first tangent prediction misses the
    # turn by 2e-9, below the ordinary 1e-8 residual gate.
    from gradscf.gw._arclength import _trace_path
    initial = jnp.array([-1.e-6])
    point, count, path = _trace_path(
        initial, lambda x, s: .5 - 2000*x**2 - s, lambda x: -1/(4000*x),
        strength=.5-2.e-9, ds=1.e-6, limit=2, tol=1.e-8, max_iter=6)
    assert count == 2 and path.accepted.all()
    assert (path.iterations > 0).all()
    assert path.coupling[0] > path.coupling[1]
    assert point[0] > 0. and path.residual.max() < 1.e-12


def test_parameter_controls_require_explicit_nominal_steps():
    from gradscf.gw._continuation import check_steps
    with pytest.raises(ValueError, match="positive continuation_steps"):
        check_steps(0, "arclength")
    with pytest.raises(ValueError, match="continuation_method"):
        check_steps(4, "unknown")


def test_prescribed_width_stops_exactly_at_requested_eta():
    from gradscf.gw._continuation import check_steps, path_width
    eta = .001
    start = .02
    check_steps(4, 'arclength', start)
    assert path_width(eta, start, 1.) == eta
    np.testing.assert_allclose(path_width(eta, start, 0.), start)
    derivative = jax.grad(lambda s: path_width(eta, start, s))(.4)
    np.testing.assert_allclose(derivative, eta-start, rtol=1.e-14)
    with pytest.raises(ValueError, match="continuation_eta"):
        check_steps(4, "coupling", start)
    with pytest.raises(ValueError, match="finite"):
        check_steps(4, "arclength", float("nan"))
