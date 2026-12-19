"""Matrix-free corrections in regular and folded continuation frames."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw._bordered import bordered_step


def test_augmented_step_remains_regular_at_a_simple_fold():
    # At (0, 1) the state derivative vanishes. The weighted border and
    # coupling derivative still give a nonsingular two-dimensional system.
    def residual(x, strength):
        return x**2 + strength - 1.

    def solve(rhs):
        return bordered_step(residual, jnp.array([0., 1.]), jnp.array([2., 0.]),
                             rhs, preconditioner=lambda r: 3.*r, rtol=1.e-11)

    rhs = jnp.array([.3, 1.])
    step, valid, norm = jax.jit(solve)(rhs)
    assert valid and norm < 1.e-12
    np.testing.assert_allclose(step, [.5, .3], atol=1.e-12, rtol=0.)
    jac = jax.jit(jax.jacrev(lambda r: solve(r)[0]))(rhs)
    np.testing.assert_allclose(jac, [[0., .5], [1., 0.]], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("fixed", [False, True])
def test_bordered_jvp_matches_dense_and_runs_in_device_loop(fixed):
    def residual(x, strength):
        return jnp.array([x[0]*x[1] - strength*x[1], x[0] + strength**2])

    point = jnp.array([2., 3., .5])
    border = jnp.array([0., 0., 1.]) if fixed else jnp.array([.1, -.2, .3])
    matrix = jnp.array([[3., 1.5, -3.], [1., 0., 1.], border])
    rhs = jnp.array([.3, -1., .4])

    def run(p, b):
        def body(state):
            step, valid, norm = bordered_step(
                residual, p, None if fixed else border, b, rtol=1.e-10,
                memory=dict(max_memory=2., reserved_bytes=512, operator_min_bytes=256))
            return state[0]+1, step, valid, norm
        return jax.lax.while_loop(lambda state: state[0] < 1, body,
                                  (0, p, False, jnp.inf))[1:]

    step, valid, norm = jax.jit(run)(point, rhs)
    assert valid
    np.testing.assert_allclose(step, np.linalg.solve(matrix, rhs), atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(norm, np.linalg.norm(matrix @ step - rhs), atol=1.e-14)


def test_inconsistent_border_returns_failure_for_retry():
    # A singular preconditioner hides the nonzero first component. The
    # physical equation has zero derivative there and cannot satisfy the RHS.
    step, valid, norm = jax.jit(lambda b: bordered_step(
        lambda x, s: x**2, jnp.array([0., 1.]), None, b,
        preconditioner=jnp.zeros_like, maxiter=1))(jnp.array([1., 0.]))
    assert not valid and jnp.isnan(step).all()
    assert not (norm < 1.e-7)


def test_nan_point_cannot_pass_a_constant_jacobian_check():
    step, valid, _ = bordered_step(lambda x, s: x, jnp.array([jnp.nan, 0.]),
                                   None, jnp.zeros(2))
    assert not valid and jnp.isnan(step).all()
