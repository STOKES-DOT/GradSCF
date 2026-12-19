"""Independent BSE dipole adjoints share one screened, isolated state."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_full import model

from gradscf import bse
from gradscf.solvers import LinearSolverConfig


def _moments(response_config=None):
    space = bse.make_bse_space(5, 2)
    config = bse.BSEConfig(tda=False, solver="davidson", nroots=1, max_dense=1,
                           conv_tol=1e-11, response_config=response_config)

    @jax.jit
    def moments(energies, factors, dipoles):
        result = bse.run_bse(*energies, factors, space, config=config)
        return bse.transition_dipoles(result, dipoles, space)[0]

    return moments


def test_full_bse_dipole_vjps_match_single_rhs_and_finite_differences():
    qp, screening, factors, dipoles = model()
    inputs = ((qp, screening), factors, dipoles)
    moments = _moments()
    baseline, pullback = jax.vjp(moments, *inputs)
    serial = jax.jit(lambda w: jax.lax.map(pullback, w))(jnp.eye(3))
    value, gradients = jax.jit(
        lambda *args: bse.transition_dipole_response(moments, *args)
    )(*inputs)
    np.testing.assert_allclose(value, baseline, atol=1e-12, rtol=0)
    for partial, expected in zip(jax.tree.leaves(gradients), jax.tree.leaves(serial)):
        np.testing.assert_allclose(partial, expected, atol=1e-10, rtol=1e-9)

    # Include both screening and QP paths, the vertices, and explicit MO dipoles.
    direction = ((.03 * qp, -.05 * screening), .2 * factors, .1 * dipoles)
    def displaced(t):
        mu = moments(*jax.tree.map(lambda x, dx: x + t * dx, inputs, direction))
        return mu * jnp.sign(mu @ baseline)

    fd = (displaced(1e-4) - displaced(-1e-4)) / 2e-4
    tangent = sum(g.reshape(3, -1) @ d.ravel()
                  for g, d in zip(jax.tree.leaves(gradients), jax.tree.leaves(direction)))
    np.testing.assert_allclose(tangent, fd, atol=2e-8, rtol=2e-7)


def test_failed_adjoint_does_not_poison_zero_lane():
    qp, screening, factors, dipoles = model()
    moments = _moments(LinearSolverConfig(restart=1, maxiter=1, rtol=1e-14))
    weights = jnp.array([[1., .2, -.5], [0., 0., 0.]])
    value, ((dq, _), _, _) = jax.jit(
        lambda w: bse.transition_dipole_response(
            moments, (qp, screening), factors, dipoles, cotangents=w)
    )(weights)
    assert np.isfinite(value).all() and np.isnan(dq[0]).any()
    np.testing.assert_array_equal(dq[1], 0.)


@pytest.mark.parametrize("size", [None, 1, 2, 5])
def test_tiled_directions_share_one_primal(size):
    calls = []

    def moment(x):
        calls.append(True)
        return x**2, {"energy": x.sum()}

    x = jnp.array([.1, .2, -.1])
    weights = jnp.array([[1., 2., 3.], [-.2, .1, .7], [0., 0., 0.]])
    value, (dx,), aux = bse.transition_dipole_response(
        moment, x, cotangents=weights, batch_size=size, has_aux=True)
    assert len(calls) == 1
    np.testing.assert_allclose(value, x**2)
    np.testing.assert_allclose(aux["energy"], x.sum())
    np.testing.assert_allclose(dx, weights * (2 * x))


def test_dipole_response_validates_directions():
    x = jnp.ones(3)
    with pytest.raises(ValueError, match="batch_size"):
        bse.transition_dipole_response(jnp.sin, x, batch_size=0)
    with pytest.raises(ValueError, match="cotangents"):
        bse.transition_dipole_response(jnp.sin, x, cotangents=jnp.ones((2, 4)))
    with pytest.raises(ValueError, match="dipole"):
        bse.transition_dipole_response(jnp.sin, x[:2])
