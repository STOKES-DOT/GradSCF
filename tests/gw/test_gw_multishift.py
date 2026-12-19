"""Certified molecular multishift screening in float64 / complex128."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw.poles import _screened_w_resolvent
from gradscf.solvers.linear import factor_shifted


def _dense(matrix, coupling, shifts):
    def one(s):
        x = jnp.linalg.solve(matrix-s*jnp.eye(matrix.shape[0]), coupling)
        return -4*jnp.sum(coupling*x, axis=0)
    return jax.vmap(one)(shifts)


@pytest.mark.parametrize("paired", [False, True])
def test_shared_resolvent_degenerate_matrix_and_independent_shift_derivatives(paired):
    # Exactly degenerate complex poles and coincident probes. The perturbation
    # mixes the modes and moves the two frequencies in opposite directions.
    pairs = jnp.array([[0, 3, 0], [1, 1, 2]])
    def values(t, reference=False):
        matrix = (1.7-.04j)*jnp.eye(2) + t*jnp.array([[.3, .4j], [.4j, -.1]])
        g = (1.+.2j*t)*jnp.array([[.3, .7, .1, .9], [.5, -.1, .2, .6]])
        shifts = jnp.array([.3, .3, .9]) + .01j + t*jnp.array([.1, -.2, .05])
        if reference:
            result = _dense(matrix, g, shifts)
            return result[jnp.arange(3), pairs] if paired else result
        model = dict(coupling=g, factorization=factor_shifted(matrix))
        if paired:
            return jax.vmap(lambda p: _screened_w_resolvent(model, shifts, p))(pairs)
        return _screened_w_resolvent(model, shifts).reshape(3, -1)

    def derivatives(reference):
        def loss(t):
            out = values(t, reference)
            return jnp.real(jnp.vdot(out, out))
        return (*jax.jvp(lambda t: values(t, reference), (0.,), (1.,)),
                jax.grad(loss)(0.), jax.grad(jax.grad(loss))(0.))

    actual = jax.jit(lambda: derivatives(False))()
    for observed, expected in zip(actual, derivatives(True)):
        np.testing.assert_allclose(observed, expected, rtol=2e-12, atol=2e-12)


def test_uncertified_pole_projection_uses_checked_physical_matrix():
    g = jnp.array([[.3, .7, .1, .9], [.5, -.1, .2, .6]])
    shifts = jnp.array([.1+.2j, .5+.2j])
    matrix = jnp.array([[2.+1j, 1.], [1., 2.-1j]])
    state = factor_shifted(matrix)
    assert not bool(state.spectral_valid)
    bad = state._replace(vectors=state.vectors*jnp.nan, inverse_vectors=state.inverse_vectors*jnp.nan)
    def loss(t):
        value = _screened_w_resolvent(dict(coupling=g*t, factorization=bad), shifts)
        return jnp.real(value.sum())
    expected = jnp.real(_dense(matrix, g, shifts).sum())
    np.testing.assert_allclose(jax.value_and_grad(loss)(1.), (expected, 2*expected), atol=2e-12)

    state = factor_shifted(jnp.diag(jnp.array([1., 2.])))
    stale = state._replace(values=state.values+.1)
    model = dict(coupling=g, factorization=stale)
    for pairs in (None, jnp.array([0, 2])):
        assert jnp.all(jnp.isnan(_screened_w_resolvent(model, shifts, pairs)))
