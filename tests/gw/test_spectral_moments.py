"""Central resolvents and power moments for a real molecular pole expansion."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw.spectral import reduce_propagator, spectral_moments, spectral_propagator


def _model():
    rng = np.random.default_rng(411)
    return .17, np.sort(rng.normal(size=13)), rng.normal(size=13)*.13


def _matrix(a, d, v):
    h = np.diag(np.r_[a, d])
    h[0, 1:] = h[1:, 0] = v
    return h


def test_full_propagator_matches_dense_and_is_causal():
    a, d, v = _model()
    z = jnp.linspace(-2., 2., 69).reshape(3, 23)+.03j
    h = _matrix(a, d, v)
    expected = np.linalg.inv(np.asarray(z)[..., None, None]*np.eye(len(h))-h)[..., 0, 0]
    direct = jax.jit(spectral_propagator)(a, d, v, z)
    full = jax.jit(reduce_propagator)(a, d, v)
    assert full.rank == len(h) and full.tail_norm < 1.e-13
    assert (direct.imag < 0.).all()
    np.testing.assert_allclose(direct, expected, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(full.evaluate(z), expected, atol=1.e-12, rtol=1.e-12)


@pytest.mark.parametrize("steps", [1, 2, 5])
def test_compressed_rule_matches_first_twice_rank_moments(steps):
    args = _model()
    order = 2*steps-1
    reduced = reduce_propagator(*args, steps=steps)
    assert reduced.rank == steps and reduced.tail_norm > 0.
    h = _matrix(*args)
    h = (h-.1*np.eye(len(h)))/2.
    expected = [np.linalg.matrix_power(h, k)[0, 0] for k in range(order+1)]
    direct = spectral_moments(*args, order, center=.1, scale=2.)
    np.testing.assert_allclose(direct, expected, atol=1.e-14, rtol=1.e-12)
    np.testing.assert_allclose(reduced.moments(order, center=.1, scale=2.),
                               expected, atol=1.e-14, rtol=1.e-12)


@pytest.mark.parametrize("v,expected_rank", [([0., 0., 0., 0.], 1), ([.4, -.2, 0., .6], 3)])
def test_dark_and_degenerate_bath(v, expected_rank):
    args = (.31, jnp.array([.1, .1, 3., -.5]), jnp.array(v))
    z = jnp.array([.1+.01j, .3+.11j])
    reduced = reduce_propagator(*args)
    assert reduced.rank == expected_rank and reduced.tail_norm < 1.e-13
    np.testing.assert_allclose(reduced.evaluate(z), spectral_propagator(*args, z),
                               atol=1.e-12, rtol=1.e-12)
    gradient = jax.grad(lambda x: reduce_propagator(*args[:2], x).evaluate(z).real.sum())
    reference = jax.grad(lambda x: spectral_propagator(*args[:2], x, z).real.sum())
    np.testing.assert_allclose(gradient(args[2]), reference(args[2]), atol=1.e-11)


def test_compressed_branch_live_ad_and_finite_difference():
    a, d, v = _model()
    def loss(t):
        reduced = reduce_propagator(a+t, d-.2*t, v*(1+.15*t), steps=5)
        z = jnp.array([.5+.3j, -.2+.7j])+.1j*t
        return jnp.sum(reduced.evaluate(z).real) + .12*reduced.moments(4)[-1]
    slope = jax.jit(jax.grad(loss))(0.)
    _, jvp = jax.jvp(loss, (0.,), (1.,))
    h = 1.e-6
    fd = (loss(h)-loss(-h))/(2*h)
    np.testing.assert_allclose(jvp, slope, rtol=1.e-11, atol=1.e-11)
    np.testing.assert_allclose(slope, fd, rtol=1.e-8, atol=1.e-8)


def test_input_and_workspace_guards():
    args = _model()
    with pytest.raises(ValueError, match="shape"):
        reduce_propagator(args[0], args[1], args[2][:-1])
    with pytest.raises(ValueError, match="real"):
        spectral_moments(*args[:2], args[2]+1j, 2)
    with pytest.raises(ValueError, match="steps"):
        reduce_propagator(*args, steps=True)
    with pytest.raises(ValueError, match="max_memory"):
        reduce_propagator(*args, max_memory=.0001)
