"""Batched finite-width AAA on z². All fixtures are deterministic FP64."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _aaa as aaa


def _sample(z):
    return .07/(z**2-(.67-.002j)**2)+.14/(z**2-(1.5-.002j)**2)


def _nodes():
    return jnp.array([.01j, .14j, .25j, .4j, 1j, .3+.003j, .58+.003j,
                      .96+.003j, 1.79+.003j, 2.42+.003j])


def test_batched_poles_and_exact_support_slopes():
    nodes = _nodes()
    amp = jnp.array([[0., .1, 1.], [1., -2., 1.j]])
    model = jax.jit(partial(aaa.fit, degree=5))(nodes, amp[..., None]*_sample(nodes))
    z = jnp.r_[nodes, .13+.004j, .50+.002j, 1.1j][:, None, None]
    values, valid = aaa._query(model, z)
    assert valid.all()
    _, ds = jax.jvp(lambda t: aaa._query(model, t)[0], (z,), (jnp.ones_like(z),))
    _, expected = jax.jvp(_sample, (z,), (jnp.ones_like(z),))
    np.testing.assert_allclose(values, amp*_sample(z), atol=1.e-11, rtol=2.e-10)
    np.testing.assert_allclose(ds, amp*expected, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(aaa._query(model, -z)[0], values, atol=1.e-12)


def test_query_guard_and_colliding_samples():
    z = jnp.array([.2j, -.2j, .4j, .5j, .6j, .8j])
    y = 1/(z**2-1.)
    data = jnp.stack([y, y.at[1].add(.03), y*0., y*0.+.5, y.at[1].set(jnp.nan)])
    model = aaa.fit(z, data, 3)
    vals, good = aaa._query(model, .5)
    np.testing.assert_array_equal(good, [True, False, True, True, False])
    np.testing.assert_allclose(vals, [-4/3, 0., 0., .5, 0.], atol=1.e-11)
    assert not aaa._query(model, 1.)[1][0]
    def loss(d):
        return aaa._query(aaa.fit(z, d, 3), .5)[0].real.sum()
    bars = jax.jit(jax.grad(loss))(data)
    assert jnp.isfinite(bars).all()
    np.testing.assert_array_equal(bars[1], 0.)
    np.testing.assert_array_equal(bars[-1], 0.)
    np.testing.assert_allclose(bars[3].sum(), 1., atol=1.e-11)


@pytest.mark.parametrize("rank", [2, 3])
def test_pullback_nodes_values_and_query(rank):
    z = _nodes()
    # A two-support least-squares approximation and an exact rank-three fit.
    y = _sample(z)
    q = jnp.array(.5+.01j)
    args = (z, y, q)
    perturb = (.01j*z, .017*jnp.sin(z), jnp.asarray(.014-.02j))
    def loss(nodes, vals, query):
        out, valid = aaa._query(aaa.fit(nodes, vals, rank), query)
        return jnp.where(valid, (.3*out**2+.2j*out).real, jnp.nan)
    f, tangent = jax.jit(lambda a, d: jax.jvp(loss, a, d))(args, perturb)
    assert jnp.isfinite(f)
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*args)
    paired = sum(jnp.sum(g*d).real for g, d in zip(grads, perturb))
    np.testing.assert_allclose(paired, tangent, rtol=1.e-9, atol=1.e-11)
    h = 2.e-5
    step = lambda s: loss(*(x+s*h*dx for x,dx in zip(args, perturb)))
    np.testing.assert_allclose((step(1)-step(-1))/(2*h), tangent, rtol=2.e-6, atol=2.e-8)


def test_validation():
    z = _nodes()
    for k in (0, True, 3.5, 6):
        with pytest.raises(ValueError):
            aaa.fit(z, _sample(z), k)


def test_tall_loewner_rank_termination_and_jvp():
    x = jnp.linspace(.1, 2., 16)
    nodes = jnp.r_[1j*x, x+.001j]
    poles = jnp.linspace(.31, .91, 8)-.001j
    strengths = jax.random.normal(jax.random.key(1), (32, 8))
    def exact(t, z):
        return (1+t)*jnp.sum(strengths/(z[..., None]-poles)/(z[..., None]+poles), axis=-1)
    def fit(t):
        return aaa.fit(nodes, exact(t, nodes[:, None]).T, 12)
    model = jax.jit(fit)(0.)
    assert model.reliable.all()
    assert jnp.all(model.weights[..., 9:] == 0.)
    vals, ok = aaa._query(model, nodes[:, None])
    assert ok.all()
    np.testing.assert_allclose(vals, exact(0., nodes[:, None]), atol=2.e-9, rtol=2.e-9)
    query = jnp.asarray(.77j)
    f = lambda t: aaa._query(fit(t), query)[0].real.sum()
    np.testing.assert_allclose(jax.jit(jax.grad(f))(0.), f(0.), atol=1.e-7, rtol=1.e-7)


def test_hvp_with_early_rank_termination():
    # Both the thin QR and the padded SVD must tolerate rank termination.
    x = jnp.linspace(.1, 2., 16)
    nodes = jnp.r_[1j*x, x+.001j]
    def loss(t):
        constant = .1+.01*t
        def data(z):
            p = .67+.2*t-.002j
            return jnp.stack([constant+0.*z, constant+.07/(z**2-p**2)])
        model = aaa.fit(nodes, data(nodes), 5)
        return aaa._query(model, .56+.004j)[0].real.sum()
    gradient = jax.jit(jax.grad(loss))
    hvp = jax.jvp(gradient, (0.,), (1.,))[1]
    h = 1.e-5
    np.testing.assert_allclose(hvp, (gradient(h)-gradient(-h))/(2*h), rtol=2.e-7)
