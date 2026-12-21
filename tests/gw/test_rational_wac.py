"""Finite-width CD-WAC interpolation, pole guards and pullbacks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _rational as rat


def _samples(z):
    return .07/(z**2-(.67-.002j)**2)+.14/(z**2-(1.5-.002j)**2)


def test_batched_even_poles_and_slope():
    nodes = jnp.array([0j, .2j, .6j, 1.j, 1.6j, .8+.002j, 2+.002j])
    amplitudes = jnp.array([[.1, 0., -.3], [.9, 3., 4.]])
    model = jax.jit(rat.fit)(nodes, amplitudes[..., None]*_samples(nodes))
    query = jnp.array([.55+.001j, 1.45+.001j])[:, None]
    value, slope = jax.jit(rat.value_and_slope)(model, query)
    expected, derivative = jax.jvp(_samples, (query,), (jnp.ones_like(query),))
    assert jnp.all(rat.valid(model, query))
    np.testing.assert_allclose(value, amplitudes*expected, rtol=2.e-11, atol=1.e-12)
    np.testing.assert_allclose(slope, amplitudes*derivative, rtol=1.e-10, atol=1.e-11)
    np.testing.assert_allclose(rat.evaluate(model, -query), value, rtol=1.e-14)
    assert jnp.all(model.coefficients[..., 4:] == 0.)


def test_constant_and_coincident_nodes_do_not_poison_neighbors():
    nodes = jnp.array([.2j, .2j*(1.+1.e-15), -.2j, .4j, .7j])
    y = 1./(nodes**2-1.)
    data = jnp.stack([y, y.at[1].add(.05), y*0, y*0+.1])
    model = rat.fit(nodes, data)
    np.testing.assert_array_equal(model.reliable, [True, False, True, True])
    value = rat.evaluate(model, .5)
    np.testing.assert_allclose(value, [-4/3, 0., 0., .1], atol=1.e-12)
    grad = jax.jit(jax.grad(lambda d: rat.evaluate(rat.fit(nodes, d), .5).real.sum()))(data)
    assert jnp.all(jnp.isfinite(grad))
    np.testing.assert_array_equal(grad[1], 0.)
    np.testing.assert_allclose(grad[3].sum(), 1., atol=1.e-12)


def test_pole_guard_and_constant_scalar():
    nodes = jnp.array([.1, .3, .75])
    model = rat.fit(nodes, 1/(nodes**2-1))
    z = jnp.array([.95, 1., 1.+1.e-12j, 1.+.001j, jnp.nan])
    np.testing.assert_array_equal(rat.valid(model, z), [True, False, False, True, False])
    a, b = rat.value_and_slope(model, z)
    assert jnp.all(jnp.isfinite(a)) and jnp.all(jnp.isfinite(b))
    grad = jax.grad(lambda w: rat.evaluate(model, w).real.sum())(z)
    assert jnp.isfinite(grad).all() and grad[-1] == 0.
    bad = nodes.at[1].set(jnp.nan)
    bars = jax.grad(lambda n: rat.evaluate(rat.fit(n, jnp.ones(3)), .3).real)(bad)
    np.testing.assert_array_equal(bars, 0.)
    constant = rat.fit(jnp.array([0]), jnp.array([1]))
    np.testing.assert_allclose(rat.value_and_slope(constant, .7j), [1., 0.])
    with pytest.raises(ValueError):
        rat.fit(nodes, jnp.ones(4))


def test_pullback_through_nodes_samples_and_query():
    # Four generic anchors retain a fixed pivot order under small perturbations.
    nodes = jnp.array([.1j, .28j, .5+.003j, .81+.002j])
    values = _samples(nodes)
    query = jnp.asarray(.74+.01j)
    dn = jnp.array([.01j, .03j, -.013, .027])
    dv = jnp.array([.031, .02j, .07, -.04j])
    dz = jnp.asarray(-.019+.002j)

    def objective(n, f, q):
        value, slope = rat.value_and_slope(rat.fit(n, f), q)
        return (value**2+.01j*slope).real

    args, directions = (nodes, values, query), (dn, dv, dz)
    _, tangent = jax.jit(lambda x, v: jax.jvp(objective, x, v))(args, directions)
    bars = jax.jit(jax.grad(objective, argnums=(0, 1, 2)))(*args)
    pairing = sum(jnp.sum(b*d).real for b, d in zip(bars, directions))
    np.testing.assert_allclose(tangent, pairing, atol=2.e-11, rtol=1.e-10)
    h = 1.e-5
    result = lambda sign: objective(*(a+sign*h*d for a, d in zip(args, directions)))
    np.testing.assert_allclose(tangent, (result(1)-result(-1))/(2*h), rtol=2.e-7, atol=1.e-8)


def test_long_convergents_normalize_before_guarding_the_denominator():
    # Deep poles and a long imaginary tail create very small *unnormalized*
    # denominators even at the well-resolved training frequencies.
    x = np.polynomial.legendre.leggauss(20)[0]
    nodes = np.r_[.5j*(1+x)/(1-x), (np.arange(20)+.5)*.2+.001j]
    poles = np.linspace(.1, 7., 48)-.001j
    strengths = np.random.default_rng(415).normal(size=(8, 48))**2
    data = strengths @ (1/(nodes[None, :]**2-poles[:, None]**2))
    model = jax.jit(rat.fit)(nodes, data)
    assert jnp.all(rat.valid(model, nodes[:, None]))
    np.testing.assert_allclose(rat.evaluate(model, nodes[:, None]).T, data, atol=2.e-8, rtol=1.e-9)
