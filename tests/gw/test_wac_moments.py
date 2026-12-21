"""High-frequency and positive-frequency checks for finite-width CD-WAC."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _wac_moments as moments
from gradscf.gw._wac import dielectric


@pytest.mark.parametrize("spin", [False, True])
def test_moment_ri_and_four_center_match_shifted_response(spin):
    # Distinct left and right vectors check ordering rather than positivity.
    left, right = jnp.asarray(np.random.default_rng(77).normal(size=(2, 3, 4, 2)))
    b = jnp.asarray(np.random.default_rng(11).normal(size=(4, 1, 2)))*.15
    eta = .017

    def compute(x):
        e = jnp.array([-.4, .3, .6]) + x*jnp.array([.02, .03, -.01])
        v = b*(1+x)
        if spin:
            channels = (((e[:1], e[1:]), v, 1.), (e*1.2, b, 1.))
            # Four-center UGW folds 1/sqrt(2) into each spin vertex.
            ov = jnp.concatenate((v[:, 0], b[:, 0]), axis=1)/jnp.sqrt(2.)
            gap = jnp.concatenate((e[1:]-e[0], 1.2*(e[1:]-e[0])))
        else:
            channels = ((e, v, 2.),)
            ov = v[:, 0]
            gap = e[1:]-e[0]
        ri = moments.leading(left, right, None, eta, channels=channels)
        ordered = (jnp.einsum("qt,pqg->ptg", ov, side) for side in (left, right))
        four = moments.leading(*ordered, gap, eta)
        # Extrapolate z²W using two imaginary probes without subtracting
        # nearly equal inverses. Compute Wc = epsilon^-1 Pi.
        def probe(z):
            eps = dielectric(z, channels, eta)
            pi = jnp.eye(eps.shape[0])-eps
            return jnp.einsum("pqg,qu,pug->pg", left, jnp.linalg.solve(eps, pi), right)*z**2
        extrapolated = (4*probe(800j)-probe(400j))/3
        return ri, four, extrapolated

    for ri, four, extrapolated in jax.jvp(jax.jit(compute), (.0,), (1.,)):
        np.testing.assert_allclose(ri, four, atol=2.e-13, rtol=1.e-12)
        np.testing.assert_allclose(ri, extrapolated, atol=2.e-9, rtol=2.e-9)


def test_positive_transfer_passivity():
    b = jnp.array([[[.18, .15]], [[.11, -.07]]])
    e = jnp.array([-.3, .35, .5])
    eta = .018
    freqs = jnp.array([0., .1, .55, .7, .97, 5.])
    v = jnp.array([.4, .2])

    def probe(w):
        eps = dielectric(w+1j*eta, ((e, b, 2.),), eta)
        return v@(jnp.linalg.solve(eps, v)-v)

    values = jax.vmap(probe)(freqs)
    assert jnp.all(moments.passive(values, freqs))
    assert not jnp.any(moments.passive(values[1:].conj(), freqs[1:]))
    assert not moments.passive(jnp.nan+0j, 1.)


@pytest.mark.parametrize("aaa", [False, True])
def test_compactified_fit_preserves_tail_values_and_derivative(aaa):
    from gradscf.gw import _rational, _aaa
    method = _aaa if aaa else _rational

    nodes = jnp.array([.1j, .45j, 2j, 10j, .2+.01j, .58+.01j, .9+.01j])
    z = jnp.array([.42+.01j, 1.15+.01j])
    moment = jnp.array([.3-.02j, .1-.01j])
    poles = jnp.array([.67-.01j, .81-.01j])

    def interpolate(t):
        strength = moment*(1+.07*t)
        model_scale = .5+.04*t
        values = strength[:, None]/(nodes**2-poles[:, None]**2)
        grid, sample = moments.samples(nodes, values, strength, model_scale)
        assert grid.shape == (nodes.size+1,)
        fitted = method.fit(grid, sample, 2) if aaa else method.fit(grid, sample)
        q = z+.03*t
        estimate = method._query(fitted, moments.coordinate(q, model_scale))[0]
        at_zero = method._query(fitted, 0j)[0]
        restored = moments.restore(q, model_scale, estimate, strength, at_zero)
        return restored, strength/(q**2-poles**2)

    for result, direct in jax.jvp(jax.jit(interpolate), (.0,), (1.,)):
        np.testing.assert_allclose(result, direct, atol=1.e-11, rtol=1.e-11)
    # A tag-along constant fit error must not perturb the leading moment.
    far = 1.e7+.01j
    shifted = moments.restore(far, .5, moment+.2, moment, moment+.2)
    np.testing.assert_allclose(far**2*shifted, moment, atol=1.e-13, rtol=1.e-13)


def test_cancellation_rejects_only_the_bad_lane():
    def safe(t):
        z = jnp.array([1.-1j, .1+.1j, jnp.nan, jnp.inf])+t
        r = moments.coordinate(z, jnp.sqrt(2.))
        return jnp.sum(jnp.where(jnp.isfinite(r), r.real, 0.))
    assert not jnp.isfinite(moments.coordinate(1.-1j, jnp.sqrt(2.)))
    assert jnp.isfinite(jax.grad(safe)(0.))
