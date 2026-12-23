"""Harmonic thermal packets in electron-mass atomic units and state sampling."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import Boltzmann, physical_constants

from gradscf.dynamic.models import Gaussian
from gradscf.dynamic.sampling import ThermalWigner, sample_states

KEY = jax.random.key(92)
KB = Boltzmann / physical_constants["Hartree energy"][0]


def test_zero_point_limit_and_temperature_gradient():
    center, w, mass = np.array([.4, -.1]), np.array([.003, .02]), np.array([7., 11.])
    ref = Gaussian(center, np.zeros(2), 1/np.sqrt(2*mass*w)).sample(KEY, 200)
    for t in (0., 1.e-12):
        actual = ThermalWigner(center, w, mass, t).sample(KEY, 200)
        np.testing.assert_allclose(actual, ref, rtol=1.e-14, atol=1.e-14)

    def kinetic(t):
        _, p = ThermalWigner(center, w, mass, t).sample(KEY, 512)
        return .5*jnp.mean(jnp.sum(p*p/mass, axis=1))

    derivative = jax.jit(jax.grad(kinetic))
    assert derivative(0.) == 0.
    step = .01
    fd = (kinetic(500.+step)-kinetic(500.-step))/(2*step)
    np.testing.assert_allclose(derivative(500.), fd, atol=1.e-13, rtol=1.e-8)


def test_mass_weighted_projection_and_equipartition():
    # Stretch along z. Both total linear momentum and the center of mass stay fixed.
    m = np.array([1., 3.])
    center = np.array([[0., 0., -.75], [0., 0., .25]])
    mode = np.array([[[0., 0., np.sqrt(.75)], [0., 0., -.5]]])
    w, temperature = .0001, 10000.
    packet = ThermalWigner(center, [w], m, temperature, modes=mode)
    q, p = jax.jit(lambda x: x.sample(KEY, 65536))(packet)
    assert q.shape == p.shape == (65536, 6)
    np.testing.assert_allclose(q[:, 2]+3*q[:, 5], 0., atol=3.e-12)
    np.testing.assert_array_equal(p[:, :2], 0.)
    np.testing.assert_allclose(p[:, 2]+p[:, 5], 0., atol=1.e-14)
    np.testing.assert_allclose(np.mean(np.sum(p**2/packet.mass, axis=1)), KB*temperature, rtol=.025)
    np.testing.assert_allclose(np.mean(np.sum((q-center.ravel())**2*packet.mass*w*w, axis=1)),
                               KB*temperature, rtol=.025)


def test_thermal_input_and_invalid_trace():
    for w in ((0., .1), (-.01, .1)):
        with pytest.raises(ValueError, match="frequencies"):
            ThermalWigner([0., 0.], w, 2., 300.)
    with pytest.raises(ValueError, match="orthonormal"):
        ThermalWigner([0., 0.], [.02, .01], 2., 300., modes=[[1., 0.], [1., 0.]])
    with pytest.raises(ValueError, match="mass"):
        ThermalWigner([0., 0.], [.02, .01], [2., -3.], 300.)
    with pytest.raises(ValueError, match="temperature"):
        ThermalWigner([0., 0.], [.02, .01], 2., -30.)
    draw = jax.jit(lambda w: ThermalWigner([0., 0.], w, 2., 300.).sample(KEY, 2))
    assert np.isnan(draw(jnp.array([.01, -.01]))).all()
    assert np.isnan(draw(jnp.array([.01, jnp.inf]))).all()


def test_initial_electronic_probabilities():
    sample = jax.jit(lambda p: sample_states(KEY, p, 32768))
    p = np.array([0., .24, .66, 0., .1, 0.])
    ids = sample(p)
    assert ids.dtype == jnp.int32 and ids.shape == (32768,)
    np.testing.assert_array_equal(ids, sample(p))
    np.testing.assert_allclose(np.bincount(ids, minlength=len(p))/ids.size, p, atol=.01)
    for invalid in ([0., 0.], [-1., 2.], [.2, .4], [1., jnp.inf]):
        with pytest.raises(ValueError):
            sample_states(KEY, invalid, 2)
        np.testing.assert_array_equal(sample(jnp.array(invalid)), -1)
