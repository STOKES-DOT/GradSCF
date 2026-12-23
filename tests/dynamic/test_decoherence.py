"""Energy-based decoherence on normalized FP64 states, atomic units."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.dynamic.hopping.decoherence import energy_decoherence


def test_multistate_amplitude_decay_phase_and_composition():
    amp = jnp.array([.2, -.3j, .4+.2j, -.1])
    c = amp/jnp.linalg.norm(amp)
    e = jnp.array([-.7, -.2, -.1, .9])
    apply = jax.jit(energy_decoherence)
    out = apply(c, e, 2, .4, 1.3)
    decay = np.exp(-1.3*np.abs(np.asarray(e)-e[2])/(1.+.1/.4))
    ref = np.asarray(c)*decay
    ref[2] = complex(c[2]/abs(c[2])) * np.sqrt(1.-np.sum(abs(ref[[0, 1, 3]])**2))
    np.testing.assert_allclose(out, ref, rtol=1.e-14, atol=1.e-15)
    phases = jnp.exp(1j*jnp.arange(4))
    middle = apply(c*phases, e+1., 2, .4, .65)
    np.testing.assert_allclose(apply(middle, e, 2, .4, .65), out*phases, atol=1.e-14)


def test_zero_kinetic_energy_and_zero_active_phase():
    c = jnp.array([1.+0j, 0j])
    e = jnp.array([0., .7])
    for kinetic, dt, gaps in [(0., .5, e), (.3, 0., e), (.3, .5, e*0)]:
        np.testing.assert_array_equal(energy_decoherence(c, gaps, 1, kinetic, dt), c)
    # Damping that would repopulate an exactly empty active state has
    # no phase-covariant answer. A tiny but nonzero phase is recoverable.
    assert np.isnan(energy_decoherence(c, e, 1, .3, .5)).all()
    small = jnp.array([1.+0j, -1.e-18j])
    out = energy_decoherence(small, e, 1, .3, 1.e-18)
    np.testing.assert_allclose(out[1], -1j*np.sqrt(1.05e-18), atol=1.e-24)


def test_vmap_limits_and_invalid_input():
    c = jnp.array([.6, .8])
    e = jnp.array([0., 1.])
    values = jax.jit(jax.vmap(lambda k: energy_decoherence(c, e, 0, k, .2)))(
        jnp.array([0., .1, 1.e10, -1., jnp.inf]))
    np.testing.assert_allclose(values[:3, 1], .8*np.exp([0., -.1, -.2]), atol=1.e-11, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(values[:3], axis=1), 1., atol=1.e-14)
    assert np.isnan(values[3:]).all()
    assert np.isnan(energy_decoherence(c, e, -1, .3, .5)).all()
    assert np.isnan(energy_decoherence(c, e, 0, .3, .5, constant=-1.)).all()
    assert np.isnan(energy_decoherence(c*2, e, 0, .3, .5)).all()
    np.testing.assert_allclose(energy_decoherence(c, e, 0, 0., .2, constant=0.)[1],
                               .8*np.exp(-.2), atol=1.e-15)
    with pytest.raises(ValueError):
        energy_decoherence(c, e[:1], 0, .3, .5)
