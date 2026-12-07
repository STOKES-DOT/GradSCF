"""Finite-temperature local inversion and independent spin-density replay."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit

from gradscf.dft import iks
from test_potential import functions, grid


TEMPERATURE = 3.166811563e-4


def _forward(fock, overlap, counts):
    """Two-orbital oracle: a singly occupied block has midpoint chemical potential."""
    densities = []
    for matrix, count in zip(fock, counts, strict=True):
        values, orbitals = eigh(np.asarray(matrix), np.asarray(overlap))
        occupations = (expit((values.mean() - values) / TEMPERATURE) if count
                       else np.zeros(2))
        densities.append((orbitals * occupations) @ orbitals.T)
    return np.stack(densities)


def _setup():
    overlap = jnp.array([[1.1, .05], [.05, .9]])
    potential = iks.Potential(grid(), overlap, functions, 2, params=.2, layout='uks')
    return overlap, potential


def test_iuks_recovers_fractional_alpha_with_an_empty_beta_channel():
    overlap, potential = _setup()
    known_fock = jnp.stack((-.3 * overlap, jnp.diag(jnp.array([-.13, .27]))))
    correction = potential.matrix(jnp.array([[.003, -.002], [0., 0.]]))
    counts = (1, 0)
    target = iks.Target(_forward(known_fock, overlap, counts), overlap, counts, layout='uks')

    result = iks.iuks(target, potential, known_fock - correction, temperature=TEMPERATURE,
                      weight_exponents=(0,), regularization=0., tolerance=1e-7,
                      gradient_tolerance=1e-9, maxiter=150)

    assert result.valid and result.method == 'iuks' and result.reference.valid
    np.testing.assert_allclose(result.temperature, TEMPERATURE, atol=0., rtol=0.)
    assert result.gap < 1e-9
    np.testing.assert_allclose(result.reference.occupations, [[.5, .5], [0., 0.]], atol=2e-7, rtol=0.)
    np.testing.assert_allclose(np.einsum('ij,sji->s', overlap, result.density), counts, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(_forward(result.fock, overlap, counts), target.density, atol=2e-7, rtol=0.)
    np.testing.assert_allclose(result.density, result.reference.density, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(result.fock[1], known_fock[1], atol=1e-13, rtol=0.)


def test_iuks_recovers_two_gapped_spin_densities_from_a_local_potential():
    overlap, potential = _setup()
    base = jnp.array([[[-.4, .03], [.03, .3]], [[-.2, -.07], [-.07, .22]]])
    known_fock = base + potential.matrix(jnp.array([[.12, -.08], [-.10, .05]]))
    counts = (1, 1)
    target = iks.Target(_forward(known_fock, overlap, counts), overlap, counts, layout='uks')

    result = iks.iuks(target, potential, base, temperature=TEMPERATURE,
                      weight_exponents=(0, 1, 2), regularization=0., tolerance=1e-6,
                      gradient_tolerance=1e-10, maxiter=150)

    assert result.valid and result.reference.integer_occupations and result.gap > .1
    assert np.max(np.asarray(result.spin_density_error)) < 1e-6
    np.testing.assert_allclose(np.einsum('ij,sji->s', overlap, result.density), counts, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(_forward(result.fock, overlap, counts), target.density, atol=1e-5, rtol=0.)


def test_iuks_handles_a_full_and_empty_spin_in_a_single_ao_space():
    provider = replace(grid(), ao_transform=jnp.array([[1.], [0.]]))
    overlap = jnp.array([[1.2]])
    potential = iks.Potential(provider, overlap, functions, 2, params=.2, layout='uks')
    target = iks.Target(jnp.array([[[1./1.2]], [[0.]]]), overlap, (1, 0), layout='uks')
    base = jnp.array([[[-.4]], [[-.3]]])

    result = iks.iuks(target, potential, base)

    assert result.valid and result.projection_rank == 0 and result.iterations == 0
    assert result.gap is None and result.chemical_potential == (None, None)
    np.testing.assert_allclose(result.fock, base, atol=1e-14)
    np.testing.assert_allclose(result.reference.occupations, [[1.], [0.]], atol=1e-14)
