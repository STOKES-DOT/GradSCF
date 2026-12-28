"""Full TD must honor the existing facade's initial-space size control."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import tdscf


@pytest.mark.parametrize("guess_count", [3, 10, np.int64(3)])
def test_full_td_initial_guess_reaches_disconnected_lowest_root(monkeypatch, guess_count):
    # The orbital-gap ordering differs from the screened excitation ordering.
    # A one-vector seed is an invariant subspace with a perfectly converged
    # higher root. Expanding the seed must expose the other symmetry sectors.
    a = jnp.array([1.4, .9, .3])
    b = jnp.array([.1, .1, .05])
    reference = SimpleNamespace(mo_coeff=jnp.eye(4), mo_occ=jnp.array([2., 0., 0., 0.]),
                                mo_energy=jnp.array([0., .2, .4, .6]), nocc=1)

    def operator(rows):
        x, y = rows[:, :3], rows[:, 3:]
        return jnp.concatenate([a*x+b*y, -(b*x+a*y)], axis=1)

    monkeypatch.setattr("gradscf.tddft.casida.gen_tdhf_vind", lambda *args, **kwargs: operator)
    default = tdscf.TDDFT(reference, nstates=1, davidson_tol=1e-11).kernel()
    expanded = tdscf.TDDFT(reference, nstates=1, davidson_tol=1e-11,
                          davidson_initial_guess_count=guess_count).kernel()
    assert bool(default.converged) and bool(expanded.converged)
    np.testing.assert_allclose(default.excitation_energies, np.sqrt(.3**2-.05**2), atol=1e-11)
    np.testing.assert_allclose(expanded.excitation_energies, np.sqrt(.3**2-.05**2), atol=1e-11)
    norm = 2*jnp.sum(expanded.x_amplitudes**2-expanded.y_amplitudes**2)
    np.testing.assert_allclose(norm, 1., atol=1e-12)


@pytest.mark.parametrize("guess_count", [0, -1, 2.5, True, False, np.float64(3), "3"])
def test_full_td_initial_guess_count_rejects_nonpositive_or_noninteger_values(guess_count):
    from gradscf.solvers.eigen.rpa import implicit_differential_davidson_lowest_tdhf

    def operator(rows):
        return jnp.concatenate([rows[:, :1], -rows[:, 1:]], axis=1)

    with pytest.raises(ValueError, match="initial_guess_count must be a positive integer"):
        implicit_differential_davidson_lowest_tdhf(
            operator, nroots=1, size=1, diag=jnp.ones(1),
            initial_guess_count=guess_count,
        )


def _open_shell():
    ref = SimpleNamespace(mo_coeff=jnp.stack([jnp.eye(3)]*2), nocc_alpha=2, nocc_beta=1)
    return ref, jnp.array([[.4], [.2]]), jnp.array([[.6, .8]])


def test_unrestricted_td_initial_guess_reaches_disconnected_beta_root(monkeypatch):
    from gradscf.tddft import unrestricted

    ref, de_a, de_b = _open_shell()
    a = jnp.array([.9, 1.4, .7, .3])
    b = jnp.array([.1, .1, .1, .05])

    def operator(rows):
        x, y = rows[:, :4], rows[:, 4:]
        return jnp.concatenate([a*x+b*y, -(b*x+a*y)], axis=1)

    monkeypatch.setattr(unrestricted, "build_unrestricted_tdhf_operator",
                        lambda *args, **kwargs: (operator, de_a, de_b))
    default = tdscf.TDDFT(ref, nstates=1, davidson_tol=1e-11).kernel()
    expanded = tdscf.TDDFT(ref, nstates=1, davidson_tol=1e-11, davidson_initial_guess_count=4).kernel()
    assert bool(default.converged) and bool(expanded.converged)
    np.testing.assert_allclose(default.excitation_energies, np.sqrt(.3**2-.05**2), atol=1e-11)
    np.testing.assert_allclose(expanded.excitation_energies, np.sqrt(.3**2-.05**2), atol=1e-11)
    norm = jnp.sum(expanded.x_amplitudes_beta**2 - expanded.y_amplitudes_beta**2)
    np.testing.assert_allclose(norm, 1., atol=1e-12)


def test_unrestricted_tda_forwards_both_davidson_controls(monkeypatch):
    from gradscf.tddft import unrestricted

    ref, de_a, de_b = _open_shell()
    diagonal = jnp.concatenate([de_a.ravel(), de_b.ravel()])
    monkeypatch.setattr(unrestricted, "build_unrestricted_tda_operator",
                        lambda *args, **kwargs: (lambda rows: diagonal*rows, diagonal, de_a, de_b))
    solve = unrestricted.solve_hermitian
    counts = []

    def record(*args, config, **kwargs):
        counts.append((config.initial_guess_count, config.max_trial_vectors))
        return solve(*args, config=config, **kwargs)

    monkeypatch.setattr(unrestricted, "solve_hermitian", record)
    controls = dict(davidson_initial_guess_count=4, davidson_max_trial_vectors=2)
    tdscf.TDA(ref, nstates=1, **controls).kernel()
    tdscf.TDDFT(ref, **controls)._build_solver().tda(nstates=1)
    assert counts == [(4, 2), (4, 2)]


def test_unrestricted_tda_preserves_low_gap_directions_in_initial_span(monkeypatch):
    from gradscf.tddft import unrestricted

    # An almost uncoupled state can disappear when random vectors replace
    # every small-gap excitation. Reserve independent columns for both.
    a = jnp.linspace(.28, .94, 32)
    b = jnp.linspace(.29, .89, 27)
    gaps = jnp.concatenate((a, b))
    perturb = jnp.sin(jnp.arange(gaps.size))
    matrix = jnp.diag(gaps) + .00001*jnp.outer(perturb, perturb)
    solve = unrestricted.solve_hermitian
    initial = []

    def inspect(*args, **kwargs):
        initial.append(kwargs.get("initial_vectors"))
        return solve(*args, **kwargs)

    monkeypatch.setattr(unrestricted, "solve_hermitian", inspect)
    result = unrestricted.solve_unrestricted_tda_from_operator(
        a[None], b[None], lambda rows: rows @ matrix, gaps,
        nstates=3, davidson_max_subspace=24, davidson_tol=1.e-9)
    assert initial[0] is not None
    vectors = np.asarray(initial[0])
    assert vectors.shape == (gaps.size, 8)
    exact = np.eye(gaps.size)[:, np.argsort(gaps)[:4]]
    np.testing.assert_allclose(vectors[:, :4], exact, atol=0., rtol=0.)
    assert np.linalg.matrix_rank(vectors) == 8
    assert result.converged
    np.testing.assert_allclose(result.excitation_energies,
                               np.linalg.eigvalsh(matrix)[:3], atol=1e-9, rtol=0.)
