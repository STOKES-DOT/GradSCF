"""Root diagnostics must follow the same selection as the Casida amplitudes."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from gradscf.tddft import casida
from gradscf.tddft.types import TDDFTResult


def _diagonal_solve(scale, *, mode="implicit_eigenvector", nstates=2):
    gaps = scale * jnp.array([.8, 1.1, 1.6, 2.1])
    diagonal = jnp.concatenate([gaps, -gaps])
    return casida.solve_casida_from_tdhf_operator(
        gaps[None, :], lambda rows: rows * diagonal, nstates=nstates,
        davidson_tol=1e-9, tda_gradient_mode=mode,
    )


def test_shared_rpa_diagnostics_sort_and_mask_with_the_physical_roots(monkeypatch):
    def solve(*args, **kwargs):
        return SimpleNamespace(
            values=jnp.array([1.4, -.1, .8, jnp.nan]), x=jnp.eye(4), y=jnp.zeros((4, 4)),
            residual_norms=jnp.array([2e-3, 0., 3e-11, 0.]),
            converged=jnp.array([False, True, True, True]),
            response_valid=jnp.array([False, True, True, True]),
        )

    monkeypatch.setattr(casida, "solve_rpa", solve)
    result = jax.jit(lambda scale: _diagonal_solve(scale, nstates=4))(1.)
    np.testing.assert_allclose(result.excitation_energies, [.8, 1.4, 0., 0.])
    np.testing.assert_allclose(result.residual_norms, [3e-11, 2e-3, np.inf, np.inf])
    np.testing.assert_array_equal(result.root_converged, [True, False, False, False])
    np.testing.assert_array_equal(result.response_valid, [True, False, False, False])
    assert result.converged.shape == () and not result.converged


def test_real_shared_rpa_keeps_scalar_convergence_and_ad():
    run = jax.jit(_diagonal_solve)
    result = run(1.)
    assert result.converged.shape == () and result.converged
    assert result.residual_norms.shape == (2,) and jnp.max(result.residual_norms) < 1e-9
    np.testing.assert_array_equal(result.root_converged, [True, True])
    np.testing.assert_array_equal(result.response_valid, [True, True])
    energies = lambda scale: run(scale).excitation_energies
    tangent = jax.jvp(energies, (1.,), (.5,))[1]
    np.testing.assert_allclose(tangent, [.4, .55], atol=1e-10)
    _, pullback = jax.vjp(energies, 1.)
    np.testing.assert_allclose(pullback(jnp.array([2., -1.]))[0], .5, atol=1e-10)


def test_degenerate_roots_converge_without_valid_individual_response():
    gaps = jnp.array([.8, .8, 1.6, 2.1])
    diagonal = jnp.concatenate([gaps, -gaps])
    result = casida.solve_casida_from_tdhf_operator(
        gaps[None, :], lambda rows: rows * diagonal, nstates=2,
        davidson_tol=1e-9, tda_gradient_mode="implicit_eigenvector",
    )
    assert result.converged
    np.testing.assert_array_equal(result.root_converged, [True, True])
    np.testing.assert_array_equal(result.response_valid, [False, False])


def test_legacy_results_do_not_invent_root_diagnostics():
    result = _diagonal_solve(1., mode="eigenvalue_only")
    legacy = TDDFTResult(result.excitation_energies, result.x_amplitudes,
                          result.y_amplitudes, None, result.converged)
    for value in (legacy, result):
        assert value.converged
        assert value.residual_norms is value.root_converged is value.response_valid is None
