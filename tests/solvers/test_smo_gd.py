"""Structured SMO-GD accepts operator actions and certifies the RPA pencil."""

import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import LinearOperator
from gradscf.solvers.eigen.rpa import solve_dense_rpa


def _problem(complex_input):
    rng = np.random.default_rng(71)
    diagonal = np.linspace(1.0, 3.0, 18)
    left = rng.normal(size=(18, 4))
    right = rng.normal(size=(18, 4))
    if complex_input:
        left = left + 1j * rng.normal(size=left.shape)
        right = right + 1j * rng.normal(size=right.shape)
    a = np.diag(diagonal) + .015 * left @ left.conj().T
    b = .015 * right @ right.T
    return jnp.asarray(a), jnp.asarray(b)


def _residual(a, b, result):
    values, x, y = result.values, result.x, result.y
    return jnp.linalg.norm(
        jnp.concatenate((a @ x + b @ y - x * values,
                         b.conj() @ x + a.conj() @ y + y * values)),
        axis=0,
    )


@pytest.mark.parametrize("complex_input", [False, True])
def test_smo_gd_matrix_free_forward_and_metric(complex_input):
    from gradscf.solvers import solve_smo_gd

    a, b = _problem(complex_input)
    sizes = []

    def operator(matrix):
        def block(vectors):
            sizes.append(vectors.shape[1])
            return matrix @ vectors
        return LinearOperator(matrix.shape, matrix.dtype, lambda x: matrix @ x,
                              diagonal=jnp.diag(matrix), matmat=block)

    result = solve_smo_gd(operator(a), operator(b), nroots=3, atol=1e-9,
                          maxiter=100, max_subspace=12)
    reference, _, _, valid = solve_dense_rpa(a, b, nroots=3)
    assert np.all(valid)
    assert np.all(result.converged)
    assert result.restarts > 0
    assert sizes and max(sizes) < a.shape[0]
    np.testing.assert_allclose(result.values, reference, atol=2e-9, rtol=0)
    np.testing.assert_allclose(result.x.conj().T @ result.x - result.y.conj().T @ result.y,
                               np.eye(3), atol=1e-9)
    np.testing.assert_allclose(result.residual_norms, _residual(a, b, result),
                               atol=1e-12)
    assert np.max(_residual(a, b, result)) <= 1e-9


def test_smo_gd_preserves_genuine_degenerate_complex_modes():
    from gradscf.solvers import solve_smo_gd

    a = jnp.diag(jnp.array([1., 1., 2., 3.])).astype(jnp.complex128)
    b = jnp.diag(.2 * jnp.exp(1j * jnp.arange(4)))
    result = solve_smo_gd(a, b, nroots=2, atol=1e-10)
    np.testing.assert_allclose(result.values, np.full(2, np.sqrt(.96)), atol=1e-10)
    np.testing.assert_allclose(result.x.conj().T @ result.x - result.y.conj().T @ result.y,
                               np.eye(2), atol=1e-10)
    assert np.all(result.converged)


def test_smo_gd_default_guess_accounts_for_diagonal_pairing():
    from gradscf.solvers import solve_smo_gd

    # Ranking only diag(A) gives an invariant starting pair at omega=2.
    # The second transition has a lower physical omega from its coupling.
    a = jnp.diag(jnp.array([2., 3., 4.]))
    b = jnp.diag(jnp.array([0., jnp.sqrt(8.), 0.]))
    result = solve_smo_gd(a, b, atol=1e-10)
    assert np.all(result.converged)
    np.testing.assert_allclose(result.values, [1.], atol=1e-10, rtol=0)


def test_smo_gd_frequencies_are_invariant_to_orbital_phases():
    from gradscf.solvers import solve_smo_gd

    a, b = _problem(True)
    phase = jnp.exp(1j * jnp.linspace(.1, 1.7, a.shape[0]))
    transformed_a = phase.conj()[:, None] * a * phase[None, :]
    transformed_b = phase.conj()[:, None] * b * phase.conj()[None, :]
    original = solve_smo_gd(a, b, nroots=2, atol=1e-9)
    transformed = solve_smo_gd(transformed_a, transformed_b, nroots=2, atol=1e-9)
    assert np.all(original.converged & transformed.converged)
    np.testing.assert_allclose(original.values, transformed.values, atol=1e-10, rtol=0)
    assert np.max(_residual(transformed_a, transformed_b, transformed)) <= 1e-9


def test_smo_gd_unfinished_state_reports_physical_residuals():
    from gradscf.solvers import solve_smo_gd

    a, b = _problem(True)
    result = solve_smo_gd(a, b, nroots=2, maxiter=1, atol=1e-11)
    assert not np.any(result.converged)
    np.testing.assert_allclose(result.residual_norms, _residual(a, b, result),
                               atol=1e-12)


def test_smo_gd_metric_update_matches_direct_projection():
    from gradscf.solvers.eigen.smo_gd import _extend_metric, _project_metric

    rng = np.random.default_rng(27)
    vectors = rng.normal(size=(15, 9)) + 1j * rng.normal(size=(15, 9))
    basis, extension = jnp.asarray(vectors[:, :6]), jnp.asarray(vectors[:, 6:])
    metric = np.asarray(_project_metric(basis))
    retained, _ = np.linalg.qr(rng.normal(size=(6, 4)))
    updated = _extend_metric(retained.T @ metric @ retained, basis @ retained, extension)
    complete = np.column_stack((np.asarray(basis) @ retained, extension))
    np.testing.assert_allclose(updated, (complete.conj().T @ complete).imag,
                               atol=1e-13, rtol=0)


def test_smo_gd_real_initial_block_reuses_a_and_b_between_parities():
    from gradscf.solvers import solve_smo_gd

    a, b = _problem(False)
    calls = {"a": [], "b": []}

    def make_operator(name, matrix):
        def apply(vectors):
            assert not jnp.issubdtype(vectors.dtype, jnp.complexfloating)
            calls[name].append(vectors.shape[1])
            return matrix @ vectors

        return LinearOperator(matrix.shape, matrix.dtype, lambda x: matrix @ x, matmat=apply)

    guess = jnp.eye(a.shape[0], 3)
    result = solve_smo_gd(make_operator("a", a), make_operator("b", b),
                          nroots=3, maxiter=1, initial_vectors=guess)
    assert calls == {"a": [3], "b": [3]}
    assert result.matvec_count == 6
    np.testing.assert_allclose(result.residual_norms, _residual(a, b, result), atol=1e-12)
    assert result.x.dtype == result.y.dtype == jnp.complex128


def test_smo_gd_real_deflates_one_sector_without_losing_ritz_pairs():
    from gradscf.solvers import solve_smo_gd

    h_plus, _ = _problem(False)
    identity = jnp.eye(h_plus.shape[0])
    a, b = .5 * (h_plus + identity), .5 * (h_plus - identity)
    widths = []

    def apply_a(trial):
        widths.append(trial.shape[1])
        return a @ trial

    # For this model H_minus is the identity. The first minus residual
    # vanishes, while the plus sector still needs to expand.
    ao = LinearOperator(a.shape, a.dtype, lambda v: a @ v, matmat=apply_a)
    bo = LinearOperator(b.shape, b.dtype, lambda v: b @ v, matmat=lambda v: b @ v)
    result = solve_smo_gd(ao, bo, nroots=2, atol=1e-9, max_subspace=16,
                          initial_vectors=identity[:, :2])
    assert widths[:2] == [2, 2]
    assert np.all(result.converged)
    np.testing.assert_allclose(result.values, jnp.sqrt(jnp.linalg.eigvalsh(h_plus)[:2]), atol=1e-9, rtol=0)
    assert np.max(_residual(a, b, result)) <= 1e-9


def test_smo_gd_real_operators_accept_complex_guesses():
    from gradscf.solvers import solve_smo_gd

    a, b = _problem(False)
    guess = jnp.eye(a.shape[0], 2) + .02j * jnp.ones((a.shape[0], 2))
    result = solve_smo_gd(a, b, nroots=2, initial_vectors=guess)
    reference, _, _, valid = solve_dense_rpa(a, b, nroots=2)
    assert np.all(valid & result.converged)
    np.testing.assert_allclose(result.values, reference, atol=1e-9, rtol=0)
    assert np.max(_residual(a, b, result)) <= 1e-9
