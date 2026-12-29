"""Numerical invariants of shared block Krylov solves."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import LinearSolverConfig
from gradscf.solvers.linear.block_gmres import block_gmres, block_gmres_workspace_elements


def test_one_step_uses_cross_rhs_directions_and_recycles_them():
    # Each residual is orthogonal to its own image. Two independent GMRES(1)
    # solves would both stagnate, whereas the block spans the full solution.
    rhs = jnp.eye(128, 2)
    widths = []

    def action(x):
        widths.append(x.shape)
        return x.at[:2].set(jnp.stack((-x[1], x[0])))

    config = LinearSolverConfig(method="block_gmres", restart=1, maxiter=1)
    solution, norms, valid, directions = jax.jit(lambda b: block_gmres(
        action, b, config=config, recycle_size=4))(rhs)
    assert set(widths) == {rhs.shape}
    assert valid.all()
    np.testing.assert_allclose(solution, -action(rhs))
    np.testing.assert_allclose(norms, 0.)
    np.testing.assert_allclose(directions[:, :2] @ (directions[:, :2].T @ rhs), rhs)
    np.testing.assert_allclose(directions[:, 2:], 0.)


@pytest.mark.parametrize("shifted", [False, True])
def test_rank_loss_scaling_right_preconditioning_and_restart(shifted):
    rng = np.random.default_rng(624)
    n = 19
    diagonal = jnp.linspace(1., 3., n)
    a = jnp.diag(diagonal) + jnp.asarray(rng.normal(size=(n, n))) * .04
    b, c = jnp.asarray(rng.normal(size=(2, n)))
    rhs = jnp.stack((b * 1e-16, 0 * b, -b * 1e16, c), axis=1)
    shifts = jnp.array([-.4, .8, .3, .1]) if shifted else None
    metric = jnp.diag(jnp.linspace(.6, 1.3, n))
    config = LinearSolverConfig(method="block_gmres", restart=2, maxiter=20, rtol=1e-11)

    def precondition(x):
        assert x.shape == rhs.shape
        return x / diagonal[:, None]

    solution, norms, valid = jax.jit(lambda y: block_gmres(
        lambda x: a @ x, y, config=config, initial=.2*y, shifts=shifts,
        metric=lambda x: metric @ x, preconditioner=precondition))(rhs)
    assert valid.all()
    for i in range(rhs.shape[1]):
        matrix = a + (shifts[i] * metric if shifted else 0.)
        reference = np.linalg.solve(matrix, rhs[:, i])
        scale = np.linalg.norm(rhs[:, i])
        np.testing.assert_allclose(solution[:, i], reference, atol=scale * 2e-11, rtol=0.)
        np.testing.assert_allclose(norms[i], np.linalg.norm(matrix @ solution[:, i] - rhs[:, i]),
                                   atol=scale * 2e-15)


def test_shifted_dependent_rhs_uses_metric_for_expansion():
    n = 8
    rhs = jnp.ones((n, 2))
    shifts = jnp.array([-.4, .4])
    d = jnp.linspace(-.5, .5, n)[:, None]
    config = LinearSolverConfig(method="block_gmres", restart=n, maxiter=1, rtol=1e-12)
    solution, _, valid = block_gmres(lambda x: x, rhs, config=config,
                                     shifts=shifts, metric=lambda x: d * x)
    assert valid.all()
    np.testing.assert_allclose(solution, rhs / (1. + shifts*d), atol=1e-12, rtol=0.)


def test_breakdown_certifies_each_column_with_the_original_operator():
    rhs = jnp.array([[1., 0., 0.], [0., 1., 0.]])
    config = LinearSolverConfig(method="block_gmres", restart=2, maxiter=2)
    _, norms, valid = block_gmres(lambda x: x.at[1].set(0.), rhs, config=config)
    np.testing.assert_array_equal(valid, [True, False, True])
    np.testing.assert_allclose(norms, [0., 1., 0.])
    _, _, valid = block_gmres(lambda x: jnp.nan*x, jnp.zeros_like(rhs), config=config)
    assert not valid.any()


def test_workspace_grows_linearly_in_operator_dimension():
    for shifted in (False, True):
        small = block_gmres_workspace_elements(1000, 8, 3, shifted=shifted, recycle_size=4)
        large = block_gmres_workspace_elements(2000, 8, 3, shifted=shifted, recycle_size=4)
        assert small < large <= 2 * small


def test_shifted_low_rank_gauges_apply_to_all_trials():
    # Nonorthogonal gauges mix trial vectors across the two RHS.
    rhs = jnp.eye(8, 2)
    u = rhs @ jnp.array([[1., 2.], [2., 1.]])
    left = jnp.stack((u, rhs), axis=-1)
    right = jnp.stack((u, .1*u), axis=-1)
    shifts = jnp.array([.3, -.1])
    config = LinearSolverConfig(method="block_gmres", restart=1, maxiter=1)
    solve = jax.jit(lambda b: block_gmres(lambda x: x, b, config=config,
                                          shifts=shifts, gauges=(left, right)))
    solution, _, valid = solve(rhs)
    assert valid.all()
    for j in range(2):
        matrix = (1.+shifts[j])*np.eye(8) + left[:, j] @ right[:, j].T
        np.testing.assert_allclose(solution[:, j], np.linalg.solve(matrix, rhs[:, j]),
                                   atol=1e-13, rtol=0.)


def test_collinear_shifted_residuals_preserve_arnoldi_orthogonality():
    # Near-dependent image panels amplify roundoff from projecting against
    # history. Deflating columns alone is insufficient without reorthogonalization.
    n, p = 31, 4
    rng = np.random.default_rng(6)
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    a = jnp.asarray((q*np.geomspace(1., 100., n)) @ q.T)
    rhs = jnp.repeat(jnp.asarray(rng.normal(size=(n, p)))[:, :1], p, axis=1)
    config = LinearSolverConfig(method="block_gmres", restart=n, maxiter=1, rtol=1e-11)
    _, norms, valid, basis = block_gmres(
        lambda x: a @ x, rhs, config=config, shifts=jnp.linspace(.02, .3, p),
        recycle_size=12)
    assert valid.all()
    assert norms.max() < 1e-11
    np.testing.assert_allclose(basis.T @ basis, np.eye(12), atol=1e-12, rtol=0.)
