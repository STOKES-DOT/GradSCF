"""Ritz padding must follow the active spectrum even with an approximate diagonal."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import EigenSolverConfig, LinearOperator, solve_hermitian


@pytest.mark.parametrize("cutoff", [None, 1.e6])
def test_padding_never_displaces_physical_roots(cutoff):
    values = jnp.arange(3, 11, dtype=jnp.float64)*1.e6
    # The preconditioner is a guess. Even exact trial eigenvectors must
    # not be displaced by artificial roots of the fixed-size search space.
    op = LinearOperator((8, 8), values.dtype, lambda x: values*x,
                        diagonal=jnp.zeros_like(values))
    cfg = EigenSolverConfig(method="davidson", nroots=1, max_subspace=6,
                            maxiter=3, atol=1.e-9, value_min=cutoff)
    solve = lambda seeds: solve_hermitian(op, config=cfg, initial_vectors=seeds)
    r = jax.jit(solve)(jnp.eye(8, dtype=values.dtype)[:, :2])
    np.testing.assert_array_equal(r.raw_present, [True, True])
    np.testing.assert_allclose(r.raw_values, values[:2], rtol=1.e-14)
    assert r.converged[0] and r.response_valid[0]
