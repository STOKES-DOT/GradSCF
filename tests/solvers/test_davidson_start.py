"""Transported numerical guesses for real Hermitian and paired RPA Davidson."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import EigenSolverConfig, LinearOperator, solve_hermitian, solve_rpa
from gradscf.solvers.eigen.primal import davidson_start


def _solve(a, b, cfg, previous=None, actions=None):
    def apply(z):
        if actions is not None:
            assert z.shape[1] <= cfg.max_subspace
            jax.debug.callback(actions.append, z.shape[1], ordered=True)
        return a @ z

    op = LinearOperator(a.shape, a.dtype, lambda v: a @ v, diagonal=jnp.diag(a), matmat=apply)
    if b is not None:
        return solve_rpa(op, b, config=cfg, initial_vectors=previous)
    initial = davidson_start(op.diagonal, cfg, previous)
    return solve_hermitian(op, config=cfg, initial_vectors=initial)


@pytest.mark.parametrize("full", [False, True])
def test_transported_frame_reduces_actions_and_preserves_response(full):
    n = 40
    cfg = EigenSolverConfig(nroots=3, max_subspace=18, atol=1.e-9)
    rng = np.random.default_rng(31)
    u, v, r = jnp.asarray(rng.normal(size=(3, n, 6)) * .07)
    a = jnp.diag(jnp.linspace(1., 4., n)) + u @ u.T
    b = v @ v.T if full else None
    old = _solve(a, b, cfg)
    previous = jnp.concatenate([old.x, old.y]) if full else old.vectors
    a = a + 1.e-4 * (r @ r.T)
    cold_actions, warm_actions = [], []
    cold = _solve(a, b, cfg, actions=cold_actions)
    warm = _solve(a, b, cfg, previous, warm_actions)
    jax.effects_barrier()
    assert sum(warm_actions) < sum(cold_actions)
    assert np.all(cold.response_valid & warm.response_valid)
    assert np.max(warm.residual_norms) <= cfg.atol
    np.testing.assert_allclose(warm.values, cold.values, atol=2.e-10, rtol=0)

    def energy(t, guess):
        return _solve(t * a, t * b if full else None, cfg, guess).values.sum()

    physical, seed = jax.jit(jax.grad(energy, argnums=(0, 1)))(1., previous)
    np.testing.assert_allclose(physical, cold.values.sum(), atol=2.e-9, rtol=0)
    np.testing.assert_array_equal(seed, jnp.zeros_like(previous))


@pytest.mark.parametrize("full", [False, True])
def test_stale_exact_roots_cannot_replace_lower_degenerate_pair(full):
    a = jnp.diag(jnp.arange(1., 17.).at[1].set(1.))
    b = jnp.zeros_like(a) if full else None
    cfg = EigenSolverConfig(nroots=2, max_subspace=8, atol=1.e-9)
    wrong = jnp.eye(a.shape[0])[:, -2:]
    if full:
        wrong = jnp.concatenate((wrong, jnp.zeros_like(wrong)))
    solve = jax.jit(lambda guess: _solve(a, b, cfg, guess))
    for initial in (wrong, wrong.at[:, 1].set(wrong[:, 0]), wrong * jnp.nan):
        out = solve(initial)
        assert np.all(out.converged) and not np.any(out.response_valid)
        np.testing.assert_allclose(out.values, [1., 1.], atol=1.e-10, rtol=0)


def test_guarded_shape_contract_and_dense_exclusion():
    a = jnp.eye(8)
    cfg = EigenSolverConfig(nroots=2, max_subspace=6)
    with pytest.raises(ValueError, match="initial_vectors"):
        solve_hermitian(a, config=cfg, initial_vectors=a[:, :2])
    with pytest.raises(ValueError, match="initial_vectors"):
        solve_rpa(a, a, config=cfg, initial_vectors=a[:, :2])
    dense = EigenSolverConfig(method="dense")
    assert davidson_start(jnp.diag(a), dense, a[:, :1]) is None
    with pytest.raises(ValueError, match="only to Davidson"):
        solve_rpa(a, a, config=dense, initial_vectors=jnp.ones((16, 1)))
