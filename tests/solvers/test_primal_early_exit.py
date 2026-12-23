"""Bounded numerical Davidson loops and the separate explicit AD path."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import EigenSolverConfig, solve_hermitian, solve_rpa
from gradscf.solvers.eigen import davidson, rpa


@pytest.mark.parametrize("full", [False, True])
def test_implicit_solve_skips_the_converged_tail(monkeypatch, full):
    # Count outer loop entries, including any masked no-ops. The workload
    # callback only reports active work and could not detect a padded loop.
    entered = []
    module = rpa if full else davidson
    original = module._run_davidson

    def counted(step, *args, **kwargs):
        def record(i, state):
            jax.debug.callback(entered.append, i, ordered=True)
            return step(i, state)
        return original(record, *args, **kwargs)

    monkeypatch.setattr(module, "_run_davidson", counted)
    cfg = EigenSolverConfig(nroots=2, maxiter=160, atol=1.e-10, seed=11)
    diagonal = jnp.arange(1., 6.)

    def energy(scale):
        a = scale * jnp.diag(diagonal)
        if full:
            return solve_rpa(a, .1*scale*jnp.eye(5), config=cfg).values.sum()
        return solve_hermitian(a, config=cfg).values.sum()

    value, derivative = jax.jit(jax.value_and_grad(energy))(1.)
    jax.effects_barrier()
    np.testing.assert_array_equal(entered, [0])
    expected = np.sqrt(np.array([1., 4.]) - .01).sum() if full else 3.
    np.testing.assert_allclose([value, derivative], expected, atol=1.e-10, rtol=0.)


def test_explicit_iteration_remains_reverse_differentiable():
    # One unconverged Ritz step on the first diagonal guess. The fixed
    # bound protects raw clients differentiating the actual iteration.
    def first(t):
        a = t*jnp.array([[1.1, .1], [.1, 2.1]])
        return davidson._davidson_lowest_symmetric(a, nroots=1, max_iter=1)[0][0]

    np.testing.assert_allclose(jax.jit(jax.grad(first))(1.), 1.1, atol=1.e-13)


@pytest.mark.parametrize("full", [False, True])
def test_mixed_batch_keeps_converged_states_and_their_pullbacks(full):
    n = 8
    diag = jnp.arange(1., n+1)
    v = jnp.linspace(.2, .4, n)
    batch = jnp.stack([jnp.diag(diag), jnp.diag(diag) + jnp.outer(v, v)])
    config = EigenSolverConfig(nroots=2, maxiter=40, atol=1.e-10)
    initial = jnp.eye(n)[:, :3]  # exact only for the first trajectory
    coupling = .05 if full else 0.

    def loss(matrix):
        if full:
            solved = solve_rpa(matrix, coupling*jnp.eye(n), config=config)
        else:
            solved = solve_hermitian(matrix, config=config, initial_vectors=initial)
        return solved.values.sum()

    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(loss)))(batch)
    roots, vectors = np.linalg.eigh(batch)
    omega = np.sqrt(roots[:, :2]**2 - coupling**2)
    expected = np.einsum("bik,bk,bjk->bij", vectors[:, :, :2], roots[:, :2]/omega,
                         vectors[:, :, :2])
    np.testing.assert_allclose(values, omega.sum(axis=1), atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(gradients, expected, atol=1.e-9, rtol=0.)
