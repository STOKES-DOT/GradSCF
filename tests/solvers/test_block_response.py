"""Shared block trials, recycled subspaces and implicit derivatives."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import (
    EigenResponseConfig, EigenSolverConfig, LinearOperator, LinearSolverConfig,
    solve_hermitian, solve_linear, solve_rpa,
)

BLOCK = LinearSolverConfig(method="block_gmres", restart=8, maxiter=4, rtol=1.e-10)


def test_one_block_step_shares_the_other_rhs_and_certifies_failure_per_column():
    a = jnp.diag(jnp.array([1., 3., 4., 6.]))
    b = jnp.array([[1., 1.], [1., -1.], [0., 0.], [0., 0.]])
    widths = []

    def apply(x):
        widths.append(x.shape[1])
        return a @ x

    operator = LinearOperator(a.shape, a.dtype, lambda v: a @ v, matmat=apply)
    cfg = replace(BLOCK, maxiter=1, restart=1)
    result = solve_linear(operator, b, config=cfg)
    assert result.converged and widths and set(widths) == {2}
    np.testing.assert_allclose(result.solution, jnp.linalg.solve(a, b), atol=1.e-12)
    # Neither lane alone spans its solution in one Krylov step.
    assert not solve_linear(a, b[:, 0], config=cfg).converged
    mixed = solve_linear(a, b.at[:, 1].set(0.), config=cfg)
    assert not mixed.converged
    assert jnp.isnan(mixed.solution[:, 0]).all()
    np.testing.assert_array_equal(mixed.solution[:, 1], 0.)


def test_recycling_reimages_changed_operator_preserving_jit_jvp_vjp_hessian():
    rng = np.random.default_rng(71)
    a = jnp.asarray(rng.normal(size=(12, 12)) * .09 + np.diag(np.arange(1., 13.)))
    u, v, b = (jnp.asarray(s) for s in rng.normal(size=(3, 12, 3)))
    cfg = replace(BLOCK, recycle_size=6)
    previous = solve_linear(a, b, config=cfg)
    assert previous.converged and previous.recycle.shape == (12, 6)
    assert jnp.linalg.matrix_rank(previous.recycle) == 6
    seed = previous.recycle.at[:, -1].set(jnp.nan)
    seed = seed.at[:, 3].set(seed[:, 1])

    def evaluate(t, dense):
        matrix, rhs = a + t*u@v.T, b + t*v
        if dense:
            x = jnp.linalg.solve(matrix, rhs)
        else:
            x = solve_linear(matrix, rhs, config=cfg, recycle=seed,
                             preconditioner=lambda v: v / jnp.diag(a)).solution
        return jnp.sum(jnp.sin(x))

    def derivatives(dense):
        f = lambda t: evaluate(t, dense)
        return jax.jit(lambda t: jnp.stack((f(t), jax.jacfwd(f)(t),
                                             jax.grad(f)(t), jax.hessian(f)(t))))(.02)
    np.testing.assert_allclose(derivatives(False), derivatives(True), rtol=2.e-9, atol=2.e-10)
    with pytest.raises(ValueError, match="recycle"):
        solve_linear(a, b, config=cfg, recycle=seed[1:])
    with pytest.raises(ValueError, match="memory budget"):
        solve_linear(a, b, config=cfg, max_memory=1.e-4)


@pytest.mark.parametrize("joint", [True, False])
def test_block_hermitian_response_and_second_derivative(joint):
    rng = np.random.default_rng(92)
    a = jnp.diag(jnp.array([1., 1. if joint else 1.3, 2., 3., 4., 5., 7., 9.]))
    da, probe = map(jnp.asarray, rng.normal(size=(2, 8, 8)))
    target = "subspace" if joint else "eigenpairs"

    def loss(t, block):
        out = solve_hermitian(a + t*(da + da.T),
            config=EigenSolverConfig(nroots=3, max_subspace=8, recycle_size=5 if block else 0),
            response=EigenResponseConfig(target=target, linear_config=BLOCK if block else
                                         LinearSolverConfig(method="direct")),
            probes=probe[:, :2] if joint else None)
        if joint:
            return jnp.sum(out.projection * probe[:, :2])
        return jnp.sum((out.vectors.T @ probe[:, :2])**2 * jnp.arange(1., 4.)[:, None])

    def derivatives(block):
        f = lambda t: loss(t, block)
        return jax.jit(lambda t: jnp.stack((jax.grad(f)(t), jax.hessian(f)(t))))(0.)
    expected = derivatives(False)
    assert jnp.all(jnp.abs(expected) > .001)
    np.testing.assert_allclose(derivatives(True), expected, atol=2.e-8, rtol=1.e-8)


def test_block_rpa_isolated_response_and_recycled_images():
    rng = np.random.default_rng(913)
    n = 10
    a = jnp.diag(jnp.linspace(1., 3., n))
    b = .04 * jnp.eye(n)
    da, w = map(jnp.asarray, rng.normal(size=(2, n, n)))

    def evaluate(t, method, size):
        out = solve_rpa(a + t*(da + da.T), b, config=EigenSolverConfig(
            nroots=3, max_subspace=n, gradient_mode="implicit_eigenvector", recycle_size=size),
            response_config=replace(BLOCK, method=method, restart=2*n))
        return jnp.sum(((out.x + out.y).T @ w[:, :2])**2)

    def derivatives(method, size):
        f = lambda t: evaluate(t, method, size)
        return jax.jit(lambda t: jnp.stack((jax.grad(f)(t), jax.jacfwd(f)(t))))(.003)
    expected = derivatives("direct", 0)
    assert jnp.all(jnp.abs(expected) > 1.e-4)
    for method in ("gmres", "block_gmres"):
        np.testing.assert_allclose(derivatives(method, 6), expected, atol=2.e-8, rtol=1.e-8)


def test_search_images_correct_slow_modes_in_one_step():
    # Exactly two slow complementary directions. If the stored operator images
    # are ignored, one Krylov step cannot recover all three denominators.
    from gradscf.solvers import DavidsonSpace
    from gradscf.solvers.eigen.response import attach_spectral_response

    n = 12
    eye = jnp.eye(n)
    d = jnp.array([1., 1.01, 1.04] + [2.]*(n-3))
    v = eye[:, 1:3]
    search = DavidsonSpace(v, d[:, None]*v, jnp.ones(2, bool))
    cfg = replace(BLOCK, maxiter=1, restart=1)
    t = eye[:, :1]

    def derivative(space):
        def frame(s):
            return attach_spectral_response(
                lambda x: d[:, None]*x + s*jnp.sum(x, axis=0, keepdims=True),
                t, config=cfg, search=space)
        return jax.jvp(frame, (0.,), (1.,))[1][:, 0]

    assert jnp.isnan(derivative(None)).any()
    expected = jnp.zeros(n).at[1:].set(1. / (d[0]-d[1:]))
    np.testing.assert_allclose(derivative(search), expected, rtol=1.e-10, atol=1.e-10)


def test_tall_recycle_panel_ignores_dependent_seeds_and_reuses_full_span():
    # The first solution spans two distinct low modes with its Arnoldi trials.
    # The refreshed operator changes the eigenvalues, keeping the same basis.
    n = 1024
    a = jnp.ones(n).at[:2].set(jnp.array([.2, .4]))
    b = jnp.stack((jnp.ones(n), jnp.arange(n)/n), axis=1)

    def run(d, cfg, seed=None):
        op = LinearOperator((n, n), d.dtype, lambda v: d*v, matmat=lambda v: d[:, None]*v)
        return solve_linear(op, b, config=cfg, recycle=seed)

    cfg = replace(BLOCK, recycle_size=6)
    previous = run(a, cfg)
    assert previous.converged
    changed = a.at[:2].add(.03)
    one = replace(cfg, maxiter=1, restart=1)
    assert not run(changed, one).converged
    current = run(changed, one, previous.recycle)
    assert current.converged
    np.testing.assert_allclose(current.solution, b/changed[:, None], atol=1.e-10, rtol=1.e-10)
