"""Diagnostics for executed transpose solves, independent of primal success."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import io
from gradscf.scf.autodiff import attach_scf_backward
from gradscf.solvers import LinearSolverConfig, solve_linear


def objective(params):
    # x = A^{-1}p. A is non-symmetric, so the VJP must solve with A.T.
    matrix = jnp.array([[1.5, -0.2], [0.1, 0.8]])
    solution = jnp.linalg.solve(matrix, params)
    root = attach_scf_backward(params, solution=solution, residual=lambda x, p: matrix @ x - p)
    return jnp.sum(root**2)


def test_scf_implicit_adjoint_is_observed_in_a_warm_jit(tmp_path):
    compiled = jax.jit(objective)
    x = jnp.array([.2, -.5])
    expected = jax.value_and_grad(compiled)(x)
    for run in range(2):
        folder = tmp_path / str(run)
        with io.record(folder, verbose=0, ad_verbose=5) as job:
            value, grad = job.value_and_grad(compiled, x)
            np.testing.assert_allclose(value, expected[0], atol=1e-12)
            np.testing.assert_allclose(grad, expected[1], atol=1e-10)
            adjoint, derivative = job.records
            assert adjoint.method == "GMRES"
            assert adjoint.fields["phase"] == "adjoint"
            assert adjoint.parent_id == derivative.key
            assert adjoint.fields["adjoint_converged"]
            assert adjoint.fields["residual_norm"] < 1e-9
            assert adjoint.fields["gmres_attempts"] == 1
            assert len(adjoint.attempt_residuals) == 1
            np.testing.assert_allclose(adjoint.attempt_residuals[0], adjoint.residual_norm, atol=1e-12)
            assert derivative.fields["observed_adjoint_solves"] == 1
            assert derivative.fields["observed_adjoint_converged"]
            # Plain execution after a monitored derivative must be independent.
            jax.grad(compiled)(x).block_until_ready()
            assert len(job.records) == 2
        restored = io.load(folder / "results.h5", key=adjoint.key)
        assert restored.adjoint_converged
        assert io.load(folder / "results.h5").key == derivative.key
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        assert [e["method"] for e in events] == ["GMRES", "value_and_grad"]
    assert "debug_callback" not in str(jax.make_jaxpr(jax.grad(compiled))(x))


def test_unmonitored_and_nested_transforms_remain_quiet(tmp_path):
    x = jnp.array([.2, -.5])
    with io.record(tmp_path, verbose=0, save="none") as job:
        job.value_and_grad(objective, x)
        assert len(job.records) == 1
        assert job.records[0].fields["adjoint_converged"] == "unknown"
        job.ad_verbose = 5
        f = lambda p: job.value_and_grad(objective, p)[1]
        np.testing.assert_allclose(jax.jacfwd(f)(x), jax.hessian(objective)(x), atol=1e-10)
        assert len(job.records) == 1


@pytest.mark.parametrize("method", ["direct", "gmres"])
def test_solve_roles_and_actual_residuals(tmp_path, method):
    a = jnp.array([[2., .4], [.1, 1.]])
    config = LinearSolverConfig(method=method, rtol=1e-10)
    f = lambda b: solve_linear(a, b, config=config).solution
    x = jnp.array([2., 3.])
    c = jnp.array([1., -2.])
    with io.record(tmp_path, verbose=0, ad_verbose=5, save="none") as job:
        _, (g,) = job.vjp(f, (x,), c)
        np.testing.assert_allclose(a.T @ g, c, atol=1e-10)
        rows = [r for r in job.records if r.fields["phase"] == "adjoint"]
        assert len(rows) == 1
        solve = rows[0]
        assert solve.method == method.upper()
        np.testing.assert_allclose(solve.fields["residual_norm"], jnp.linalg.norm(a.T @ g - c),
                                   atol=1e-12)
        assert solve.fields["adjoint_converged"]
        if method == "gmres":
            assert solve.fields["gmres_attempts"] == 1
        else:
            assert "gmres_attempts" not in solve.fields


def test_stalled_transpose_does_not_report_success(tmp_path):
    matrix = jnp.array([[1., 2.], [-2., 1.]])
    config = LinearSolverConfig(method="gmres", restart=1, maxiter=1, rtol=1e-12)
    f = lambda b: solve_linear(matrix, b, config=config).solution
    x = jnp.zeros(2)
    with io.record(tmp_path, verbose=0, ad_verbose=5, save="none") as job:
        value, (g,) = job.vjp(f, (x,), jnp.array([1., 0.]))
        np.testing.assert_array_equal(value, x)
        assert jnp.isnan(g).all()
        rows = [r for r in job.records if r.fields["phase"] == "adjoint"]
        assert len(rows) == 1
        assert not rows[0].fields["adjoint_converged"]
        assert rows[0].fields["gmres_attempts"] == 3
        assert rows[0].gmres_retries == 2
        np.testing.assert_allclose(min(rows[0].attempt_residuals), rows[0].residual_norm, atol=1e-12)
        assert not job.records[-1].fields["gradient_finite"]
        assert not job.records[-1].fields["observed_adjoint_converged"]


def test_real_ccsd_energy_adjoint_and_finite_difference(tmp_path):
    from gradscf import cc
    h = jnp.diag(jnp.array([-1., .4]))
    v = jnp.array([[0., 1.], [1., 0.]])
    eri = jnp.einsum("pq,rs->pqrs", v, v)

    def energy(x):
        result = cc.run_cc(h, x * eri, nocc=1)
        return result.total_energy, {"primal_converged": result.converged}

    def scalar(x):
        return energy(x)[0]

    step = 1e-5
    expected = jax.grad(scalar)(.1)
    fd = (scalar(.1 + step) - scalar(.1 - step)) / (2 * step)
    with io.record(tmp_path, ad_verbose=5, verbose=0, save="summary") as job:
        (_, aux), derivative = job.value_and_grad(energy, .1, has_aux=True, name="CCSD")
    assert aux["primal_converged"] and job.records[-1].fields["primal_converged"]
    assert job.records[-1].fields["observed_adjoint_converged"]
    assert job.records[-1].fields["observed_adjoint_solves"] == 1
    np.testing.assert_allclose(derivative, expected, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(derivative, fd, atol=1e-8, rtol=0.)


def test_higher_response_and_zero_rhs(tmp_path):
    x = jnp.array([.2, -.1])
    with io.record(tmp_path, verbose=0, ad_verbose=5, save="none") as job:
        result = job.hvp(objective, x, x)
        np.testing.assert_allclose(result, jax.hessian(objective)(x) @ x, atol=1e-11)
        assert job.records[-1].fields["observed_adjoint_converged"]
        _, (g,) = job.vjp(objective, (x,), jnp.array(0.))
        np.testing.assert_array_equal(g, jnp.zeros_like(x))
        solve = job.records[-2]
        assert solve.fields["phase"] == "adjoint"
        assert solve.fields["gmres_attempts"] == 0
        assert len(solve.attempt_residuals) == 0
        assert solve.fields["adjoint_converged"]


@pytest.mark.parametrize("method", ["cholesky", "direct", "gmres"])
def test_monitored_multiple_right_hand_sides(tmp_path, method):
    matrix = jnp.array([[2., .2], [.2, 1.]])
    factor = jnp.linalg.cholesky(matrix) if method == "cholesky" else None
    config = LinearSolverConfig(method="gmres" if method == "gmres" else "direct")
    f = lambda b: solve_linear(matrix, b, config=config, cholesky=factor).solution
    x = jnp.arange(6.).reshape(2, 3)
    with io.record(tmp_path, verbose=0, ad_verbose=5, save="none") as job:
        _, (g,) = job.vjp(f, (x,), x)
    np.testing.assert_allclose(matrix.T @ g, x, atol=1e-10)
    assert sum(record.fields["nrhs"] for record in job.records[:-1]) == 3
    assert all(record.method == method.upper() for record in job.records[:-1])
