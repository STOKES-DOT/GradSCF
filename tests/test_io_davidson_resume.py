"""Eager symmetric Davidson saves cached operator images and an absolute step."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.io import progress
from gradscf.solvers import EigenSolverConfig, LinearOperator, solve_hermitian


def _problem():
    a = np.random.default_rng(9).normal(size=(40, 40))
    matrix = jnp.asarray(np.diag(np.linspace(0., 10., 40)) + .15 * (a + a.T))
    cfg = EigenSolverConfig(nroots=1, atol=1e-10, maxiter=100, max_subspace=8, collapse_subspace=3)
    return matrix, cfg


def _operator(matrix):
    return LinearOperator(matrix.shape, matrix.dtype, lambda x: matrix @ x,
                          diagonal=jnp.diag(matrix), matmat=lambda x: matrix @ x)


def _actions(events):
    return [(e["iteration"], e["purpose"], e["columns"]) for e in events
            if e["event"] in ("apply_end", "reuse")]


def test_resume_after_thick_restart_reuses_exact_action_history(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    a, config = _problem()
    path = tmp_path / "davidson.progress"
    uninterrupted, first, second = [], [], []
    expected = solve_hermitian(_operator(a), config=config, workload_callback=uninterrupted.append)
    jax.block_until_ready(expected)
    jax.effects_barrier()
    original = progress.write_progress

    def interrupt(filename, **kwargs):
        original(filename, **kwargs)
        if kwargs["step"] == 6:
            raise InterruptedError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(progress, "write_progress", interrupt)
        with pytest.raises(InterruptedError):
            solve_hermitian(_operator(a), config=config, workload_callback=first.append,
                            operator_id="reference", progress_file=path, checkpoint_interval=3)
    jax.effects_barrier()
    assert any(row["event"] == "reuse" for row in first)
    saved = path.read_bytes()
    resumed = solve_hermitian(_operator(a), config=config, workload_callback=second.append,
                              operator_id="reference", resume=path)
    jax.block_until_ready(resumed)
    jax.effects_barrier()
    assert path.read_bytes() == saved
    assert _actions(first + second) == _actions(uninterrupted)
    assert min(row["iteration"] for row in second if row["event"] == "iteration") == 7
    assert resumed.converged.all() and resumed.response_valid.all()
    np.testing.assert_allclose(resumed.raw_values, expected.raw_values, atol=1e-12, rtol=0)
    np.testing.assert_allclose(resumed.raw_residual_norms, expected.raw_residual_norms, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="identity"):
        solve_hermitian(_operator(a), config=config, operator_id="changed", resume=path)
    with pytest.raises(ValueError, match="identity"):
        solve_hermitian(_operator(a + jnp.eye(len(a))), config=config, operator_id="reference", resume=path)


def test_explicit_matrix_resume_checks_operator_and_capacity(tmp_path):
    pytest.importorskip("h5py")
    a, config = _problem()
    path = tmp_path / "davidson.progress"
    solve_hermitian(a, config=replace(config, maxiter=3), progress_file=path)
    with pytest.raises(ValueError, match="identity"):
        solve_hermitian(a.at[1, 0].add(.1).at[0, 1].add(.1), config=config, resume=path)
    with pytest.raises(ValueError, match="identity"):
        solve_hermitian(a, config=replace(config, max_subspace=10), resume=path)
    result = solve_hermitian(a, config=config, resume=path, progress_file=path)
    np.testing.assert_allclose(result.raw_values, np.linalg.eigvalsh(a)[:2], atol=1e-10, rtol=0)


def test_early_convergence_stores_real_step_and_skips_reinitialization(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    path = tmp_path / "diagonal.progress"
    matrix = jnp.diag(jnp.arange(1., 9.))
    seeds = jnp.eye(8)[:, :2]
    steps = []
    original = progress.write_progress

    def save(filename, **kwargs):
        steps.append(kwargs["step"])
        assert np.isfinite(kwargs["fields"]["best_residual"])
        return original(filename, **kwargs)

    monkeypatch.setattr(progress, "write_progress", save)
    solve_hermitian(matrix, initial_vectors=seeds, progress_file=path)
    assert steps == [1]
    with pytest.raises(ValueError, match="initial_vectors"):
        solve_hermitian(matrix, initial_vectors=seeds, resume=path)
    events = []
    result = solve_hermitian(matrix, resume=path, workload_callback=events.append)
    jax.effects_barrier()
    np.testing.assert_array_equal(result.raw_values, [1., 2.])
    assert _actions(events) == [(None, "final_ritz_verify", 2)]


def test_continuation_rejects_unsupported_searches_before_io(tmp_path):
    a, config = _problem()
    path = tmp_path / "invalid.progress"
    with pytest.raises(ValueError, match="operator_id"):
        solve_hermitian(_operator(a), config=config, progress_file=path)
    with pytest.raises(ValueError, match="finite initial"):
        solve_hermitian(a, initial_vectors=jnp.full((40, 2), jnp.inf), progress_file=path)
    for options in (dict(method="dense"), dict(value_min=0.)):
        with pytest.raises(ValueError, match="Davidson|value_min"):
            solve_hermitian(a, config=replace(config, **options), progress_file=path)
    with pytest.raises(ValueError, match="eager"):
        jax.jit(lambda matrix: solve_hermitian(matrix, config=config, progress_file=path))(a)
    with pytest.raises(ValueError, match="eager"):
        jax.grad(lambda matrix: solve_hermitian(matrix, config=config, resume=path).values[0])(a)
    assert not path.exists()


def test_davidson_workload_counts_resumed_solve_without_initial_apply(tmp_path):
    pytest.importorskip("h5py")
    from gradscf import io

    matrix, cfg = _problem()
    path = tmp_path / "davidson.progress"
    solve_hermitian(matrix, config=replace(cfg, maxiter=3), progress_file=path)
    with io.record(None, verbose=0, save="none") as job:
        with job.davidson() as observe:
            recovered = solve_hermitian(matrix, config=cfg, resume=path, workload_callback=observe)
    item, = job.records
    assert recovered.converged.all()
    assert item.solves == 1 and item.resumed_solves == 1
    assert item.history["iteration"][0] == 4
    assert np.all(item.history["solve"] == 1)
    assert item.fields.get("initial_applications", 0) == 0
