"""Runtime-only scalar workload observations for Davidson solves."""
import gc
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import io, mc
from gradscf.solvers import EigenSolverConfig, solve_hermitian
from gradscf.solvers.eigen.rpa import implicit_differential_davidson_lowest_tdhf


def _matrix():
    off = jnp.full(7, .09)
    return jnp.diag(.5 + jnp.arange(8)) + jnp.diag(off, 1) + jnp.diag(off, -1)


def test_jitted_runtime_callbacks_flush_once_and_release_session(tmp_path):
    pytest.importorskip("h5py")
    matrix = _matrix()
    cfg = EigenSolverConfig(nroots=2, atol=1e-9, maxiter=20, max_subspace=8)
    expected = jax.jit(lambda a: solve_hermitian(a, config=cfg))(matrix)
    emitted = []
    with io.record(tmp_path, verbose=0, callback=emitted.append) as job:
        with job.davidson(name="CI roots") as observe:
            run = jax.jit(lambda a: solve_hermitian(a, config=cfg, workload_callback=observe))
            actual = run(matrix)
            run(matrix)
            jax.effects_barrier()
            assert not job.records and not emitted
        assert len(job.records) == 1
        item = job.records[0]
        assert item.method == "CI roots" and item.solves == 2
        assert item.timing_kind == "ordered_host_callbacks"
        assert item.applications > 2 and item.columns >= item.effective_columns > 0
        assert item.action_seconds >= 0.
        assert all(col.shape == (item.iterations,) for col in item.history.values())
        np.testing.assert_array_equal(np.unique(item.history["solve"]), [1, 2])
        np.testing.assert_allclose(actual.values, expected.values, atol=1e-13, rtol=0)
        assert sum(row["event"] == "result" for row in emitted) == 1
        assert sum(row["event"] == "cycle" for row in emitted) == item.iterations
        assert item.history["max_residual"][-1] <= cfg.atol
    archived = io.load(tmp_path / "results.h5")
    np.testing.assert_array_equal(archived.history["iteration"], item.history["iteration"])
    assert not archived.arrays
    reference = weakref.ref(job)
    del job
    gc.collect()
    assert reference() is None
    # A cached executable may outlive its original diagnostic scope.
    count = len(emitted)
    run(matrix)
    jax.effects_barrier()
    assert len(emitted) == count


def test_rpa_workload_observes_true_residual_and_final_action():
    a = _matrix()
    b = .03 * jnp.eye(8)

    def solve(matrix, callback):
        def apply(rows):
            x, y = jnp.split(rows, 2, axis=-1)
            return jnp.concatenate([x @ matrix + y @ b, -(x @ b + y @ matrix)], axis=-1)

        return implicit_differential_davidson_lowest_tdhf(
            apply, nroots=2, size=8, diag=jnp.diag(a), tol=1e-8, max_iter=20,
            max_subspace=8, workload_callback=callback)[0]

    direction = .07 * jnp.eye(8)
    baseline = jax.jvp(lambda x: solve(x, None), (a,), (direction,))
    with io.record(None, verbose=0) as job:
        with job.davidson(name="RPA") as observe:
            result = jax.jvp(lambda x: solve(x, observe), (a,), (direction,))
    item, = job.records
    assert item.solver == "rpa_davidson" and item.solves == 1
    assert item.applications > item.iterations and item.implicit_metric_applications == 1
    assert item.residual_applications == item.iterations
    assert item.history["converged_roots"][-1] == 2
    for actual, expected in zip(result, baseline):
        np.testing.assert_array_equal(actual, expected)


def test_mc_reuses_the_hermitian_workload_callback():
    space = mc.make_csf_space(2, (1, 1), 0)
    with io.record(None, verbose=0) as job:
        with job.davidson(name="CASCI") as observe:
            result = mc.solve_casci(jnp.diag(jnp.array([-1., 1.])), jnp.zeros((2,) * 4),
                                    space, workload_callback=observe)
    assert result.converged
    item, = job.records
    assert item.solver == "symmetric_davidson" and item.final_ritz_verify_applications == 1


def test_empty_and_exceptional_scopes_do_not_claim_solver_success():
    emitted = []
    with io.record(None, verbose=0, callback=emitted.append) as job:
        with job.davidson():
            pass
        empty, = job.records
        assert empty.iterations == empty.applications == empty.solves == 0
        assert not empty.history and "converged" not in empty.fields
        with pytest.raises(ValueError, match="failed"):
            with job.davidson(name="failure"):
                raise ValueError("failed")
        assert len(job.records) == 1
        assert emitted[-1]["event"] == "error"
    with pytest.raises(RuntimeError):
        with job.davidson():
            pass
