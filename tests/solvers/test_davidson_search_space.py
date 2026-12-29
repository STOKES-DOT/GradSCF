"""Bounded numerical directions and same-geometry operator images."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import EigenSolverConfig, solve_hermitian, solve_rpa
from gradscf.solvers.eigen.davidson import _davidson_lowest_symmetric
from gradscf.solvers.eigen.primal import _augment_search
from gradscf.solvers.eigen.rpa import _davidson_lowest_tdhf


@pytest.mark.parametrize("full", [False, True])
def test_export_preserves_actions_and_images_across_restart(full):
    n = 12
    edge = jnp.diag(jnp.linspace(.04, .06, n-1), 1)
    a = jnp.diag(jnp.linspace(.7, 4., n)) + edge + edge.T
    b = .2 * (edge + edge.T) + .03 * jnp.eye(n)
    h = jnp.block([[a, b], [b, a]]) if full else a

    def run(limit, calls, events):
        def apply(block):
            jax.debug.callback(calls.append, block.shape[1], ordered=True)
            return h @ block

        options = dict(nroots=2, size=n, diag=jnp.diag(a), max_subspace=5,
                       max_iter=80, tol=1.e-10, recycle_size=limit,
                       workload_callback=events.append)
        if full:
            metric = jnp.repeat(jnp.array([1., -1.]), n)
            return _davidson_lowest_tdhf(lambda rows: apply(rows.T).T * metric,
                                        reuse_linear_action=True, **options)
        return _davidson_lowest_symmetric(apply, **options)

    baseline, exported, events = [], [], []
    reference = run(0, baseline, [])
    result = run(3, exported, events)
    jax.effects_barrier()
    assert reference[-1] and result[-2]
    assert len(result) == len(reference) + 1
    assert any(e["event"] == "reuse" and e["purpose"] == "restart" for e in events)
    assert exported == baseline and max(exported) < n
    np.testing.assert_allclose(result[0], reference[0], rtol=0, atol=1.e-12)
    v, av, active = result[-1]
    assert v.shape == av.shape == (h.shape[0], 3)
    assert np.all(active)
    np.testing.assert_allclose(v.T @ v, np.eye(3), rtol=0, atol=2.e-11)
    np.testing.assert_allclose(av, h @ v, rtol=0, atol=2.e-11)


def test_filtering_padding_and_stopped_search_tangents():
    diagonal = jnp.arange(1., 10.)
    initial = jnp.eye(9)[:, :3]
    cfg = EigenSolverConfig(nroots=2, max_subspace=6, recycle_size=10, value_min=0.)

    def run(t):
        result = solve_hermitian(t*jnp.diag(diagonal), config=cfg, initial_vectors=initial)
        return result.values, result.search

    (values, search), (dv, ds) = jax.jit(lambda t: jax.jvp(run, (t,), (1.,)))(1.)
    np.testing.assert_array_equal(values, [1., 2.])
    np.testing.assert_allclose(dv, [1., 2.], atol=1.e-12)
    np.testing.assert_array_equal(search.active, [True]*3 + [False]*3)
    np.testing.assert_array_equal(search.vectors[:, :3], initial[:, ::-1])
    np.testing.assert_array_equal(search.vectors[:, 3:], 0.)
    np.testing.assert_array_equal(search.images, diagonal[:, None]*search.vectors)
    np.testing.assert_array_equal(ds.vectors, 0.)
    np.testing.assert_array_equal(ds.images, 0.)


def test_unresolved_guard_disables_recycling():
    a = jnp.diag(jnp.arange(1., 10.)).at[2, 3].set(.3).at[3, 2].set(.3)
    cfg = EigenSolverConfig(nroots=2, max_subspace=6, maxiter=1, recycle_size=2)
    result = solve_hermitian(a, config=cfg, initial_vectors=jnp.eye(9)[:, :3])
    assert np.all(result.converged)
    assert not np.any(result.response_valid)
    assert not np.any(result.search.active)


@pytest.mark.parametrize("full", [False, True])
def test_transport_keeps_guards_and_completes_invalid_columns(full):
    n = 12
    rows = 2*n if full else n
    eye = jnp.eye(rows)
    seed = eye[:, :3]
    bad = jnp.stack((eye[:, 5], eye[:, 0], eye[:, 5], eye[:, 2]*jnp.nan,
                     jnp.zeros(rows), eye[:, 10]), axis=1)
    initial = jax.jit(lambda s: _augment_search(seed, s, 8, rpa=full))(bad)
    np.testing.assert_array_equal(initial[:, :3], seed)
    np.testing.assert_array_equal(initial[:, 3], eye[:, 5])
    np.testing.assert_allclose(initial.T @ initial, np.eye(8), atol=1.e-12)
    if full:
        x, y = jnp.split(initial, 2)
        for parity in (x+y, x-y):
            np.testing.assert_allclose(parity.T @ parity, np.eye(8), atol=1.e-12)
    with pytest.raises(ValueError, match="initial_search"):
        _augment_search(seed, bad[:-1], 8, rpa=full)


@pytest.mark.parametrize("full", [False, True])
def test_transport_refreshes_actions_at_changed_geometry(full):
    n = 16
    cfg = EigenSolverConfig(nroots=2, max_subspace=12, recycle_size=3, atol=1.e-9)
    u = jnp.linspace(.02, .1, n)
    a = jnp.diag(jnp.arange(1., n+1.)) + jnp.outer(u, u)
    b = .1 * jnp.eye(n)
    changed = a + .2 * jnp.eye(n)
    if full:
        previous = solve_rpa(a, b, config=cfg)
        result = solve_rpa(changed, b, config=cfg, initial_search=previous.search.vectors,
                           initial_vectors=jnp.concatenate((previous.x, previous.y)))
        h = jnp.block([[changed, b], [b, changed]])
        expected = jnp.sqrt(jnp.linalg.eigvalsh(changed)[:2]**2 - .01)
    else:
        previous = solve_hermitian(a, config=cfg)
        result = solve_hermitian(changed, config=cfg, initial_vectors=previous.vectors,
                                 initial_search=previous.search.vectors)
        h = changed
        expected = jnp.linalg.eigvalsh(changed)[:2]
    assert np.all(result.response_valid)
    np.testing.assert_allclose(result.values, expected, rtol=0, atol=1.e-10)
    np.testing.assert_allclose(result.search.images, h @ result.search.vectors,
                               rtol=0, atol=2.e-11)


def test_enabling_export_at_resume_preserves_controls(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "saved.progress"
    cfg = EigenSolverConfig(nroots=1, max_subspace=6)
    a = jnp.diag(jnp.arange(1., 11.))
    before = solve_hermitian(a, config=cfg, initial_vectors=jnp.eye(10)[:, :2],
                             progress_file=path)
    assert before.search is None
    result = solve_hermitian(a, config=replace(cfg, recycle_size=2), resume=path)
    assert np.all(result.search.active)
    np.testing.assert_array_equal(result.search.images, a @ result.search.vectors)
