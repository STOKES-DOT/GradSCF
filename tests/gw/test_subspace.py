"""Shared molecular and periodic GW grouping and projected Dyson diagnostics."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _subspace, qp
from gradscf.gw.pbc import query
from gradscf.solvers.nonlinear import ScalarRootConfig


@pytest.mark.parametrize("values,tolerance,expected", [
    ([], 0., []),
    ([.5], 0., [0]),
    ([-.5, -.5, 0., .25, .5, 1.], .25, [0, 0, 1, 1, 1, 2]),
    ([0., .25, .5, .5], [.25, .125, 0.], [0, 0, 1, 1]),
])
def test_static_shape_labels_agree_with_host(values, tolerance, expected):
    energy, tol = np.asarray(values), np.asarray(tolerance)
    host = _subspace.cluster_labels(energy, tol)
    traced = jax.jit(_subspace.cluster_labels)(energy, tol)
    assert host.dtype == traced.dtype == np.int32
    np.testing.assert_array_equal(host, expected)
    np.testing.assert_array_equal(traced, expected)


def test_complete_groups_use_transitive_adjacent_gaps():
    energy = np.array([[-1., 0., .125, .25, 1.]])
    assert query._query_subspaces is _subspace.complete_subspaces
    assert query._solve_subspace_qp is _subspace.solve_subspace_qp
    assert _subspace.complete_subspaces(energy, (3, 1, 2), .125) == [((1, 2, 3),)]
    with pytest.raises(ValueError, match="complete.*subspace"):
        _subspace.complete_subspaces(energy, (1, 2), .125)


def test_scalar_cutoff_preserves_float32_boundary():
    energy = np.array([0., 1.e-7, 3.e-7], dtype=np.float32)
    np.testing.assert_array_equal(_subspace.cluster_labels(energy, 1.e-7), [0, 0, 1])
    np.testing.assert_array_equal(jax.jit(_subspace.cluster_labels)(energy, 1.e-7), [0, 0, 1])


def test_terminal_correlation_value_and_slope_share_one_evaluation(monkeypatch):
    # Bypass the root search to count evaluations only at the accepted roots.
    def accept(equation, energy, **kwargs):
        return SimpleNamespace(roots=energy, residual=jnp.zeros(1), weight=jnp.ones(1),
                               converged=jnp.ones(1, bool), candidate_count=jnp.ones(1, int),
                               branch_valid=jnp.ones(1, bool), on_shell=energy, linearized=energy)

    calls = []

    def correlation(w):
        calls.append(1)
        return 1j*w*jnp.eye(2)

    monkeypatch.setattr(qp, "solve_quasiparticle_roots", accept)
    energy = jnp.array([-.5, .25])
    zero = jnp.zeros((2, 2))
    result = _subspace.solve_subspace_qp(energy, zero, zero, correlation,
        config=ScalarRootConfig(), occupied=jnp.array([True, False]))
    assert len(calls) == energy.size and result["converged"].all()
    np.testing.assert_allclose(result["sigma"], 1j*energy, atol=1.e-14, rtol=0.)
