"""Direct RPA symmetry sectors and dark-pole deflation on the JAX device."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _qp_anchor as qa
from gradscf.gw._low_rank import _partition, drpa_eigh, projected_poles, reduced_size


def test_sector_eigenvectors_return_to_original_order_and_preserve_multiplicity():
    rng = np.random.default_rng(32)
    t = rng.normal(size=(7, 32))
    block = np.eye(32) + t.T @ t
    # Exactly repeated spectra, and irregular physical sizes after padding.
    matrix = np.kron(np.eye(2), block)
    order = rng.permutation(len(matrix))
    matrix = jnp.asarray(matrix[order][:, order])
    width = reduced_size(len(matrix))
    assert width < len(matrix) and _partition(matrix, width)[0]
    values, u = jax.jit(drpa_eigh)(matrix)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix), atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(matrix @ u, u * values, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(u.T @ u, np.eye(len(matrix)), atol=2.e-13, rtol=0.)


def test_tiny_cross_sector_coupling_retains_the_dense_problem():
    # First nonzero-column labels are insufficient to prove independence.
    block = np.eye(36) + .01
    matrix = jnp.array(np.kron(np.eye(2), block))
    matrix = matrix.at[5, 43].set(1.e-16).at[43, 5].set(1.e-16)
    assert not _partition(matrix, reduced_size(len(matrix)))[0]
    values, vectors = jax.jit(drpa_eigh)(matrix)
    np.testing.assert_allclose((vectors * values) @ vectors.T, matrix, atol=2.e-14)


def test_pole_storage_uses_exact_zeros_and_picks_one_layout_per_group():
    bath = jnp.linspace(-2., 2., 72)
    width = reduced_size(bath.size)
    def measure(d, v):
        return d.size, jnp.sum(v**2 / (.04j-d))

    def project(vertices):
        return projected_poles(measure, bath, vertices, width)

    evaluate = jax.jit(jax.vmap(project))
    sparse = jnp.zeros((3, bath.size)).at[0, :width].set(.1).at[1, 50:].set(.05)
    dense = sparse.at[0, -1].set(1.e-18)
    for vertices, expected in ((sparse, width), (dense, bath.size)):
        sizes, values = evaluate(vertices)
        np.testing.assert_array_equal(sizes, np.full(3, expected))
        np.testing.assert_allclose(values, jax.vmap(measure, (None, 0))(bath, vertices)[1],
                                   rtol=1.e-13, atol=1.e-15)


class _Frame(NamedTuple):
    values: jax.Array
    vectors: jax.Array
    matrix: jax.Array


@pytest.mark.parametrize("four", [False, True])
def test_graphical_anchors_match_dense_oracle_and_reuse_shifted_frame(monkeypatch, four):
    rng = np.random.default_rng(11)
    e = jnp.linspace(-1.1, 1.8, 17)
    gaps = (e[None, 6:]-e[:6, None]).ravel()
    b = jnp.array(np.kron(np.eye(2), .06*rng.normal(size=(16, 33))))
    q = jnp.array(rng.normal(size=(3, 32, 4))*.15).at[:, 16:, :].set(0.)
    t = b * (2*jnp.sqrt(gaps))
    matrix = jnp.diag(gaps**2) + t.T @ t
    shared = dict(mo_energy=e[jnp.array([0, 3, 8, 14])], eta=.008, ef=0.)
    if four:
        shared.update(channels=(), transition=dict(gap=gaps, matrix=b.T @ b))
        stacked = dict(c_left=b.T @ q, c_right=b.T @ q)
    else:
        shared.update(channels=((e, b.reshape(32, 6, 11), 2.),))
        stacked = dict(b_pm=q, b_mp=q)
    x = jnp.array([-.87, .13, 1.45])

    def solve(s, vertices, budget=100):
        return qa.secular_anchor(x, s, vertices, graph=(.9, 4001, 4),
                                 centers=x, max_memory=budget)

    with pytest.raises(ValueError, match="max_memory"):
        solve(shared, stacked, budget=.1)
    with monkeypatch.context() as mp:
        mp.setattr(qa, "drpa_eigh", jnp.linalg.eigh)
        mp.setattr(qa, "reduced_size", lambda n: n)
        full = solve(shared, stacked)
    assert full.valid.all()
    reduced = jax.jit(solve)(shared, stacked)

    def forbidden(_):
        raise AssertionError("Real dRPA frame was already available")
    monkeypatch.setattr(qa, "drpa_eigh", forbidden)
    values, vectors = drpa_eigh(matrix)
    cached = solve(dict(shared, shifted=_Frame(values, vectors, matrix-.001j*jnp.eye(66))),
                   stacked)
    for result in (reduced, cached):
        np.testing.assert_array_equal(result.count, full.count)
        np.testing.assert_array_equal(result.valid, full.valid)
        np.testing.assert_allclose(result.energies, full.energies, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(result.weights, full.weights, atol=1e-10, rtol=0.)
