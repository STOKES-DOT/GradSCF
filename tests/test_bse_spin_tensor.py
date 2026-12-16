"""Spin purity, multiplet dimensions and the CV phase of the X-BSE basis."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.bse._spin_tensor import spin_tensor_basis
from gradscf.bse import build_xbse_model, build_xbse_operator
from gradscf.ci.hamiltonian import hamiltonian_matrix
from gradscf.ci.space import UCISpace
from gradscf.fci.cistring import excite


def _raise(nmo, basis):
    """Apply S+ in the unrestricted determinant space to each column."""
    out = {}
    for det, row in zip(basis.determinants, basis.coefficients):
        for p in range(nmo):
            target, sign = excite(det, (p + nmo,), (p,))
            if sign:
                out.setdefault(target, np.zeros_like(row))[:] += sign * row
    return out


@pytest.mark.parametrize("nopen,dimensions", [
    (0, {0: 2, 2: 1}), (1, {1: 5, 3: 1}), (2, {0: 8, 2: 7, 4: 1}),
    (3, {1: 15, 3: 9, 5: 1}),
])
def test_highest_weight_and_all_spin_projections(nopen, dimensions):
    # One closed, nopen singly occupied and one virtual orbital.
    nmo = nopen + 2
    for spin2, size in dimensions.items():
        highest = spin_tensor_basis(nmo, 1, nopen, spin2)
        assert highest.size == size
        assert highest.reference_index == (0 if spin2 == nopen else None)
        previous = {}
        for ms2 in range(spin2, -spin2 - 1, -2):
            basis = spin_tensor_basis(nmo, 1, nopen, spin2, ms2)
            assert basis.labels == highest.labels
            c = basis.coefficients
            np.testing.assert_allclose(c.T @ c, np.eye(size), atol=2e-14)
            for det in basis.determinants:
                assert det.bit_count() == nopen + 2
                assert det.bit_count() - 2 * (det >> nmo).bit_count() == ms2
            # S+|J,M> = sqrt((J-M)(J+M+1)) |J,M+1> including all phases.
            raised = _raise(nmo, basis)
            scale = np.sqrt((spin2 - ms2) * (spin2 + ms2 + 2)) / 2
            for det in set(raised) | set(previous):
                np.testing.assert_allclose(raised.get(det, 0), scale * previous.get(det, 0), atol=2e-14)
            previous = dict(zip(basis.determinants, c))


def test_open_shell_pair_complements_and_empty_sector():
    basis = spin_tensor_basis(2, 0, 2, 0)
    assert basis.size == 3 and len(basis.determinants) == 4
    assert all(label == "oo" for label, _, _ in basis.labels)
    np.testing.assert_allclose(basis.coefficients.T @ basis.coefficients, np.eye(3), atol=2e-14)
    assert spin_tensor_basis(2, 0, 2, 4).coefficients.shape == (0, 0)


def test_highest_weight_triplet_has_only_sparse_single_excitation_support():
    nc, no, nv = 32, 2, 62
    basis = spin_tensor_basis(nc + no + nv, nc, no, 2)
    assert basis.size == 1 + 2 * nc * nv + no * (nc + nv)
    assert len(basis.determinants) == 1 + (no + 2) * nc * nv + no * (nc + nv)
    assert basis.values.size == 1 + (no + 4) * nc * nv + no * (nc + nv)


@pytest.mark.parametrize("args", [(2, 1, 2, 2), (4, 1, 1, -1), (4, 1, 2, 1),
                                 (4, 1, 2, 6), (4, 1, 2, 2, 1), (4, 1, 2, 2, -4)])
def test_bad_tensor_quantum_numbers(args):
    with pytest.raises(ValueError):
        spin_tensor_basis(*args)


@pytest.mark.parametrize("nopen", [1, 2, 3])
def test_cv_tensor_blocks_against_slater_condon(nopen):
    # The full CI matrix elements provide an independent check of the
    # relative rank-0 / rank-1 phase (Qin et al., Table S1.7).
    n = nopen + 4
    rng = np.random.default_rng(1621)
    b = rng.normal(size=(5, n, n))
    b = b + b.swapaxes(1, 2)
    v = np.einsum("xpq,xrs->pqrs", b, b)
    metric = np.diag(np.linspace(.3, .9, len(b)))
    w = np.einsum("xpq,xy,yrs->pqrs", b, metric, b)
    cv = np.zeros((n, n), bool)
    cv[:2, -2:] = cv[-2:, :2] = True
    u = np.where(cv[:, :, None, None] | cv[None, None, :, :], v, w)
    f = rng.normal(size=(n, n))
    f = f + f.T
    d = np.diag([2.] * 2 + [1.] * nopen + [0.] * 2)
    h = f - np.einsum("pqrs,rs->pq", u, d) + .5 * np.einsum("prqs,rs->pq", u, d)
    z = -.5 * np.einsum("piri->pr", u[:, 2:-2, :, 2:-2])
    basis = spin_tensor_basis(n, 2, nopen, nopen)
    ref = basis.determinants[0]
    ranks = tuple((ref ^ d).bit_count() // 2 for d in basis.determinants)
    space = UCISpace(n, (nopen + 2, 2), max(ranks), ((), ()), basis.determinants, ranks)
    c = basis.coefficients
    projected = c.T @ np.asarray(hamiltonian_matrix((h, h), (u, u, u), space)) @ c
    projected -= np.eye(basis.size) * projected[0, 0]
    model = build_xbse_model(f, b, metric, ncore=2, nopen=nopen)
    np.testing.assert_allclose(model.h_eff, h, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.fz, z, atol=1e-12, rtol=0)
    op, _ = build_xbse_operator(model, nopen)
    np.testing.assert_allclose(op.apply(np.eye(basis.size)), projected, atol=1e-11, rtol=1e-12)
    idx = [basis.labels.index((label, a, i)) for label in ("cv0", "cv1")
           for a in range(n - 2, n) for i in range(2)]

    def gaps(matrix, sign=-1):
        return (np.kron(matrix[-2:, -2:], np.eye(2))
                + sign * np.kron(np.eye(2), matrix[:2, :2].T))

    direct = u[-2:, :2, -2:, :2].reshape(4, 4)
    attraction = u[-2:, -2:, :2, :2].transpose(0, 2, 1, 3).reshape(4, 4)
    a00 = gaps(f) + 2 * direct - attraction
    a01 = -np.sqrt((nopen + 2) / nopen) * gaps(z)
    a11 = gaps(f) - 2 / nopen * gaps(z, 1) - attraction
    np.testing.assert_allclose(projected[np.ix_(idx, idx)], np.block([[a00, a01], [a01.T, a11]]),
                               rtol=1e-12, atol=1e-12)


def test_virtual_rich_action_and_adjoint_fit_small_workspace():
    # 48 MOs, C/O/V = 1/2/45. The old four full deletion-string x MO x MO
    # panels already exceeded this budget for a single column.
    rng = np.random.default_rng(512)
    n = 48
    f = jnp.diag(jnp.linspace(-1., 1., n))
    metric = jnp.diag(jnp.linspace(.3, .9, 5))
    size = spin_tensor_basis(n, 1, 2, 2).size
    b = jnp.asarray(.03 * rng.normal(size=(5, n, n)))
    db = jnp.asarray(.03 * rng.normal(size=b.shape))
    x, y = jnp.asarray(rng.normal(size=(2, size, 3)))

    def action(vertices, block):
        symmetric = vertices + vertices.swapaxes(1, 2)
        model = build_xbse_model(f, symmetric, metric, ncore=1, nopen=2)
        op, _ = build_xbse_operator(model, 2, max_memory=16)
        return op.apply(block)

    apply = jax.jit(action)
    _, tangent = jax.jvp(lambda factors: apply(factors, x), (b,), (db,))
    _, pullback = jax.vjp(apply, b, x)
    grad_b, grad_x = pullback(y)
    np.testing.assert_allclose(jnp.vdot(grad_b, db), jnp.vdot(tangent, y), atol=1e-11, rtol=0)
    np.testing.assert_allclose(grad_x, apply(b, y), atol=1e-11, rtol=0)
