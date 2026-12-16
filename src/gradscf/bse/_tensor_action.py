"""Spin-free Slater determinant action for the screened RI Hamiltonian.

For fixed N and M, deleting one or two spin orbitals leaves a string K.
All determinants with the same K have the same removed spin content.
In the two-body action we contract L @ X[K] @ R.T, where X is the
antisymmetrized amplitude for equal spins and the alpha-beta amplitude
otherwise. Gathering ordered pairs counts each physical pair just once.
"""
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from .._memory import workspace_bytes
from ..solvers import LinearOperator


def _deletions(determinants, nmo):
    one, two = [], []
    singles, pairs = {}, {}
    for row, det in enumerate(determinants):
        occ = [p for p in range(2 * nmo) if (det >> p) & 1]
        for i, p in enumerate(occ):
            rest = det ^ (1 << p)
            one.append((row, singles.setdefault(rest, len(singles)), p % nmo, (-1)**i))
        for (i, p), (j, q) in combinations(enumerate(occ), 2):
            rest = det ^ (1 << p) ^ (1 << q)
            two.append((row, pairs.setdefault(rest, len(pairs)), p % nmo, q % nmo,
                        (-1)**(i+j-1), int(p // nmo == q // nmo)))
    return (len(singles), np.asarray(one, np.int32).reshape(-1, 4).T,
            len(pairs), np.asarray(two, np.int32).reshape(-1, 6).T)


def _charge_vertices(model, basis):
    """Transition densities from the reference in the phase of _spin_tensor.

    Normal ordering cancels the change in the scalar Fock matrix. Each
    remaining V-W term has at least one CV pair. Its de-excitation can only
    return a CV(0) ket to the reference, or act on the bra by Hermiticity.
    """
    channels, p, q = zip(*basis.labels)
    factors = {"cv0": np.sqrt(2.), "co": 1., "ov": 1.}
    weights = jnp.asarray([factors.get(s, 0.) for s in channels], dtype=model.f0.dtype)
    i, j = np.asarray(p), np.asarray(q)
    bare = model.factors[:, i, j] * weights
    diff = bare - model.screened_factors[:, i, j] * weights
    # Keep this topology mask on the host across JAX spectral closure conversion.
    return bare, diff, np.asarray(channels) == "cv0"


def tensor_operator(model, basis, *, max_memory):
    """Project H_eff - E_ref into one spin block without constructing H or U."""
    h, left, right = model.h_screened, model.factors, model.screened_factors
    n, size = h.shape[0], basis.size
    if not size:
        raise ValueError("Empty target-spin sector")
    ndet = len(basis.determinants)
    nelec = 2 * model.ncore + model.nopen
    available = workspace_bytes(max_memory, resident_bytes=left.nbytes + right.nbytes)
    if 4 * ndet * (4 * nelec + 3 * nelec * (nelec - 1)) > available:
        raise ValueError("X-BSE deletion maps exceed max_memory")
    ns, (d, k, p, sign), npair, (e, pair_id, a, b, phase, same) = _deletions(basis.determinants, n)
    weights = jnp.asarray(basis.values, dtype=h.dtype)
    rows, cols = basis.rows, basis.cols

    # Diagonal orbital gaps are only a Davidson preconditioner.
    labels = np.asarray([(p, q) for _, p, q in basis.labels], dtype=np.int32)
    eps = jnp.diag(model.f0)
    diagonal = eps[labels[:, 0]] - eps[labels[:, 1]]
    selective = model.kernel == "selective" and basis.reference_index is not None
    if selective:
        bare, diff, cv0 = _charge_vertices(model, basis)
        diagonal = diagonal + cv0 * jnp.sum(bare * diff, axis=0)

    def apply(block):
        count = block.shape[1]
        if (2 * ns * n + 4 * npair * n * n) * count * h.dtype.itemsize > available:
            raise ValueError("X-BSE intermediate strings exceed max_memory. Reduce block_size.")
        x = jnp.zeros((ndet, count), h.dtype).at[rows].add(weights[:, None] * block[cols])
        singles = jnp.zeros((ns, n, count), h.dtype).at[k, p].add(sign[:, None] * x[d])
        one = (h @ singles)[k, p]
        y = jnp.zeros_like(x).at[d].add(sign[:, None] * one)
        if npair:
            pair = jnp.zeros((npair, n, n, count), h.dtype)
            values = phase[:, None] * x[e]
            pair = pair.at[pair_id, a, b].add(values)
            pair = pair.at[pair_id, b, a].add(-same[:, None] * values)

            # Stream auxiliary indices, keeping only one pair-amplitude panel.
            def contract(i, result):
                temp = jnp.einsum("pq,kqsv->kpsv", left[i], pair)
                return result + jnp.einsum("rs,kpsv->kprv", right[i], temp)

            acted = jax.lax.fori_loop(0, left.shape[0], contract, jnp.zeros_like(pair))
            y = y.at[e].add(phase[:, None] * acted[pair_id, a, b])
        projected = jnp.zeros_like(block).at[cols].add(weights[:, None] * y[rows])
        if selective:
            # Include either CV(0) endpoint, counting the intersection once.
            projected += jnp.where(cv0[:, None], diff.T @ (bare @ block),
                                   diff.T @ (bare @ (cv0[:, None] * block)))
        return projected - model.reference_energy * block

    def vector(x):
        return apply(x[:, None])[:, 0]

    return LinearOperator((size, size), h.dtype, vector, diagonal=diagonal, matmat=apply,
                          transpose_matvec=vector)
