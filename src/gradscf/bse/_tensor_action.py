"""Spin-free projected action of the screened neutral Hamiltonian.

Each determinant has at most one electron in V. If the spectator string
after deletion already contains it, every deleted orbital is in C+O.
Otherwise orient the deleted pair as (p, i) with i in C+O. This bounds
the two-body RI projections by (nmo * (ncore + nopen))² elements each.
"""
from itertools import combinations
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .._cache import array_cache
from .._memory import workspace_bytes
from ..solvers import LinearOperator


class _Panel(NamedTuple):
    width: int
    strings: int
    links: np.ndarray
    reverse: np.ndarray | None

    def apply(self, x, y, direct, exchange=None):
        """Gather amplitudes by spectator, act on removed indices and scatter."""
        row, column, index, phase = self.links
        count = x.shape[1]
        # One extra zero column for a missing reversed-spin partner.
        panel = jnp.zeros((self.width, self.strings + 1, count), x.dtype)
        panel = panel.at[index, column].set(phase[:, None] * x[row], unique_indices=True)
        matrix = direct[:self.width, :self.width]
        result = matrix @ panel[:, :self.strings].reshape(self.width, -1)
        if exchange is not None:
            swapped = panel[:, self.reverse].reshape(self.width, -1)
            result -= exchange[:self.width, :self.width] @ swapped
        gathered = result.reshape(self.width, self.strings, count)[index, column]
        return y.at[row].add(phase[:, None] * gathered)


@array_cache(maxsize=12, max_bytes=24_000_000)
def _deletions(determinants, nmo, occupied):
    """Group one- and two-electron deletions by V occupancy of the spectator."""
    # The four groups are singles without/with a V spectator, then pairs.
    links = [[], [], [], []]
    ids = [{}, {}, {}, {}]
    virtual = (1 << nmo) - (1 << occupied)
    virtual |= virtual << nmo
    for row, det in enumerate(determinants):
        occ = []
        bits = det
        while bits:
            occ.append((bits & -bits).bit_length() - 1)
            bits &= bits - 1
        for i, p in enumerate(occ):
            rest = det ^ (1 << p)
            group = int(bool(rest & virtual))
            column = ids[group].setdefault(rest, len(ids[group]))
            links[group].append((row, column, p % nmo, (-1)**i))
        for (i, p), (j, q) in combinations(enumerate(occ), 2):
            rest = det ^ (1 << p) ^ (1 << q)
            group = 2 + int(bool(rest & virtual))
            phase = (-1)**(i+j-1)
            if q % nmo >= occupied:
                p, q, phase = q, p, -phase
            key = (rest, p // nmo, q // nmo)
            column = ids[group].setdefault(key, len(ids[group]))
            links[group].append((row, column, (p % nmo) * occupied + q % nmo, phase))

    panels = []
    for group, (table, entries) in enumerate(zip(ids, links)):
        if not entries:
            continue
        width = occupied if group % 2 else nmo
        reverse = None
        if group >= 2:
            width *= occupied
            # For equal spins both contractions use the same column. For
            # opposite spins only the reversed ordering contributes exchange.
            reverse = np.asarray([table.get((k, t, s), len(table)) for k, s, t in table],
                                 dtype=np.int32)
        panels.append(_Panel(width, len(table), np.asarray(entries, np.int32).T, reverse))
    return panels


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
    cv0 = np.asarray(channels) == "cv0"
    if model.mo_eri is not None:
        # Restrict the correction to the actual optical charges. Either
        # endpoint must be CV(0), including the intersection only once.
        key = (i[:, None], j[:, None], i[None, :], j[None, :])
        delta = model.mo_eri[key]-model.screened_eri[key]
        return (cv0[:, None] | cv0[None, :])*weights[:, None]*delta*weights, None, cv0
    bare = model.factors[:, i, j] * weights
    diff = bare - model.screened_factors[:, i, j] * weights
    # Keep this topology mask on the host across JAX spectral closure conversion.
    return bare, diff, cv0


def tensor_operator(model, basis, *, max_memory):
    """Project H_eff - E_ref without a pair panel over two virtual indices."""
    h, left, right = model.h_screened, model.factors, model.screened_factors
    n, size = h.shape[0], basis.size
    if not size:
        raise ValueError("Empty target-spin sector")
    ndet = len(basis.determinants)
    m = model.ncore + model.nopen
    nelec = model.ncore + m
    # Charge the static topology and the two (pi,qj) contractions before
    # allocating either.  Derivatives use GEMMs of these same dimensions.
    maps = 4 * ndet * (4 * nelec + 5 * (nelec * (nelec - 1) // 2))
    pair_size = n * m if nelec >= 2 else 0
    selective = model.kernel == "selective" and model.ncore > 0 and basis.reference_index is not None
    if model.mo_eri is not None:
        vertices = 4*size**2 if selective else 0
        resident = model.mo_eri.nbytes + model.screened_eri.nbytes
    else:
        vertices = 2 * len(left) * size if selective else 0
        resident = left.nbytes + right.nbytes
    reserved = (resident + maps
                + (4 * pair_size**2 + vertices) * h.dtype.itemsize)
    available = workspace_bytes(max_memory, resident_bytes=reserved)
    panels = _deletions(basis.determinants, n, m)
    direct = exchange = None
    if pair_size:
        # <p i|q j> = (p q|i j), <p i|j q> = (p j|q i).
        if model.screened_eri is not None:
            w = model.screened_eri
            direct = w[:, :, :m, :m].transpose(0, 2, 1, 3).reshape(pair_size, pair_size)
            exchange = w[:, :m, :, :m].transpose(0, 3, 2, 1).reshape(pair_size, pair_size)
        else:
            direct = jnp.einsum("Ppq,Pij->piqj", left, right[:, :m, :m]).reshape(pair_size, pair_size)
            exchange = jnp.einsum("Ppj,Pqi->piqj", left[:, :, :m],
                                  right[:, :, :m]).reshape(pair_size, pair_size)
    weights = jnp.asarray(basis.values, dtype=h.dtype)
    rows, cols = basis.rows, basis.cols
    workspace = sum(4 * p.width * (p.strings + 1) + 2 * p.links.shape[1] for p in panels)

    # Diagonal orbital gaps are only a Davidson preconditioner.
    labels = np.asarray([(p, q) for _, p, q in basis.labels], dtype=np.int32)
    eps = jnp.diag(h if nelec == 1 else model.f0)
    diagonal = eps[labels[:, 0]] - eps[labels[:, 1]]
    if selective:
        bare, diff, cv0 = _charge_vertices(model, basis)
        diagonal = diagonal + (jnp.diag(bare) if diff is None else cv0*jnp.sum(bare*diff, axis=0))

    def apply(block):
        if workspace * block.shape[1] * h.dtype.itemsize > available:
            raise ValueError("X-BSE intermediate strings exceed max_memory. Reduce block_size.")
        x = jnp.zeros((ndet, block.shape[1]), h.dtype).at[rows].add(weights[:, None] * block[cols])
        y = jnp.zeros_like(x)
        for panel in panels:
            if panel.reverse is None:
                y = panel.apply(x, y, h)
            else:
                y = panel.apply(x, y, direct, exchange)
        projected = jnp.zeros_like(block).at[cols].add(weights[:, None] * y[rows])
        if selective:
            # Include either CV(0) endpoint, counting the intersection once.
            if diff is None:
                projected += bare @ block
            else:
                projected += jnp.where(cv0[:, None], diff.T @ (bare @ block),
                                       diff.T @ (bare @ (cv0[:, None] * block)))
        return projected - model.reference_energy * block

    def vector(x):
        return apply(x[:, None])[:, 0]

    return LinearOperator((size, size), h.dtype, vector, diagonal=diagonal, matmat=apply,
                          transpose_matvec=vector)
