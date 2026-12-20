"""Host-only matching of real molecular reference frames for evGW seeds."""
from numbers import Integral, Real

import numpy as np

from ._subspace import cluster_labels


def _components(old, new, gap_tol):
    """Join adjacent unresolved levels in either frame, in current MO order."""
    group = np.arange(old.size)
    for values in (old, new):
        order = np.argsort(values)
        labels = cluster_labels(values[order], gap_tol)
        for k in np.flatnonzero(np.diff(labels) == 0):
            i, j = order[k:k+2]
            group[group == group[j]] = group[i]
    return group


def match_orbitals(previous_energy, current_energy, overlap, nocc, computed, *,
                   min_overlap, gap_tol):
    """Map new MOs to old ones, checking complete mixed blocks by principal angles.

    The overlap has old rows and new columns. Energies are mean-field levels
    in Ha. Return the permutation, mixed blocks in new order and the weakest
    accepted overlap. Frozen levels participate in matching but carry no seed.
    """
    from scipy.optimize import linear_sum_assignment
    from .branches import _real_array

    old = _real_array("previous_energy", previous_energy)
    new = _real_array("current_energy", current_energy)
    metric = _real_array("overlap", overlap)
    mask = np.asarray(computed)
    if (old.ndim not in (1, 2) or not old.size or (old.ndim == 2 and old.shape[0] != 2)
            or new.shape != old.shape or mask.shape != old.shape or mask.dtype != bool
            or metric.shape != old.shape + (old.shape[-1],)):
        raise ValueError("Expected matching real R/U spectra, MO overlap and boolean computed mask")
    if np.max(np.abs(metric)) > 1.+1.e-7:
        raise ValueError("MO overlap exceeds one for normalized orbitals")
    n = old.shape[-1]
    counts = (nocc,) if old.ndim == 1 else nocc
    if (not isinstance(counts, tuple) or len(counts) != old.size // n
            or any(isinstance(m, bool) or not isinstance(m, Integral) or not 0 <= m <= n
                   for m in counts)):
        raise ValueError("Expected one occupied count per spin")
    if (any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
            for x in (min_overlap, gap_tol)) or not 0 < min_overlap <= 1 or gap_tol < 0):
        raise ValueError("Require 0 < min_overlap <= 1 and nonnegative gap_tol")

    permutation = np.empty(old.shape, dtype=int)
    blocks, lowest = [], 1.
    for spin, count in enumerate(counts):
        idx = () if old.ndim == 1 else spin
        m, active, perm = metric[idx], mask[idx], permutation[idx]
        group = np.arange(n)
        for start, end in ((0, count), (count, n)):
            if start == end:
                continue
            sector = slice(start, end)
            rows, cols = linear_sum_assignment(-m[sector, sector]**2)
            perm[start+cols] = start+rows
            group[sector] = start + _components(old[idx][perm[sector]], new[idx][sector], gap_tol)
        if not np.array_equal(active[perm], active):
            raise ArithmeticError("Orbital assignment changes the computed window")

        # A signed permutation remains unambiguous even inside a multiplet.
        scores = np.abs(m[perm, np.arange(n)])
        rivals = np.abs(m[perm])
        np.fill_diagonal(rivals, 0.)
        for label in np.flatnonzero(np.bincount(group) > 1):
            ids = np.flatnonzero(group == label)
            if not active[ids].any():
                continue
            if not active[ids].all():
                raise ArithmeticError("Computed window cuts a near-degenerate orbital block")
            region = np.ix_(ids, ids)
            if np.max(rivals[region]) > 1.e-8:
                scores[ids] = np.linalg.svd(m[np.ix_(perm[ids], ids)], compute_uv=False)[-1]
                rivals[region] = 0.
                blocks.append((spin, ids))
        if np.any(active & (scores + 1.e-12 < min_overlap)):
            raise ArithmeticError("Orbital or block overlap is below min_overlap")
        competing = np.maximum(rivals.max(axis=0), rivals.max(axis=1))
        if np.any(active & (scores <= competing + 1.e-12)):
            raise ArithmeticError("Ambiguous orbital assignment outside a degenerate block")
        lowest = min(lowest, float(scores[active].min(initial=1.)))
    return permutation, blocks, lowest
