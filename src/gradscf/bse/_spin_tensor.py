"""Static single-excitation spin tensors for a common-orbital high-spin reference.

The determinant phases match gradscf.fci. The relative CV(0)/CV(1) phase
follows Qin et al., arXiv:2607.19933, supporting information Table S1.7.
"""
from dataclasses import dataclass
from math import sqrt
from numbers import Integral

import numpy as np

from ..fci.cistring import excite


@dataclass(frozen=True)
class SpinTensorBasis:
    """Sparse orthonormal columns in alpha-then-beta determinant ordering."""

    determinants: tuple[int, ...]
    labels: tuple[tuple[str, int, int], ...]
    reference_index: int | None
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray

    @property
    def size(self):
        return len(self.labels)

    @property
    def coefficients(self):
        """Materialize only for dense projection or diagnostics."""
        result = np.zeros((len(self.determinants), self.size))
        result[self.rows, self.cols] = self.values
        return result


def _lower(state, nmo):
    """Unnormalized S_- in the sparse determinant representation."""
    out = {}
    for det, value in state.items():
        singles = det & ~(det >> nmo) & ((1 << nmo) - 1)
        while singles:
            p = (singles & -singles).bit_length() - 1
            singles &= singles - 1
            child, phase = excite(det, (p,), (nmo + p,))
            out[child] = out.get(child, 0) + phase * value
    return {d: v for d, v in out.items() if v}


def _highest_weights(nmo, ncore, nopen, spin2):
    """Couple the rank-0 and rank-1 tensors to |S,S> and its descendants.

    Use unnormalized S_-**k |S,S> for the k=0,1,2 parent components.
    The integer Clebsch-Gordan ratios below enforce S_+ |J,J> = 0.
    Within a given spatial occupation, CV has two orthogonal ranks for J=S.
    CO/OV have only one independent rank and diagonal OO needs special care.
    """
    core = range(ncore)
    opened = range(ncore, ncore + nopen)
    virtual = range(ncore + nopen, nmo)
    det = ((1 << (ncore + nopen)) - 1) | (((1 << ncore) - 1) << nmo)
    ref = {det: 1}
    n = nopen  # 2S
    if spin2 == n:
        yield ("ref", -1, -1), ref
    parents = [ref]
    for _ in range(min(n, (n + 2 - spin2) // 2)):
        parents.append(_lower(parents[-1], nmo))

    # (parent lowering count, particle spin offset, hole spin offset, weight)
    scalar = ((0, 0, 0, 1), (0, nmo, nmo, 1))
    if spin2 == n + 2:
        vector = ((0, 0, nmo, -1),)
    elif spin2 == n:
        vector = ((0, 0, 0, -n), (0, nmo, nmo, n), (1, 0, nmo, -2))
    else:
        vector = ((0, nmo, 0, n * (n - 1)), (1, 0, 0, 1 - n),
                  (1, nmo, nmo, n - 1), (2, 0, nmo, -1))

    channels = []
    if spin2 == n:
        channels.append(("cv0", virtual, core, scalar))
    if spin2 != n or n:
        channels.append(("cv1", virtual, core, vector))
    if spin2 <= n:
        terms = scalar if spin2 == n else vector
        channels.extend((("co", opened, core, terms), ("ov", virtual, opened, terms)))
    if spin2 < n:
        channels.append(("oo", opened, opened, vector))

    for label, particles, holes, terms in channels:
        for p in particles:
            for q in holes:
                if p == q:
                    continue
                state = {}
                for k, a, b, weight in terms:
                    for parent, value in parents[k].items():
                        child, phase = excite(parent, (q + b,), (p + a,))
                        if phase:
                            state[child] = state.get(child, 0) + weight * phase * value
                yield (label, p, q), state

    if spin2 < n:
        # The symmetric sum of on-site spin flips is S_- |S,S>, already
        # in the reference multiplet. Helmert contrasts span its complement.
        flips = {}
        for k, p in enumerate(opened):
            child, phase = excite(det, (p,), (p + nmo,))
            if k:
                yield ("oo", p, p), {**flips, child: -k * phase}
            flips[child] = phase


def spin_tensor_basis(nmo, ncore, nopen, spin2, ms2=None):
    """Return the coupled basis at doubled target spin and projection.

    Orbitals are ordered closed, singly occupied, virtual. The default
    projection is the highest weight. Labels are (channel, particle, hole).
    The diagonal OO labels identify successive orthogonal spin contrasts.
    """
    if ms2 is None:
        ms2 = spin2
    counts = (nmo, ncore, nopen, spin2, ms2)
    if any(not isinstance(x, Integral) or isinstance(x, bool) for x in counts):
        raise ValueError("Orbital counts, spin2 and ms2 must be integers")
    nmo, ncore, nopen, spin2, ms2 = map(int, counts)
    if min(ncore, nopen) < 0 or nmo < 1 or ncore + nopen > nmo:
        raise ValueError("Invalid closed and singly occupied spaces")
    if spin2 < 0 or spin2 - nopen not in (-2, 0, 2):
        raise ValueError("Invalid tensor target spin")
    if abs(ms2) > spin2 or (spin2 - ms2) % 2:
        raise ValueError("Invalid projection for the target spin")

    indices = {}
    rows, cols, values, labels = [], [], [], []
    for label, state in _highest_weights(nmo, ncore, nopen, spin2):
        for _ in range((spin2 - ms2) // 2):
            state = _lower(state, nmo)
        norm = sqrt(sum(v * v for v in state.values()))
        if not norm:
            raise ArithmeticError(f"Unexpected zero-norm spin tensor {label}")
        for det, value in state.items():
            if value:
                rows.append(indices.setdefault(det, len(indices)))
                cols.append(len(labels))
                values.append(value / norm)
        labels.append(label)
    return SpinTensorBasis(tuple(indices), tuple(labels), 0 if spin2 == nopen else None,
                           np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32),
                           np.asarray(values, dtype=np.float64))
