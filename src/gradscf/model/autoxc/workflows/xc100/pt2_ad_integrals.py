"""Memory-planned AO to MO transformation for frozen PT2 OEP derivatives."""

from contextlib import contextmanager

import numpy as np

from .orbital_terms import _kernel_key


class _TransposedRows:
    """Expose packed MO pairs as rows of an HDF5 ov-by-pair dataset."""

    def __init__(self, dataset):
        self._dataset = dataset
        self.shape = dataset.shape[::-1]
        self.dtype = dataset.dtype

    def __getitem__(self, rows):
        return self._dataset[:, rows].T


def mo_pair_rows(integrals, left, right):
    """Read the Cartesian product of two MO index vectors from a packed table."""
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("Supply one-dimensional MO index vectors")
    if not left.size or not right.size:
        return np.empty((left.size, right.size, integrals.shape[1]), dtype=integrals.dtype)
    if left.dtype.kind not in "iu" or right.dtype.kind not in "iu":
        raise ValueError("MO indices must be integers")
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("MO indices must be nonnegative")
    high = np.maximum(left[:, None], right[None, :])
    low = np.minimum(left[:, None], right[None, :])
    pairs = high*(high+1)//2+low
    if isinstance(integrals, np.ndarray):
        return integrals[pairs]

    # HDF5 fancy indices must be strictly increasing. Prefer a contiguous
    # slice when possible, then restore repeated rows and the requested order.
    unique, inverse = np.unique(pairs.ravel(), return_inverse=True)
    selection = slice(unique[0], unique[-1]+1) if unique[-1]-unique[0]+1 == len(unique) else unique
    return integrals[selection][inverse].reshape(*pairs.shape, integrals.shape[1])


@contextmanager
def frozen_ov_integrals(provider, kernel, range_, scale):
    """Yield a logical (packed MO pair, occupied–virtual) integral table.

    Transform the occupied–virtual pair first. Two-electron permutation
    symmetry then gives the requested pair rows without a pair-square
    half-transformed workspace. The disk-backed table and its swap file
    belong to this calculation and have no persistent cache lifetime.
    """
    from pyscf import ao2mo, lib
    from pyscf.ao2mo import incore, outcore

    kernel, range_, scale = _kernel_key(kernel, range_, scale)
    coeff = provider.reference["mo_coeff"]
    nao, nmo = coeff.shape
    occupied, virtual = coeff[:, :provider.nocc], coeff[:, provider.nocc:]
    orbitals = (occupied, virtual, coeff, coeff)
    ov = occupied.shape[1]*virtual.shape[1]
    if not ov:
        raise ValueError("Frozen PT2 requires occupied and virtual orbitals")
    ao_pairs, mo_pairs = nao*(nao+1)//2, nmo*(nmo+1)//2
    itemsize = np.dtype(np.float64).itemsize
    # Leave headroom for workers and the caller's live state; the AO s8
    # allowance includes the weighted Yukawa accumulation when selected.
    in_core_bytes = itemsize*(3*ao_pairs*(ao_pairs+1)//2
                             + 2*ov*(ao_pairs+mo_pairs) + incore.BLOCK*ov)
    transform_memory = .5*provider.max_memory
    transform_budget = transform_memory*1e6
    keep_packed = in_core_bytes <= transform_budget
    if keep_packed:
        eri = provider.packed_eri(kernel, range_, scale)
        table = ao2mo.general(eri, orbitals, compact=True)
        del eri
        if table.shape != (ov, mo_pairs):
            raise ValueError("Unexpected packed PT2 AO-to-MO integral layout")
        yield table.T
        return
    if kernel == "yukawa":
        raise MemoryError("Packed Yukawa PT2 AD integral workspace exceeds max_memory")

    # PySCF applies a minimum size to its double-buffered disk transform.
    minimum = 2*outcore.IOBUF_ROW_MIN*(ao_pairs+mo_pairs)*itemsize
    if minimum > transform_budget:
        raise MemoryError("Disk-backed PT2 AD integral workspace exceeds max_memory")
    omega = None if kernel == "coulomb" else (scale if range_ == "long" else -scale)
    mol = provider.mol.copy()
    with lib.H5TmpFile() as scratch:
        with mol.with_range_coulomb(omega):
            ao2mo.general(mol, orbitals, scratch, compact=True,
                          max_memory=transform_memory, ioblk_size=.1*transform_memory)
        table = scratch["eri_mo"]
        if table.shape != (ov, mo_pairs):
            raise ValueError("Unexpected packed PT2 AO-to-MO integral layout")
        yield _TransposedRows(table)
