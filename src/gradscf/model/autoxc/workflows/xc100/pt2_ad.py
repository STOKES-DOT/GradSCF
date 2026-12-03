"""Stationary doubles PT2 derivative in a fixed canonical MO frame."""

import jax
import jax.numpy as jnp
import numpy as np

from .pt2_ad_integrals import mo_pair_rows


def _tile_width(size, available, values_per_row):
    # Allow for gathered host rows, device staging and contraction workspace.
    width = min(size, int(available//(4*8*values_per_row)))
    if width < 1:
        raise MemoryError('PT2 AD workspace cannot hold one orbital tile')
    return width


@jax.jit
def _amplitudes(ovov, gaps):
    denominator = gaps[:, :, None, None]+gaps[None, None, :, :]
    amplitudes = ovov/denominator
    return amplitudes, 2*amplitudes-amplitudes.transpose(0, 3, 2, 1)


@jax.jit
def _denominator_gradient(amplitudes, adjoint):
    """Differentiate the two diagonal Fock blocks of the pair resolvent."""
    nocc, nvir = amplitudes.shape[:2]

    def lagrangian(occupied, virtual):
        # The two occupied actions (and the two virtual actions) give equal
        # contractions by the simultaneous occupied–virtual pair symmetry.
        occ = jnp.einsum('ik,kajb->iajb', occupied, amplitudes)
        vir = jnp.einsum('ac,icjb->iajb', virtual, amplitudes)
        return 2*jnp.vdot(adjoint, vir-occ).real

    dtype = amplitudes.dtype
    return jax.grad(lagrangian, argnums=(0, 1))(
        jnp.zeros((nocc, nocc), dtype=dtype), jnp.zeros((nvir, nvir), dtype=dtype)
    )


@jax.jit
def _virtual_rotation_gradient(adjoint, vvov):
    def lagrangian(rotation):
        first_leg = jnp.einsum('ci,cajb->iajb', rotation, vvov)
        return 4*jnp.vdot(adjoint, first_leg).real

    return jax.grad(lagrangian)(jnp.zeros((vvov.shape[0], adjoint.shape[0]), adjoint.dtype))


@jax.jit
def _occupied_rotation_gradient(adjoint, ooov):
    def lagrangian(rotation):
        first_leg = jnp.einsum('ak,ikjb->iajb', rotation, ooov)
        return -4*jnp.vdot(adjoint, first_leg).real

    return jax.grad(lagrangian)(jnp.zeros((adjoint.shape[1], ooov.shape[1]), adjoint.dtype))


def pt2_fock_gradient(integrals, energies, nocc, *, max_memory):
    """Differentiate PT2 with respect to a symmetric MO Fock perturbation.

    Reference amplitudes remain fixed in the stationary Lagrangian. The
    occupied–virtual rotations and both same-subspace denominator blocks
    describe the first-order response without individual eigenvector
    derivatives. The large virtual rows are gathered and contracted by tile.
    """
    energies = np.asarray(energies, dtype=np.float64)
    nao = energies.size
    nvir = nao-nocc
    if (energies.ndim != 1 or not 0 < nocc < nao
            or not np.isfinite(energies).all()
            or energies[nocc:].min()-energies[:nocc].max() <= 1e-7):
        raise ValueError('PT2 AD requires a finite gapped occupied–virtual spectrum')
    if not np.isfinite(max_memory) or max_memory <= 0:
        raise ValueError('PT2 AD max_memory must be finite and positive')
    if integrals.shape != (nao*(nao+1)//2, nocc*nvir):
        raise ValueError('PT2 AD requires packed MO-pair rows with occupied–virtual columns')

    stored = integrals.nbytes if isinstance(integrals, np.ndarray) else 0
    resident = stored + 6*8*(nocc*nvir)**2
    available = max_memory*1e6-resident
    virtual_width = _tile_width(nvir, available, nocc*nvir**2)
    occupied_width = _tile_width(nocc, available, nocc**2*nvir)
    occupied = np.arange(nocc)
    virtual = np.arange(nocc, nao)
    gaps = energies[:nocc, None]-energies[None, nocc:]
    ovov = mo_pair_rows(integrals, occupied, virtual).reshape(nocc, nvir, nocc, nvir)
    amplitudes, adjoint = _amplitudes(jnp.asarray(ovov), jnp.asarray(gaps))
    del ovov
    oo, vv = map(np.asarray, _denominator_gradient(amplitudes, adjoint))
    rotations = np.empty((nvir, nocc))
    for first in range(0, nvir, virtual_width):
        tile = virtual[first:first+virtual_width]
        block = mo_pair_rows(integrals, tile, virtual).reshape(len(tile), nvir, nocc, nvir)
        rotations[first:first+len(tile)] = np.asarray(_virtual_rotation_gradient(adjoint, jnp.asarray(block)))
        del block
    for first in range(0, nocc, occupied_width):
        tile = occupied[first:first+occupied_width]
        block = mo_pair_rows(integrals, occupied, tile).reshape(nocc, len(tile), nocc, nvir)
        rotations[:, first:first+len(tile)] += np.asarray(_occupied_rotation_gradient(adjoint, jnp.asarray(block)))
        del block
    gradient = np.empty((nao, nao))
    gradient[:nocc, :nocc] = .5*(oo+oo.T)
    gradient[nocc:, nocc:] = .5*(vv+vv.T)
    # The same symmetric perturbation appears in both off-diagonal Fock blocks.
    gradient[nocc:, :nocc] = .5*rotations/gaps.T
    gradient[:nocc, nocc:] = gradient[nocc:, :nocc].T
    if not np.isfinite(gradient).all():
        raise ValueError('Nonfinite PT2 AD source gradient')
    return gradient, {
        'ad_virtual_block_size': virtual_width,
        'ad_occupied_block_size': occupied_width,
        'ad_workspace_limit_mb': float(max_memory),
    }
