"""Bare four-center matrix GW in the fixed MO frame, without fitting.

V is stored in s4 ordering. The entries of the unwhitened bubble sum
both orientations of each off-diagonal pair. Wc = (I - V chi)^-1 V chi V
therefore requires neither an inverse nor a square root of the bare ERI.
"""
import jax
import jax.numpy as jnp

from .._memory import (DEFAULT_MAX_MEMORY_MB, array_device, tree_storage_bytes,
                       validate_reserved_bytes, workspace_bytes)
from ..ao2mo import transform_eri_blocks
from ..integrals.molecular.eri import _pair_metadata


def prepare(coeff, source, grid, *, max_memory, reserved_bytes, other):
    """Transform the four-center source once, retaining only the MO triangle."""
    budget = DEFAULT_MAX_MEMORY_MB if max_memory is None else max_memory
    n = coeff.shape[1]
    q = n*(n+1)//2
    reserved = validate_reserved_bytes(reserved_bytes) + tree_storage_bytes(other, grid)
    available = workspace_bytes(budget, resident_bytes=reserved+tree_storage_bytes(source, coeff),
                                device=array_device(coeff))
    # Bound both packed dielectric storage and the transient MO tensor.
    # The sparse-grid path samples chi and fits Wc, while the uniform grid keeps
    # the full reference and dressed frequency/time series.
    if hasattr(grid, "fit_b_iw"):
        channels = 2*(grid.boson.size + grid.fit_b_iw.shape[0])+20
    else:
        channels = 14*(2*grid.nw+1)+24
    words = max(6*n**4, channels*q*q + (32*grid.nw+24)*n*n)
    if 8*words > available:
        raise ValueError("Four-center scGW forward workspace exceeds max_memory")
    packed = source.get("eri_pair_matrix")
    if packed is not None and jnp.ndim(packed) == 1:
        nao = coeff.shape[0]
        npair = nao*(nao+1)//2
        if jnp.size(packed) != npair*(npair+1)//2:
            raise ValueError("Invalid s8 AO ERI size")
        if 24*npair**2 > available:
            raise ValueError("Expanding s8 AO integrals exceeds max_memory")
        reserved += tree_storage_bytes(packed)
        source = dict(eri_pair_matrix=jnp.asarray(packed)[_pair_metadata(npair)[2]])
    eri, = transform_eri_blocks((coeff,), ((0, 0, 0, 0),), **source,
                                max_memory=budget, reserved_bytes=reserved)
    # Project both primal and tangent onto real permutation symmetry.
    eri = .5*(eri+eri.swapaxes(0, 1))
    eri = .5*(eri+eri.swapaxes(2, 3))
    i, j, _, _ = _pair_metadata(n)
    v = eri[i[:, None], j[:, None], i, j]
    return .5*(v+v.T)


def rotate_products(c):
    """Coefficients of unordered product densities in the static Fock frame."""
    i, j, _, _ = _pair_metadata(c.shape[0])
    terms = c[i, :, None]*c[j, None, :]
    return terms + jnp.where((i != j)[:, None, None], terms.swapaxes(-1, -2), 0.)


def bubble(g, reverse):
    """-2 Tr(G(tau) G(beta-tau)) with the two density pairs left open."""
    i, j, _, _ = _pair_metadata(g.shape[-1])

    def rows(p, q):
        a = g[..., q[:, None], i] * reverse[..., j, p[:, None]]
        b = g[..., q[:, None], j] * reverse[..., i, p[:, None]]
        return a+jnp.where(i != j, b, 0.)

    return -2*(rows(i, j)+jnp.where((i != j)[:, None], rows(j, i), 0.))


def screen(chi, v):
    """A single bare-ERI or whitened dielectric solve in its original basis."""
    product = chi if v is None else v @ chi
    rhs = product if v is None else product @ v
    return jnp.linalg.solve(jnp.eye(chi.shape[0], dtype=chi.dtype)-product, rhs)


def contract(g, wc):
    """Contract G_kl Wc_(ik,lj) for static or time-dependent interactions."""
    pair = _pair_metadata(g.shape[-1])[2]
    # Limit the unpacked ERI to a single time sample.
    def at_time(x, w):
        tensor = w[pair[:, :, None, None], pair]
        return jnp.einsum("...kl,iklj->...ij", x, tensor)
    if wc.ndim == 2:
        return at_time(g, wc)
    return jax.lax.map(jax.checkpoint(lambda gw: at_time(*gw)), (g, wc))
