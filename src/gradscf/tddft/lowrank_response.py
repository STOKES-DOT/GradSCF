from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.lax import Precision
from jaxtyping import Array


def packed_response_layout(naux, nao, nocc, nvec, itemsize):
    """Bound packed and expanded AO rows, L, O and both exchange intermediates."""
    pair = nao * (nao + 1) // 2
    row = itemsize * (2*pair + nao**2 + (1 + nvec)*nocc*(nao + nocc))
    limit = max(1, min(64, (naux + 1)//2))
    budget = max(row, 256 << 20)
    # Reserve the upper envelope over every smaller microbatch as well.
    return min(limit, budget // row), min(limit * row, budget)


def _packed_action(factors, co, cv, alpha, coulomb, exchange, cache_half):
    """Apply symmetric RI factors in a mixed occupied/AO representation.

    T = X Cv.T, L = B Co and O = Co.T L. The two exchange terms in AO
    columns are O T B and (L.T T.T) L.T. Project back with Cv only once
    after summing the auxiliary tiles. No Q x nvir x nvir array is needed.
    """
    from ..integrals.molecular.density_fitting import unpack_factors
    from ..integrals.molecular.jk import _sum_df_tiles

    nao, no = co.shape
    q = factors.shape[0]
    precision = Precision.HIGHEST
    cached = None
    if cache_half and exchange and q:
        # Local to this response and this metric. The checkpoint keeps
        # both orbital and factor derivatives without storing dense AO tiles.
        def project(row):
            return jnp.matmul(unpack_factors(row[None], nao)[0], co, precision=precision)

        width, _ = packed_response_layout(q, nao, no, 1, factors.dtype.itemsize)
        cached = jax.lax.map(jax.checkpoint(project), factors, batch_size=width)

    def apply(x, bottom_density=False, bottom_projection=False, *, y=None):
        pair = y is not None
        if pair and not exchange:
            j = apply(x + y)
            return j, j
        values = jnp.concatenate((x, y), axis=0) if pair else x
        t = jnp.matmul(values, cv.T, precision=precision)
        if not q:
            return (x*0., y*0.) if pair else x*0.
        charge = t[:len(x)] + t[len(x):] if pair else t
        same = bottom_density == bottom_projection

        def contract(tile, left=None):
            b = unpack_factors(tile, nao)
            if left is None:
                left = jnp.einsum("Qpq,qi->Qpi", b, co, precision=precision)
            result = jnp.zeros_like(t)
            if coulomb:
                rho = jnp.einsum("Qpi,nip->nQ", left, charge, precision=precision)
                j = 2 * jnp.einsum("Qpi,nQ->nip", left, rho, precision=precision)
                result = jnp.concatenate((j, j), axis=0) if pair else j
            if exchange and (pair or same):
                oo = jnp.einsum("Qpi,pj->Qij", left, co, precision=precision)
                tmp = jnp.einsum("Qij,njq->Qqni", oo, t, precision=precision)
                result -= alpha * jnp.einsum("Qqp,Qqni->nip", b, tmp, precision=precision)
            if exchange and (pair or not same):
                tmp = jnp.einsum("Qqi,njq->Qjni", left, t, precision=precision)
                k = jnp.einsum("Qpj,Qjni->nip", left, tmp, precision=precision)
                if pair:
                    k = jnp.concatenate((k[len(x):], k[:len(x)]), axis=0)
                result -= alpha * k
            return result

        width, _ = packed_response_layout(q, nao, no, len(t), t.dtype.itemsize)
        ao = _sum_df_tiles(factors, width, jnp.zeros_like(t), contract, companion=cached)
        out = jnp.matmul(ao, cv, precision=precision)
        return (out[:len(x)], out[len(x):]) if pair else out

    return apply


def build_restricted_lowrank_mo_response_action(
    j_factors: Array,
    k_factors: Array | None,
    orbo: Array,
    orbv: Array,
    hybrid_fraction: Any,
    *,
    include_exchange: bool,
    dtype: Any,
    lr_factors: Array | None = None,
    lr_correction: float = 0.,
    cache_half: bool = False,
) -> Callable[..., Array]:
    """Build a restricted low-rank two-electron response action.

    The same contraction covers full DF and RIS.  DF passes the same factor tensor
    for J and K, while RIS can pass separate minimal auxiliary factors for each
    term.
    """

    if include_exchange and k_factors is None:
        raise ValueError("K low-rank factors are required for hybrid response.")
    orbo = jnp.asarray(orbo, dtype=dtype)
    orbv = jnp.asarray(orbv, dtype=dtype)
    nocc, nvir = orbo.shape[1], orbv.shape[1]

    def prepare(factors, coulomb, exchange, fraction=hybrid_fraction):
        alpha = jnp.asarray(fraction, dtype=dtype)
        source = jnp.asarray(factors, dtype=dtype)
        if source.ndim == 2:
            if source.shape[1] != orbo.shape[0] * (orbo.shape[0] + 1) // 2:
                raise ValueError("Packed DF factors must match the AO dimension")
            return _packed_action(source, orbo, orbv, alpha, coulomb, exchange, cache_half)

        def panel(left, right):
            return jnp.einsum("Qpq,pi,qj->Qij", source, left, right, precision=Precision.HIGHEST)

        # Dense factors can be ordered. Preserve the two independent orientations.
        ov, vo = panel(orbo, orbv), panel(orbv, orbo)
        if exchange:
            oo, vv = panel(orbo, orbo), panel(orbv, orbv)

        def apply(x, bottom_density, bottom_projection):
            out = jnp.zeros_like(x)
            if coulomb:
                left = ov if bottom_density else vo.swapaxes(1, 2)
                right = ov if bottom_projection else vo.swapaxes(1, 2)
                rho = 2. * jnp.einsum("Qia,nia->nQ", left, x, precision=Precision.HIGHEST)
                out = jnp.einsum("Qia,nQ->nia", right, rho, precision=Precision.HIGHEST)
            if exchange:
                if bottom_density == bottom_projection:
                    k = jnp.einsum("Qij,Qab,njb->nia", oo, vv, x, precision=Precision.HIGHEST)
                else:
                    k = jnp.einsum("Qaj,Qib,njb->nia", vo, ov, x, precision=Precision.HIGHEST)
                out = out - alpha*k
            return out

        return apply

    shared = include_exchange and j_factors is k_factors
    primary = prepare(j_factors, True, shared)
    secondary = None
    if lr_factors is not None and lr_correction != 0.:
        if include_exchange and not shared:
            raise ValueError("Range-separated exchange requires the full-range J/K table.")
        secondary = prepare(lr_factors, False, True, lr_correction)
    elif include_exchange and not shared:
        secondary = prepare(k_factors, False, True)

    def action(values: Array, *, bottom_density: bool, bottom_projection: bool) -> Array:
        source = jnp.asarray(values, dtype=dtype)
        x = source.reshape(-1, nocc, nvir)
        out = primary(x, bottom_density, bottom_projection)
        if secondary is not None:
            out = out + secondary(x, bottom_density, bottom_projection)
        return out.reshape(source.shape)

    other = lr_factors if lr_factors is not None else k_factors
    if jnp.ndim(j_factors) == 2 and (secondary is None or jnp.ndim(other) == 2):
        def pair(x, y):
            x, y = jnp.asarray(x, dtype=dtype), jnp.asarray(y, dtype=dtype)
            a, b = primary(x, y=y)
            if secondary is not None:
                ka, kb = secondary(x, y=y)
                a, b = a + ka, b + kb
            return a, b
        action.pair = pair
    return action
