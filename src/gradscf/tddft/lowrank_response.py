from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.lax import Precision
from jaxtyping import Array


_AUX_GROUP = 4
_RI_TILE_BYTES = 256 << 20


def _group_exchange(nout, nocc, nvec):
    # Tiny products are launch-bound. With a large output the direct GEMM
    # already has enough independent work and avoids the partial sums.
    return nout >= 24 and nout * nocc * nvec < (1 << 18)


def dense_response_layout(naux, nmo, nocc, nvec, itemsize):
    """Bound the two MO panels, exchange products and partial reductions."""
    # A mapped RPA adjoint can carry up to eight X/Y pairs outside the action.
    row = itemsize * (nmo**2 + 2 * max(16, nvec) * nocc * nmo)
    budget = max(row, _RI_TILE_BYTES)
    return min(naux, budget // row), min(naux * row, budget)


def _exchange_back(right, product):
    """Reduce Q and the shared orbital index in short independent GEMMs."""
    q, a, s = right.shape
    group = _AUX_GROUP
    stop = q // group * group

    def direct(start=0):
        return jnp.einsum("Qas,Qsni->nia", right[start:], product[start:],
                          precision=Precision.HIGHEST)

    if stop < 2 * group or not _group_exchange(a, product.shape[3], product.shape[2]):
        return direct()

    def grouped():
        blocks = stop // group
        panel = right[:stop].reshape(blocks, group, a, s)
        terms = product[:stop].reshape(blocks, group, s, *product.shape[2:])
        result = jnp.einsum("hQas,hQsni->hnia", panel, terms, precision=Precision.HIGHEST).sum(0)
        return result if stop == q else result + direct(stop)

    return jax.lax.platform_dependent(cuda=grouped, default=direct)


def _dense_exchange(left, right, values, *, pair=False, aux_chunk_size=None):
    """Contract OO/VV against X or OV/VO against X.T without forming ijab."""
    from ..integrals.molecular.jk import _sum_df_tiles

    def contract(l, r):
        def project(z):
            return jnp.einsum("Qij,njs->Qsni", l, z, precision=Precision.HIGHEST)

        def fused(z):
            return _exchange_back(r, project(z))

        if pair and len(values) <= 4:
            # The narrow CPU products share one contiguous (Q,s,a) right
            # panel. Splitting only K keeps the common charge projection.
            def narrow(z):
                panel = r.swapaxes(1, 2)
                rows = [jnp.einsum("Qsa,Qsni->nia", panel, project(row),
                                   precision=Precision.HIGHEST) for row in jnp.split(z, 2)]
                return jnp.concatenate(rows)

            return jax.lax.platform_dependent(values, cpu=narrow, default=fused)
        return fused(values)

    q, nocc, _ = left.shape
    nvir = right.shape[1]
    width, _ = dense_response_layout(q, nocc + nvir, nocc, len(values), values.dtype.itemsize)
    if aux_chunk_size is not None:
        width = min(width, aux_chunk_size)

    def reduce(limit):
        if limit == q:
            return contract(left, right)
        initial = jnp.zeros((len(values), nocc, nvir), dtype=values.dtype)
        return _sum_df_tiles(left, limit, initial, contract, companion=right)

    # Limit the working set of many simultaneous trial vectors on CPU.
    if width > 64 and len(values) > 8:
        return jax.lax.platform_dependent(cpu=lambda: reduce(64), default=lambda: reduce(width))
    return reduce(width)


def _swap_rows(values):
    return jnp.concatenate(jnp.split(values, 2)[::-1], axis=0)


def _mo_coulomb(vo, ov, values, aux_chunk_size, *, pair=False, bottom_density=False,
                bottom_projection=False):
    """Both factor orientations use the (Q,i,a) layout."""
    from ..integrals.molecular.jk import _sum_df_tiles

    def contract(forward, reverse):
        left = reverse if bottom_density else forward
        right = reverse if bottom_projection else forward
        rho = jnp.einsum("Qia,nia->nQ", left, values, precision=Precision.HIGHEST)
        if pair:
            rho += _swap_rows(jnp.einsum("Qia,nia->nQ", reverse, values,
                                         precision=Precision.HIGHEST))
        return 2 * jnp.einsum("Qia,nQ->nia", right, rho, precision=Precision.HIGHEST)

    if aux_chunk_size is None or len(vo) <= aux_chunk_size:
        return contract(vo, ov)
    return _sum_df_tiles(vo, aux_chunk_size, jnp.zeros_like(values), contract, companion=ov)


def _packed_exchange_a(b, oo, t):
    """Sum O_Q T B_Q using the symmetry of unpacked AO factors."""
    def occupied_first():
        tmp = jnp.einsum("Qij,njq->Qqni", oo, t, precision=Precision.HIGHEST)
        return _exchange_back(b.swapaxes(1, 2), tmp)

    # Narrow trial panels still benefit from splitting the long AO sum.
    if b.shape[1] < 384 or t.size < (1 << 17):
        return occupied_first()

    def ao_first():
        # Finish over Q and occupied columns instead of Q and all AOs.
        tmp = jnp.einsum("Qpq,njq->Qpnj", b, t, precision=Precision.HIGHEST)
        return jnp.einsum("Qpnj,Qij->nip", tmp, oo, precision=Precision.HIGHEST)

    return jax.lax.platform_dependent(cuda=ao_first, default=occupied_first)


def packed_response_layout(naux, nao, nocc, nvec, itemsize):
    """Bound packed and expanded AO rows, L, O and both exchange intermediates."""
    pair = nao * (nao + 1) // 2
    # Only single-row calls may hide the outer GMRES vmap. Explicit blocks
    # already carry their actual X/Y count, so charge them at their own width.
    rows = 16 if nvec <= 2 else nvec
    fixed = 2*pair + nao**2 + nocc*(nao + nocc)

    def row_size(count, grouped):
        partial = (count * nocc * nao + _AUX_GROUP - 1) // _AUX_GROUP if grouped else 0
        return itemsize * (fixed + count*nocc*(nao + nocc) + partial)

    row = row_size(rows, _group_exchange(nao, nocc, nvec))
    limit = max(1, min(64, (naux + 1)//2))
    budget = max(row, _RI_TILE_BYTES)
    # Reserve the upper envelope over every smaller microbatch as well.
    peak = row_size(max(16, nvec), True)
    return min(limit, budget // row), min(limit * peak, max(peak, _RI_TILE_BYTES))


def _packed_action(factors, co, cv, alpha, coulomb, exchange, cache_half, aux_chunk_size):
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

    def tile_size(count):
        width, _ = packed_response_layout(q, nao, no, count, factors.dtype.itemsize)
        return min(width, aux_chunk_size) if aux_chunk_size is not None else width

    cached = None
    if cache_half and q:
        # Local to this response and this metric. The checkpoint keeps
        # both orbital and factor derivatives without storing dense AO tiles.
        def project(row):
            left = jnp.matmul(unpack_factors(row[None], nao)[0], co, precision=precision)
            return left if exchange else jnp.matmul(left.T, cv, precision=precision)

        cached = jax.lax.map(jax.checkpoint(project), factors, batch_size=tile_size(1))

    def apply(x, bottom_density=False, bottom_projection=False, *, y=None):
        pair = y is not None
        if pair and not exchange:
            j = apply(x + y)
            return j, j
        if cached is not None and not exchange:
            return _mo_coulomb(cached, cached, x, aux_chunk_size)
        values = jnp.concatenate((x, y), axis=0) if pair else x
        t = jnp.matmul(values, cv.T, precision=precision)
        if not q:
            return (x*0., y*0.) if pair else x*0.
        same = bottom_density == bottom_projection

        def contract(tile, left=None):
            b = unpack_factors(tile, nao)
            if left is None:
                left = jnp.einsum("Qpq,qi->Qpi", b, co, precision=precision)
            result = jnp.zeros_like(t)
            cross = None
            if exchange and (pair or not same):
                cross = jnp.einsum("Qqi,njq->Qjni", left, t, precision=precision)
            if coulomb:
                if cross is not None:
                    # The Coulomb charge is the occupied trace of T @ (B_Q Co).
                    rho = jnp.trace(cross, axis1=1, axis2=3).T
                else:
                    rho = jnp.einsum("Qpi,nip->nQ", left, t, precision=precision)
                if pair:
                    rho = rho[:len(x)] + rho[len(x):]
                j = 2 * jnp.einsum("Qpi,nQ->nip", left, rho, precision=precision)
                result = jnp.concatenate((j, j), axis=0) if pair else j
            if exchange and (pair or same):
                oo = jnp.einsum("Qpi,pj->Qij", left, co, precision=precision)
                result -= alpha * _packed_exchange_a(b, oo, t)
            if cross is not None:
                k = _exchange_back(left, cross)
                if pair:
                    k = _swap_rows(k)
                result -= alpha * k
            return result

        ao = _sum_df_tiles(factors, tile_size(len(t)), jnp.zeros_like(t), contract, companion=cached)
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
    aux_chunk_size: int | None = None,
    need_b_terms: bool = True,
    exchange_window: tuple[int, int] | None = None,
) -> Callable[..., Array]:
    """Build a restricted low-rank two-electron response action.

    The same contraction covers full DF and RIS.  DF passes the same factor tensor
    for J and K, while RIS can pass separate minimal auxiliary factors for each
    term. A static (occupied, virtual) exchange window projects K on both
    sides onto the last occupied and first virtual columns. J always acts
    on the full transition space. A TDA-only K table needs just OO and VV.
    """

    from ._ris_stream import StreamedFit, streamed_action

    if include_exchange and k_factors is None:
        raise ValueError("K low-rank factors are required for hybrid response.")
    orbo = jnp.asarray(orbo, dtype=dtype)
    orbv = jnp.asarray(orbv, dtype=dtype)
    nocc, nvir = orbo.shape[1], orbv.shape[1]
    if aux_chunk_size is not None and (type(aux_chunk_size) is not int or aux_chunk_size < 1):
        raise ValueError("aux_chunk_size must be a positive integer")
    if exchange_window is not None:
        if (not isinstance(exchange_window, tuple) or len(exchange_window) != 2
                or any(type(c) is not int or not 1 <= c <= n
                       for c, n in zip(exchange_window, (nocc, nvir)))):
            raise ValueError("exchange_window must give positive occupied and virtual counts within the MO space")
        if exchange_window == (nocc, nvir):
            exchange_window = None
        else:
            no, nv = exchange_window
            active = (slice(None), slice(-no, None), slice(None, nv))

    def prepare(factors, coulomb, exchange, fraction=hybrid_fraction):
        co, cv = orbo, orbv
        if exchange and exchange_window is not None:
            co, cv = orbo[:, -no:], orbv[:, :nv]
        alpha = jnp.asarray(fraction, dtype=dtype)
        if isinstance(factors, StreamedFit):
            if factors.orbital.nao != co.shape[0]:
                raise ValueError("Streamed fit and orbital dimensions differ")
            return streamed_action(factors, co, cv, alpha, exchange=exchange)
        source = jnp.asarray(factors, dtype=dtype)
        if source.ndim == 2:
            if source.shape[1] != orbo.shape[0] * (orbo.shape[0] + 1) // 2:
                raise ValueError("Packed DF factors must match the AO dimension")
            return _packed_action(source, co, cv, alpha, coulomb, exchange, cache_half,
                                  aux_chunk_size)

        def panel(left, right):
            if aux_chunk_size is not None and len(source) > aux_chunk_size:
                def project(row):
                    return jnp.einsum("pq,pi,qj->ij", row, left, right, precision=Precision.HIGHEST)
                return jax.lax.map(jax.checkpoint(project), source, batch_size=aux_chunk_size)
            return jnp.einsum("Qpq,pi,qj->Qij", source, left, right, precision=Precision.HIGHEST)

        # Dense factors can be ordered. Preserve the two independent orientations.
        if coulomb or need_b_terms:
            ov, vo = panel(co, cv), panel(cv, co)
        if exchange:
            oo, vv = panel(co, co), panel(cv, cv)

        def apply(x, bottom_density=False, bottom_projection=False, *, y=None):
            pair = y is not None
            values = jnp.concatenate((x, y), axis=0) if pair else x
            same = bottom_density == bottom_projection
            out = jnp.zeros_like(values)
            if coulomb:
                out = _mo_coulomb(vo.swapaxes(1, 2), ov, values, aux_chunk_size, pair=pair,
                                  bottom_density=bottom_density, bottom_projection=bottom_projection)
            if exchange and (pair or same):
                out -= alpha * _dense_exchange(oo, vv, values, pair=pair, aux_chunk_size=aux_chunk_size)
            if exchange and (pair or not same):
                k = _dense_exchange(ov, vo, values.swapaxes(1, 2), pair=pair, aux_chunk_size=aux_chunk_size)
                out -= alpha * (_swap_rows(k) if pair else k)
            return (out[:len(x)], out[len(x):]) if pair else out

        return apply

    shared = (include_exchange and j_factors is k_factors and exchange_window is None
              and not isinstance(j_factors, StreamedFit))
    primary = prepare(j_factors, True, shared)
    secondary = None
    if lr_factors is not None and lr_correction != 0.:
        if include_exchange and not shared:
            raise ValueError("Range-separated exchange requires the full-range J/K table.")
        secondary = prepare(lr_factors, False, True, lr_correction)
    elif include_exchange and not shared:
        secondary = prepare(k_factors, False, True)

    def apply(x, bottom_density=False, bottom_projection=False, *, y=None):
        out = primary(x, bottom_density, bottom_projection, y=y)
        if secondary is None:
            return out
        if exchange_window is None:
            k = secondary(x, bottom_density, bottom_projection, y=y)
            return jax.tree.map(jnp.add, out, k)
        k = secondary(x[active], bottom_density, bottom_projection,
                      y=None if y is None else y[active])
        return jax.tree.map(lambda j, v: j.at[active].add(v), out, k)

    def action(values: Array, *, bottom_density: bool, bottom_projection: bool) -> Array:
        if not need_b_terms and bottom_density != bottom_projection:
            raise ValueError("A TDA-only action does not include B terms")
        source = jnp.asarray(values, dtype=dtype)
        x = source.reshape(-1, nocc, nvir)
        return apply(x, bottom_density, bottom_projection).reshape(source.shape)

    if need_b_terms:
        action.pair = lambda x, y: apply(jnp.asarray(x, dtype=dtype), y=jnp.asarray(y, dtype=dtype))
    return action
