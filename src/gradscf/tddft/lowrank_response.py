from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp
from jax.lax import Precision
from jaxtyping import Array


def build_restricted_lowrank_mo_response_action(
    j_factors: Array,
    k_factors: Array | None,
    orbo: Array,
    orbv: Array,
    hybrid_fraction: Any,
    *,
    include_exchange: bool,
    dtype: Any,
) -> Callable[..., Array]:
    """Build a restricted low-rank two-electron response action.

    The same contraction covers full DF and RIS.  DF passes the same factor tensor
    for J and K, while RIS can pass separate minimal auxiliary factors for each
    term.
    """

    from ..integrals.molecular.jk import _sum_packed_df

    if include_exchange and k_factors is None:
        raise ValueError("K low-rank factors are required for hybrid response.")
    alpha = jnp.asarray(hybrid_fraction, dtype=dtype)
    orbo = jnp.asarray(orbo, dtype=dtype)
    orbv = jnp.asarray(orbv, dtype=dtype)
    nocc, nvir = orbo.shape[1], orbv.shape[1]

    def prepare(factors, coulomb, exchange):
        source = jnp.asarray(factors, dtype=dtype)
        packed = source.ndim == 2

        def project(block):
            def panel(left, right):
                return jnp.einsum("Qpq,pi,qj->Qij", block, left, right, precision=Precision.HIGHEST)
            ov = panel(orbo, orbv)
            vo = ov.swapaxes(1, 2) if packed else panel(orbv, orbo)
            return (ov, vo, panel(orbo, orbo) if exchange else None,
                    panel(orbv, orbv) if exchange else None)

        # Dense DF retains its one-time transform. For packed inputs never
        # retain Qvv over the full auxiliary space, even for a single RHS.
        cached = None if packed else project(source)

        def apply(x, bottom_density, bottom_projection):
            def contract(panels):
                ov, vo, oo, vv = panels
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

            if cached is not None:
                return contract(cached)
            return _sum_packed_df(source, orbo.shape[0], jnp.zeros_like(x),
                                  lambda block: contract(project(block)))
        return apply

    shared = include_exchange and j_factors is k_factors
    primary = prepare(j_factors, True, shared)
    secondary = prepare(k_factors, False, True) if include_exchange and not shared else None

    def action(values: Array, *, bottom_density: bool, bottom_projection: bool) -> Array:
        source = jnp.asarray(values, dtype=dtype)
        x = source.reshape(-1, nocc, nvir)
        out = primary(x, bottom_density, bottom_projection)
        if secondary is not None:
            out = out + secondary(x, bottom_density, bottom_projection)
        return out.reshape(source.shape)

    return action
