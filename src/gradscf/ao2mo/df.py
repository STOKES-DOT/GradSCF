"""Selected three-index DF factors with bounded auxiliary workspaces."""
from functools import partial
from math import prod

import jax
import jax.numpy as jnp

from ..integrals.molecular.host_ri import HostRIFactors
from gradscf._memory import (DEFAULT_MAX_MEMORY_MB, array_device, array_storage_bytes,
                             validate_memory_mb, validate_reserved_bytes, workspace_bytes)


@jax.jit
def project_ri_windows(block, windows):
    """Finish ordered MO windows of a packed or left-projected 3c tile.

    For projected input each left panel is an index array into a shared
    set of columns. For packed input it contains the actual coefficients.
    """
    if block.ndim == 2:
        from gradscf.integrals.molecular.density_fitting import unpack_factors
        dense = unpack_factors(block, windows[0][0].shape[0])

    panels = []
    for left, right in windows:
        if block.ndim == 2:
            panel = jnp.einsum("Qij,ip,ja->Qpa", dense, left, right, precision="highest")
        else:
            panel = jnp.einsum("Qpj,ja->Qpa", block[:, left], right, precision="highest")
        panels.append(panel.reshape(block.shape[0], -1))
    return jnp.concatenate(panels, axis=1)


def _project_pairs(block, cs, pairs):
    """Project each ordered pair once, sharing matching first contractions."""
    halves, result = {}, {}
    for i, j in pairs:
        left, right = cs[i], cs[j]
        # A low-precision half cannot serve a higher-precision pair.
        dtype = jnp.result_type(block, left, right)
        if left.shape[1] <= right.shape[1]:
            key = (0, i, dtype)
            if key not in halves:
                halves[key] = jnp.einsum("Lpq,pP->LPq", block, left.astype(dtype), precision="highest")
            result[i, j] = jnp.einsum("LPq,qQ->LPQ", halves[key], right, precision="highest")
        else:
            key = (1, j, dtype)
            if key not in halves:
                halves[key] = jnp.einsum("Lpq,qQ->LpQ", block, right.astype(dtype), precision="highest")
            result[i, j] = jnp.einsum("LpQ,pP->LPQ", halves[key], left, precision="highest")
    return result


def _df_pairs(requests):
    return tuple(dict.fromkeys(p for r in requests for p in (r[:2], r[-2:])))


def _output(factors, cs, request):
    leading = (factors.shape[0],) if len(request) == 2 else ()
    return (leading + tuple(cs[i].shape[1] for i in request),
            jnp.result_type(factors.dtype, *(cs[i] for i in request)))


@partial(jax.jit, static_argnames=("group", "rows"))
def _transform_df_blocks(factors, cs, group, rows, cached=None):
    """One tile loop for selected Q panels, ERIs or a mixture of both."""
    q = factors.shape[0]
    pairs = _df_pairs(group)
    cached = {} if cached is None else cached
    missing = tuple(p for p in pairs if p not in cached)
    reused = tuple(p for p in pairs if p in cached)

    def contract(start, count):
        def tile(x):
            return jax.lax.dynamic_slice_in_dim(x, start, count, axis=0)
        panels = {pair: tile(cached[pair]) for pair in reused}
        if missing:
            block = factors.read(start, count) if isinstance(factors, HostRIFactors) else tile(factors)
            if factors.ndim == 2:
                from gradscf.integrals.molecular.density_fitting import unpack_factors
                block = unpack_factors(block, cs[0].shape[0])
            panels.update(_project_pairs(block, cs, missing))
        return tuple(panels[r] if len(r) == 2 else
                     jnp.einsum("Lpq,Lrs->pqrs", panels[r[:2]], panels[r[2:]], precision="highest")
                     for r in group)

    if rows == q:
        return jax.checkpoint(lambda: contract(0, q))()

    def update(start, count, values):
        return tuple(jax.lax.dynamic_update_slice_in_dim(value, panel, start, axis=0)
                     if len(r) == 2 else value + panel
                     for r, value, panel in zip(group, values, contract(start, count)))

    def step(index, values):
        return update(index*rows, rows, values)
    full, tail = divmod(q, rows)
    initial = tuple(jnp.zeros(*_output(factors, cs, r)) for r in group)
    values = jax.lax.fori_loop(0, full, jax.checkpoint(step, prevent_cse=False), initial)
    if tail:
        values = jax.checkpoint(lambda v: update(full*rows, tail, v))(values)
    return values


def _df_requests(factors, cs, requests, cached, max_memory, reserved_bytes):
    """Joint budget and tile loop for requested MO factors and derived ERIs."""
    if factors.ndim not in (2, 3):
        raise ValueError("Supply dense or lower-triangular packed AO factors")
    q, n = factors.shape[0], cs[0].shape[0]
    packed = factors.ndim == 2
    if factors.shape[1:] != ((n*(n+1)//2,) if packed else (n, n)):
        raise ValueError("Supply dense or lower-triangular packed AO factors matching the coefficient matrices")
    if any(jnp.issubdtype(a.dtype, jnp.complexfloating) for a in (factors, *cs)):
        raise NotImplementedError("DF transformations require real arrays")
    info = {r: _output(factors, cs, r) for r in requests}
    outputs = sum((2 if len(r) == 2 else 3)*prod(s)*dt.itemsize for r, (s, dt) in info.items())
    host = isinstance(factors, HostRIFactors)
    # A host table lives outside the device budget. Its packed transfer
    # panel, unpacked rows and the full requested Qia output still count.
    resident = array_storage_bytes(None if host else factors, *cs)
    available = workspace_bytes(max_memory, device=array_device(factors, *cs),
        resident_bytes=reserved_bytes + resident + outputs)
    active = tuple(r for r in requests if q and prod(info[r][0]))

    def plan(group):
        pairs = _df_pairs(group)
        missing = tuple(pair for pair in pairs if pair not in cached)
        item = max(info[r][1].itemsize for r in group)
        size = sum(cs[i].shape[1]*cs[j].shape[1] for i, j in pairs)
        # Charge one shared AO tile plus all live half transforms and pair panels.
        scratch = 3 * size * item
        if missing:
            scratch += item * (n*n + 2*n*sum(min(cs[i].shape[1], cs[j].shape[1]) for i, j in missing))
            if packed:
                scratch += (factors.shape[1] + 2*n*n)*factors.dtype.itemsize
        casts = sum(cs[i].size*item for pair in missing for i in pair if cs[i].dtype.itemsize < item)
        rows = min(64 if packed and missing else q, q, max(0, available - casts)//scratch)
        if host:
            rows = min(rows, (q+1)//2)
        return group, rows

    plans = [plan(active)] if active else []
    if plans and not plans[0][-1]:
        # Preflight all independent minima before issuing any contractions.
        plans = [plan((r,)) for r in active]
        if any(not p[-1] for p in plans):
            raise ValueError("Minimum DF factor workspace exceeds the memory budget")

    result = {r: jnp.zeros(*info[r]) for r in requests if r not in active}
    for group, rows in plans:
        result.update(zip(group, _transform_df_blocks(factors, cs, group, rows, cached)))
    return result


def transform_df_factors(factors, left, right, *, max_memory=DEFAULT_MAX_MEMORY_MB,
                          reserved_bytes=0):
    """Return B[Q,i,a] without a four-index output or a padded AO-factor copy.

    Accept dense (Q,nao,nao) or symmetric lower-triangular packed (Q,npair)
    factors in NumPy tril_indices order. Dense factors retain their ordering.
    Packed factors expand one auxiliary tile at a time. The complete requested
    Qia output is mandatory; only the auxiliary contraction workspace is tiled.
    Checkpointing recomputes block intermediates in AD. The necessary input
    cotangent and arbitrary outer AD/allocator storage remain outside this plan.
    """
    maximum, reserved = validate_memory_mb(max_memory), validate_reserved_bytes(reserved_bytes)
    factors, left, right = map(jnp.asarray, (factors, left, right))
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError('Supply two coefficient matrices in the same AO basis')
    return _df_requests(factors, (left, right), ((0, 1),), {}, maximum, reserved)[0, 1]
