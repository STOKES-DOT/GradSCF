"""CUDA lowering for dynamic Cartesian ERI windows and coordinate products."""
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from ...._native import register_integrals
from .libintx_jk import _cache_size, _schedule


def supports_slab(n, shape):
    # Cap repeated scans of the canonical quartet set on very narrow windows.
    # The two staging buffers in the native AO2MO plan cover metadata and cache.
    slots = prod(shape)
    metadata = 4 * (3 * (n*(n+1)//2) + 8*n + 16)
    return n <= 65535 and n**4 <= 16*slots and metadata <= 8*slots


def cuda_slab_rule(atoms_key, basis_key, cart, shape, transpose, via_host, env, *args, strict=False):
    """Use native CPU diagnostics only when automatic placement permits it."""
    def host():
        return via_host(env, *args)

    max_l = max(row[1] for row in basis_key)
    n = sum((l+1)*(l+2)//2 * nc for _, l, _, nc, *_ in basis_key)
    if max_l > 4 or (not cart and max_l > 1) or not supports_slab(n, shape):
        if strict:
            raise NotImplementedError("GPU ERI slab requires an eligible Cartesian s–g window.")
        return host()
    if not hasattr(register_integrals(), "GradSCFLibintXSlabCUDA"):
        if strict:
            raise RuntimeError("Rebuild the CUDA integral extension for ERI slabs.")
        return host()
    ao, (pairs, _, ends), _, offsets, _, exponents = _schedule(atoms_key, basis_key, True)
    *vectors, bounds = args
    empty = jnp.empty(0, env.dtype)
    tangent = vectors[0] if len(vectors) == 2 else empty
    vector = vectors[-1] if vectors else empty
    words = _cache_size(ends[-1], max_l, bool(vectors), bool(tangent.size))
    if words > prod(shape):
        words = 0
    starts = np.zeros(len(pairs), dtype=np.int32)
    if words:
        starts[1:] = ends[:-1]
    window = jnp.asarray(offsets)[bounds]

    def device():
        op = jax.ffi.ffi_call("gradscf_libintx_slab_cuda_v1",
            (jax.ShapeDtypeStruct(env.shape if transpose else shape, env.dtype),
             jax.ShapeDtypeStruct((words,), env.dtype)), vmap_method="sequential")
        result, _ = op(jnp.asarray(ao), jnp.asarray(np.column_stack((pairs, starts))),
                       env, jnp.concatenate((bounds, window)), tangent, vector,
                       transpose=np.int32(transpose), max_l=np.int32(max_l))
        return result

    valid = ((env[8] == 0.) & jnp.all(jnp.isfinite(env)) & jnp.all(env[exponents] > 0.)
             & jnp.all(bounds[::2] >= 0) & jnp.all(bounds[1::2] <= len(basis_key))
             & jnp.all(bounds[::2] < bounds[1::2])
             & jnp.all(window[1::2] - window[::2] <= jnp.asarray(shape)))
    for value in vectors:
        valid &= jnp.all(jnp.isfinite(value))
    if strict:
        invalid = lambda: jnp.full(env.shape if transpose else shape, jnp.nan, dtype=env.dtype)
        return jax.lax.cond(valid, device, invalid)
    return jax.lax.cond(valid, device, host)
