"""CUDA direct J/K values and coordinate products on a shared shell-pair plan."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ...._native import register_integrals
from ....basis.cartesian import cartesian_angular_tuples
from ....basis.representation import _spherical_transform


_PAIR_CACHE_BYTES = 256 << 20


def _grouped_pairs(ao, basis):
    """Give neighboring lanes the same primitive loops and Cartesian powers."""
    signatures = np.column_stack((basis[ao[:, 7], 1:4], ao[:, 4:7]))
    tags = np.unique(signatures, axis=0, return_inverse=True)[1].ravel()
    i, j = np.tril_indices(len(ao))
    swap = tags[i] < tags[j]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    groups = tags[i] * (tags.max() + 1) + tags[j]
    order = np.argsort(groups, kind="stable")
    pairs = np.stack((i[order], j[order]), axis=1).astype(np.int32)
    counts = ao[pairs, 3].astype(np.int64)
    ends = np.cumsum(counts[:, 0] * counts[:, 1])
    return pairs, groups[order].astype(np.uint32), ends


def _cache_size(nproducts, max_l, derivative, second):
    """Number of FP64 words in the per-call CUDA Expansion table."""
    # p, fraction, mu + weight, center[3], separation[3] + coefficients.
    coefficients = 7 if max_l <= 2 else 11
    width = 3 + (1 + second) * (7 + (1 + derivative) * coefficients)
    words = int(nproducts) * width
    return words if words <= _PAIR_CACHE_BYTES // 8 else 0


def _screened_order(groups, bounds):
    """Sort nonnegative Schwarz bounds within classes using one radix key."""
    # Only the ordering key discards low bits. The kernel still compares
    # the original FP64 bounds to the cutoff.
    bits = jax.lax.bitcast_convert_type(bounds, jnp.uint64)
    shift = max(1, int(groups[-1]).bit_length())
    key = (jnp.asarray(groups, jnp.uint64) << (64-shift)) | (~bits >> shift)
    _, order = jax.lax.sort_key_val(key, jnp.arange(len(groups), dtype=jnp.int32))
    return order


def _projection(transform, n):
    """Sparse columns of the same real-spherical map used by the J/K contraction."""
    if transform is None:
        return np.arange(n, dtype=np.int32)[:, None], np.ones((n, 1))
    columns = [np.flatnonzero(col) for col in transform.T]
    indices = np.full((n, max(map(len, columns))), -1, dtype=np.int32)
    coefficients = np.zeros(indices.shape)
    for p, nz in enumerate(columns):
        indices[p, :len(nz)] = nz
        coefficients[p, :len(nz)] = transform[nz, p]
    return indices, coefficients


def _ao_rows(atoms_key, basis, cart):
    """Cartesian primitive addresses and physical AO offsets, also used by RI."""
    rows = []
    offsets = [0]
    for shell, (atom, angular, nprim, nctr, _, exponent, coefficient, _) in enumerate(basis):
        powers = cartesian_angular_tuples(int(angular))
        for col in range(nctr):
            rows.extend((atoms_key[atom][1], exponent, coefficient+col*nprim, nprim, *xyz, shell)
                        for xyz in powers)
        offsets.append(offsets[-1]+nctr*(len(powers) if cart else 2*angular+1))
    ao = np.asarray(rows, dtype=np.int32)
    exponents = np.concatenate([np.arange(start, start+size, dtype=np.int32)
                                for start, size in basis[:, (5, 2)]])
    return ao, np.asarray(offsets, np.int32), exponents


@lru_cache(maxsize=8)
def _schedule(atoms_key, basis_key, cart):
    """Cache static topology only. Geometry, density and masks remain live."""
    basis = np.asarray(basis_key, dtype=np.int32)
    ao, offsets, exponents = _ao_rows(atoms_key, basis, cart)
    transform = None
    if not cart and basis[:, 1].max() > 1:
        transform = _spherical_transform(basis[:, 1], basis[:, 3])
    projection = _projection(transform, offsets[-1])
    return ao, _grouped_pairs(ao, basis), transform, offsets, projection, exponents


def cuda_jk_rule(atoms_key, basis_key, cart, cutoff, with_j, with_k):
    """Apply the primal mask to values, directions and independent adjoints."""
    max_l = max((row[1] for row in basis_key), default=0)
    nops = int(with_j) + int(with_k)
    ncart = sum((l+1)*(l+2)//2 * count for _, l, _, count, *_ in basis_key)

    def lower(transpose, via_host, env, density, *args):
        def host():
            return via_host(env, density, *args)

        # The CUDA pair index is int32. Reject oversize schedules before
        # constructing any quadratic metadata, including the spherical map.
        if max_l > 4 or ncart > 65535 or not density.size:
            return host()
        handle = register_integrals()
        if not hasattr(handle, "GradSCFLibintXJKCUDAV4"):
            if hasattr(handle, "GradSCFLibintXSchwarzCUDA") or hasattr(handle, "GradSCFLibintXJKGeometryCUDA"):
                raise RuntimeError("Rebuild the LibintX CUDA extension for the direct J/K ABI.")
            return host()
        ao, (pairs, groups, ends), transform, offsets, projection, exponents = _schedule(
            atoms_key, basis_key, cart)
        if density.shape[-1] != offsets[-1]:
            raise ValueError("Direct J/K density shape does not match the AO basis.")
        reference = args[0] if args else jnp.empty((0, *density.shape[-2:]), env.dtype)
        vectors = args[1:]
        empty = jnp.empty(0, dtype=env.dtype)
        tangent = vectors[0] if len(vectors) == 2 else empty
        vector = vectors[-1] if vectors else empty

        words = _cache_size(ends[-1], max_l, bool(vector.size), bool(tangent.size))

        def device():
            meta, schedule = jnp.asarray(ao), jnp.asarray(pairs)
            if cutoff:
                shells = len(basis_key)
                screen = jax.ffi.ffi_call("gradscf_libintx_schwarz_cuda_v1",
                    jax.ShapeDtypeStruct((shells, shells, 2), env.dtype), vmap_method="sequential")
                bounds = screen(meta, env, jnp.asarray(offsets), *map(jnp.asarray, projection),
                                reference, max_l=np.int32(max_l))
                # Adjacent pairs with similar Schwarz bounds tend to take
                # the same screening branch. Keep angular classes intact.
                a, b = ao[pairs, 7].T
                schedule = schedule[_screened_order(groups, bounds[a, b, 0])]
            else:
                bounds = jnp.empty((0, 0, 2), dtype=env.dtype)
            # Sorting inside a class preserves primitive counts at each slot.
            starts = np.zeros(len(pairs), dtype=np.int32)
            if words:
                starts[1:] = ends[:-1]
            schedule = jnp.column_stack((schedule, starts))
            # Screen in the physical basis before Cartesian embedding.
            t = None if transform is None else jnp.asarray(transform)
            dm = density if t is None else t @ density @ t.T
            density_pull = density.ndim == 4
            if density_pull:
                shape = dm.shape[1:]
                dm = dm.reshape(-1, *dm.shape[-2:])
                payload = empty
            elif transpose:
                weights = vector if vector.ndim == 5 else vector[None]
                payload = weights if t is None else t @ weights @ t.T
                shape = (weights.shape[0], env.size)
            else:
                payload = vector
                shape = (nops, *dm.shape)
            op = jax.ffi.ffi_call("gradscf_libintx_jk_cuda_v4",
                (jax.ShapeDtypeStruct(shape, env.dtype), jax.ShapeDtypeStruct((words,), env.dtype)),
                vmap_method="sequential")
            output, _ = op(meta, schedule, env, dm, bounds, tangent, payload,
                           with_j=np.int32(with_j), with_k=np.int32(with_k),
                           transpose=np.int32(2 if density_pull else transpose), max_l=np.int32(max_l),
                           cutoff=np.float64(cutoff))
            if transpose:
                return output if vector.ndim == 5 else output[0]
            return output if t is None else t.T @ output @ t

        # PTR_RANGE_OMEGA is dynamic. Preserve native input diagnostics even
        # when zero screening weights would otherwise skip every integral.
        valid = ((env[8] == 0.) & jnp.all(jnp.isfinite(env)) & jnp.all(env[exponents] > 0.)
                 & jnp.all(jnp.isfinite(density)))
        for value in args:
            valid &= jnp.all(jnp.isfinite(value))
        return jax.lax.cond(valid, device, host)

    return lower
