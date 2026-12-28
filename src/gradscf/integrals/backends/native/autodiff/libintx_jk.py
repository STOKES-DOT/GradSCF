"""CUDA direct J/K values and coordinate/basis products on a shared shell-pair plan."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ...._native import register_integrals
from ....basis.cartesian import cartesian_angular_tuples
from ....basis.representation import _spherical_transform


_PAIR_CACHE_BYTES = 256 << 20


def cuda_range_available():
    """Only range-aware builds may consume a positive PTR_RANGE_OMEGA."""
    handle = register_integrals()
    return (hasattr(handle, "GradSCFLibintXJKCUDAV4")
            and hasattr(handle, "GradSCFLibintXSchwarzCUDA")
            and hasattr(handle, "GradSCFLibintXJKRangeCUDA"))


def cuda_basis_available():
    """Pre-basis plugins keep their existing value and geometry contracts."""
    return hasattr(register_integrals(), "GradSCFLibintXJKBasisCUDA")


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


def cuda_jk_workspace_bytes(top, cutoff=0.):
    """Estimate CUDA shell schedules, Cartesian buffers and active pair cache."""
    lengths = top.primitive_counts
    sizes = [(l+1)*(l+2)//2*c for l, c in zip(top.angular_momenta, top.contraction_counts)]
    n = sum(sizes)
    if n > 65535 or max(top.angular_momenta) > 4:
        raise NotImplementedError("Strict CUDA J/K requires s through g and at most 65535 Cartesian AOs")
    # Sum over unique AO pairs of the two contraction lengths' product.
    count = sum(k*s for k, s in zip(lengths, sizes))
    squares = sum(k*k*s for k, s in zip(lengths, sizes))
    products = (count*count + squares)//2
    words = max(_cache_size(products, max(top.angular_momenta), d, h)
                for d, h in ((False, False), (True, False), (True, True)))
    pairs = n*(n+1)//2
    metadata = 32*n + 12*pairs
    if cutoff:
        metadata += 16*len(sizes)**2 + 32*pairs + 12
    return metadata + 8*(words + 3*n*n + (0 if top.cart else n*top.nao))


def _screened_order(groups, bounds, excluded=None):
    """Sort nonnegative Schwarz bounds within classes using one radix key."""
    # Only the ordering key discards low bits. The kernel still compares
    # the original FP64 bounds to the cutoff.
    bits = jax.lax.bitcast_convert_type(bounds, jnp.uint64)
    shift = max(1, int(groups[-1]).bit_length())
    tags = jnp.asarray(groups, jnp.uint64)
    if excluded is not None:
        tags = tags | (excluded.astype(jnp.uint64) << shift)
        shift += 1
    key = (tags << (64-shift)) | (~bits >> shift)
    _, order = jax.lax.sort_key_val(key, jnp.arange(len(groups), dtype=jnp.int32))
    return order


def _screened_schedule(schedule, groups, bounds, cutoff, *, compact):
    """Remove only pairs which fail Schwarz against every possible partner."""
    if not compact:
        return schedule[_screened_order(groups, bounds)]
    # Keep equality, and use the original FP64 bounds for both tests.
    # The kernel still checks every surviving quartet and density bound.
    excluded = bounds * jnp.max(bounds) < cutoff
    order = _screened_order(groups, bounds, excluded)
    count = jnp.sum(~excluded, dtype=jnp.int32)
    trailer = jnp.zeros((1, 3), dtype=jnp.int32).at[0, 0].set(count)
    return jnp.concatenate((schedule[order], trailer))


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


def cuda_jk_rule(atoms_key, basis_key, cart, cutoff, with_j, with_k, *, strict=False,
                 parameter=None):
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
            if strict:
                raise NotImplementedError("GPU direct J/K requires s–g shells, at most 65535 "
                                          "Cartesian AOs and nonempty densities.")
            return host()
        if parameter is not None and not cuda_basis_available():
            return host()
        handle = register_integrals()
        if not hasattr(handle, "GradSCFLibintXJKCUDAV4"):
            if strict or hasattr(handle, "GradSCFLibintXSchwarzCUDA") or hasattr(handle, "GradSCFLibintXJKGeometryCUDA"):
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

        # Independent primitive products must retain each coefficient, even
        # at zero. They cannot consume the contracted value/gradient cache.
        words = (0 if parameter is not None else
                 _cache_size(ends[-1], max_l, bool(vector.size), bool(tangent.size)))

        def device():
            meta = jnp.asarray(ao)
            # Cache offsets must travel with the pairs when compacting across
            # angular classes with different primitive counts.
            starts = np.zeros(len(pairs), dtype=np.int32)
            if words:
                starts[1:] = ends[:-1]
            schedule = jnp.asarray(np.column_stack((pairs, starts)))
            if cutoff:
                shells = len(basis_key)
                screen = jax.ffi.ffi_call("gradscf_libintx_schwarz_cuda_v1",
                    jax.ShapeDtypeStruct((shells, shells, 2), env.dtype), vmap_method="sequential")
                bounds = screen(meta, env, jnp.asarray(offsets), *map(jnp.asarray, projection),
                                reference, max_l=np.int32(max_l))
                # Adjacent pairs with similar Schwarz bounds tend to take
                # the same screening branch. Keep angular classes intact.
                a, b = ao[pairs, 7].T
                schedule = _screened_schedule(
                    schedule, groups, bounds[a, b, 0], cutoff,
                    compact=hasattr(handle, "GradSCFLibintXJKCompactCUDA"))
            else:
                bounds = jnp.empty((0, 0, 2), dtype=env.dtype)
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
            mode = 2 if density_pull else int(transpose)
            target = "gradscf_libintx_jk_cuda_v4"
            if parameter is not None:
                kind, slots = parameter
                mode = (3 if kind == "coefficient" else 5) + int(transpose)
                target = "gradscf_libintx_jk_basis_cuda_v1"
                if not transpose:
                    payload = jnp.zeros_like(env).at[slots].set(vector, unique_indices=True)
            op = jax.ffi.ffi_call(target,
                (jax.ShapeDtypeStruct(shape, env.dtype), jax.ShapeDtypeStruct((words,), env.dtype)),
                vmap_method="sequential")
            output, _ = op(meta, schedule, env, dm, bounds, tangent, payload,
                           with_j=np.int32(with_j), with_k=np.int32(with_k),
                           transpose=np.int32(mode), max_l=np.int32(max_l),
                           cutoff=np.float64(cutoff))
            if transpose:
                if parameter is not None:
                    return output[0, slots]
                return output if vector.ndim == 5 else output[0]
            return output if t is None else t.T @ output @ t

        # PTR_RANGE_OMEGA is dynamic. Preserve native input diagnostics even
        # when zero screening weights would otherwise skip every integral.
        # Old CUDA v4 kernels always compute ordinary Coulomb integrals.
        # Preserve the original host branch for nonzero omega in those builds.
        omega = env[8]
        eligible = ((omega >= 0.) & (omega <= np.sqrt(np.finfo(np.float64).max)/2)
                    if cuda_range_available() else omega == 0.)
        valid = (eligible & jnp.all(jnp.isfinite(env)) & jnp.all(env[exponents] > 0.)
                 & jnp.all(jnp.isfinite(density)))
        for value in args:
            valid &= jnp.all(jnp.isfinite(value))
        if strict:
            # Never lower a host callback. Invalid dynamic inputs must not
            # reach the CUDA kernel, even when all quartets are screened.
            if transpose:
                shape = (parameter[1].shape if parameter is not None
                         else (*vector.shape[:-4], *env.shape))
            else:
                shape = density.shape[1:] if density.ndim == 4 else (nops, *density.shape)
            return jax.lax.cond(valid, device, lambda: jnp.full(shape, jnp.nan, dtype=env.dtype))
        return jax.lax.cond(valid, device, host)

    return lower
