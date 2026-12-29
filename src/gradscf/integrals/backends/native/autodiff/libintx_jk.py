"""CUDA direct J/K values and coordinate/basis products on a shared shell-pair plan."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ...._native import register_integrals
from ....._memory import is_large_ao
from ....basis.cartesian import cartesian_angular_tuples
from ....basis.representation import _spherical_shell_blocks, _spherical_transform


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


def _ao_tags(ao, basis):
    signatures = np.column_stack((basis[ao[:, 7], 1:4], ao[:, 4:7]))
    return np.unique(signatures, axis=0, return_inverse=True)[1].ravel().astype(np.int32)


def _grouped_pairs(ao, basis):
    """Give neighboring lanes the same primitive loops and Cartesian powers."""
    tags = _ao_tags(ao, basis).astype(np.int64)
    i, j = np.tril_indices(len(ao))
    swap = tags[i] < tags[j]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    groups = tags[i] * (tags.max() + 1) + tags[j]
    order = np.argsort(groups, kind="stable")
    pairs = np.stack((i[order], j[order]), axis=1).astype(np.int32)
    counts = ao[pairs, 3].astype(np.int64)
    ends = np.cumsum(counts[:, 0] * counts[:, 1])
    return pairs, groups[order].astype(np.uint32), ends


def _cache_width(max_l, derivative, second):
    """FP64 words per CUDA Expansion record."""
    # p, fraction, mu + weight, center[3], separation[3] + coefficients.
    coefficients = 7 if max_l <= 2 else 11
    return 3 + (1 + second) * (7 + (1 + derivative) * coefficients)


def _cache_size(nproducts, max_l, derivative, second, *, partial=False):
    """Legacy kernels require room for every primitive pair."""
    width = _cache_width(max_l, derivative, second)
    capacity = _PAIR_CACHE_BYTES // (8 * width)
    if nproducts > capacity and not partial:
        return 0
    return min(int(nproducts), capacity) * width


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
    words = max(_cache_size(products, max(top.angular_momenta), d, h, partial=bool(cutoff))
                for d, h in ((False, False), (True, False), (True, True)))
    pairs = n*(n+1)//2
    metadata = 32*n + 12*pairs
    if cutoff:
        # Full/LR Schwarz and density tables, sort work, FP64 suffix search,
        # int64 cache scan and padded limits.
        shell_bytes = 56 if is_large_ao(top.nao) else 32
        metadata += shell_bytes*len(sizes)**2 + 64*pairs + 12*(1 + (pairs+2)//3)
    elif is_large_ao(top.nao):
        # Direct even at zero cutoff, including device-generated pair sorting.
        metadata += 32*pairs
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


def _ket_limits(b, cutoff):
    """Exclusive last possible ket for each bra in the lower triangle."""
    # Bounds within a bucket follow angular classes, not numerical order.
    # A suffix maximum keeps every possible survivor. Compare products as
    # in the CUDA mask, avoiding rounding at cutoff / b and division by zero.
    suffix = jax.lax.cummax(b, axis=0, reverse=True)
    n = len(b)
    bits = n.bit_length()

    def step(i, limit):
        # Binary lifting avoids overflow of (lo + hi) near the AO index cap.
        # trial <= 2**bits - 1 <= INT32_MAX for at most 65535 Cartesian AOs.
        trial = limit + (jnp.int32(1) << jnp.int32(bits - 1 - i))
        possible = b * suffix[jnp.minimum(trial, n) - 1] >= cutoff
        return jnp.where((trial <= n) & possible, trial, limit)

    limit = jax.lax.fori_loop(0, bits, step, jnp.zeros(n, jnp.int32))
    return jnp.minimum(limit, jnp.arange(n, dtype=jnp.int32) + 1)


def _active_pairs(table, bounds, cutoff, lengths, capacity, groups=None, group_span=0):
    """Compact the exact Schwarz union. Keep angular order within each bin."""
    finite = jnp.all(jnp.isfinite(bounds))
    excluded = finite & (bounds * jnp.max(bounds) < cutoff)
    exponent = (jax.lax.bitcast_convert_type(bounds, jnp.uint64) >> 52).astype(jnp.int32)
    keys = jnp.where(excluded, 1, -exponent)
    if groups is not None:
        # Device-generated pairs have not yet been ordered by angular class.
        # Keep the common case in one 32-bit radix key, including exclusion.
        if group_span <= 1 << 20:
            keys = keys*group_span + groups
        else:
            keys = (keys.astype(jnp.int64) << 32) + groups.astype(jnp.uint32)
    ids = jnp.arange(len(table), dtype=jnp.int32)
    _, order = jax.lax.sort_key_val(keys, ids, is_stable=True)
    count = jnp.sum(~excluded, dtype=jnp.int32)
    limits = jnp.where(finite, _ket_limits(bounds[order], cutoff), ids + 1)
    table = table[order]
    if capacity:
        # The total can exceed int32. Only complete, resident pairs receive
        # an address. Later bras can still use earlier cached kets.
        steps = lengths[order]
        stop = jnp.cumsum(steps, dtype=jnp.int64)
        starts = jnp.where((ids < count) & (stop <= capacity), stop - steps, -1)
        table = table.at[:, 2].set(starts.astype(jnp.int32))
    trailer = jnp.zeros((1, 3), dtype=jnp.int32).at[0, 0].set(count)
    return jnp.concatenate((table, trailer)), limits


def _optimized_schedule(schedule, groups, bounds, cutoff, ends, max_l, derivative,
                        second, *, cache=True):
    """Retain the padded limits ABI on smaller systems and older builds."""
    words = _cache_size(ends[-1], max_l, derivative, second, partial=True) if cache else 0
    table, limits = _active_pairs(
        schedule, bounds, cutoff, jnp.asarray(np.diff(ends, prepend=0), jnp.int64),
        words // _cache_width(max_l, derivative, second))
    tail = jnp.pad(limits, (0, -len(groups) % 3)).reshape(-1, 3)
    return jnp.concatenate((table, tail)), words


def _device_pairs(meta, tags, pair_bound, cutoff, capacity):
    """Construct the Cartesian triangle from O(n) metadata on the device."""
    n = len(meta)
    index = jax.lax.optimization_barrier(jnp.arange(n*(n+1)//2, dtype=jnp.int32))
    i = ((jnp.sqrt(8.*index.astype(jnp.float64)+1.) - 1.)*.5).astype(jnp.int32)
    j = index - (i.astype(jnp.int64)*(i+1)//2).astype(jnp.int32)
    labels = jnp.asarray(tags)
    swap = labels[i] < labels[j]
    hi, lo = jnp.where(swap, j, i), jnp.where(swap, i, j)
    table = jnp.stack((hi, lo, jnp.zeros_like(hi)), axis=1)
    classes = int(tags.max())+1
    groups = labels[hi] * classes + labels[lo]
    if not cutoff:
        # No quartet can be dropped. Group by angular class without a
        # large host constant or a fictitious screening threshold.
        order = jnp.argsort(groups, stable=True)
        return table[order], jnp.empty(0, jnp.int32)
    bounds = pair_bound[meta[i, 7], meta[j, 7]]
    lengths = meta[i, 3].astype(jnp.int64)*meta[j, 3]
    active, limits = _active_pairs(table, bounds, cutoff, lengths, capacity, groups, classes**2)
    # The CUDA consumer flags a negative count as invalid even when a
    # density screen could otherwise hide the non-finite values.
    count = jnp.where(jnp.all(jnp.isfinite(bounds)), active[-1, 0], -1)
    return active.at[-1, 0].set(count), limits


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


def _shell_projection(basis, *, transpose=False):
    """Sparse columns of the physical-shell transform or its transpose."""
    blocks = _spherical_shell_blocks()
    if transpose:
        blocks = [b.T for b in blocks]
    maps = [_projection(t, t.shape[1]) for t in blocks]
    width = max(maps[b[1]][0].shape[1] for b in basis)
    n = sum(blocks[b[1]].shape[1]*b[3] for b in basis)
    indices = np.full((n, width), -1, np.int32)
    weights = np.zeros(indices.shape)
    start = col = 0
    for _, l, _, nc, *_ in basis:
        idx, coeff = maps[l]
        for _ in range(nc):
            end = col + len(idx)
            indices[col:end, :idx.shape[1]] = np.where(idx < 0, -1, idx + start)
            weights[col:end, :idx.shape[1]] = coeff
            start += blocks[l].shape[0]
            col = end
    return indices, weights


def _project_matrix(matrix, mapping):
    """Apply Tᵀ A T with bounded shell width, including batch axes."""
    idx, weight = map(jnp.asarray, mapping)
    idx = jnp.maximum(idx, 0)

    def columns(x):
        return sum(x[..., idx[:, i]] * weight[:, i] for i in range(idx.shape[1]))

    return columns(columns(matrix).swapaxes(-2, -1)).swapaxes(-2, -1)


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
def _schedule(atoms_key, basis_key, cart, *, large=False):
    """Cache static topology only. Geometry, density and masks remain live."""
    basis = np.asarray(basis_key, dtype=np.int32)
    ao, offsets, exponents = _ao_rows(atoms_key, basis, cart)
    if large:
        spherical = not cart and basis[:, 1].max() > 1
        embed = _shell_projection(basis, transpose=True) if spherical else None
        project = _shell_projection(basis) if spherical else _projection(None, len(ao))
        return ao, _ao_tags(ao, basis), embed, offsets, project, exponents
    transform = None
    if not cart and basis[:, 1].max() > 1:
        transform = _spherical_transform(basis[:, 1], basis[:, 3])
    projection = _projection(transform, offsets[-1])
    return ao, _grouped_pairs(ao, basis), transform, offsets, projection, exponents


def cuda_jk_rule(atoms_key, basis_key, cart, cutoff, with_j, with_k, *, strict=False,
                 parameter=None, rsh_mix=None):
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
        large = is_large_ao(density.shape[-1]) and hasattr(handle, "GradSCFLibintXJKLargeCUDA")
        ao, layout, transform, offsets, projection, exponents = _schedule(
            atoms_key, basis_key, cart, large=large)
        if density.shape[-1] != offsets[-1]:
            raise ValueError("Direct J/K density shape does not match the AO basis.")
        reference = args[0] if args else jnp.empty((0, *density.shape[-2:]), env.dtype)
        vectors = args[1:]
        empty = jnp.empty(0, dtype=env.dtype)
        tangent = vectors[0] if len(vectors) == 2 else empty
        vector = vectors[-1] if vectors else empty

        # Independent primitive products must retain each coefficient, even
        # at zero. They cannot consume the contracted value/gradient cache.
        def device():
            meta = jnp.asarray(ao)
            cache = parameter is None
            deriv, second = bool(vector.size), bool(tangent.size)
            extra = ()
            pair_bound = None
            if cutoff:
                shells = len(basis_key)
                paired = large and rsh_mix is not None and handle.GradSCFLibintXJKLargeCUDA() >= 2
                screen = jax.ffi.ffi_call("gradscf_libintx_schwarz_cuda_v1",
                    jax.ShapeDtypeStruct((shells, shells, 3 if paired else 2), env.dtype),
                    vmap_method="sequential")

                def schwarz(e):
                    return screen(meta, e, jnp.asarray(offsets), *map(jnp.asarray, projection),
                                  reference, max_l=np.int32(max_l))

                if paired:
                    # Both operators use the same physical density norm.
                    joint = schwarz(env)
                    bounds = joint[..., :2]
                    lr_bounds = joint[..., 2:0:-1]
                else:
                    bounds = schwarz(env if rsh_mix is None else env.at[8].set(0.))
                    if rsh_mix is not None:
                        lr_bounds = schwarz(env)
                pair_bound = bounds[..., 0]
                if rsh_mix is not None:
                    # Conservative union. Both physical masks remain independent.
                    pair_bound = jnp.maximum(pair_bound, lr_bounds[..., 0])
            else:
                bounds = lr_bounds = jnp.empty((0, 0, 2), dtype=env.dtype)

            if large:
                width = _cache_width(max_l, deriv, second)
                capacity = _PAIR_CACHE_BYTES // (8*width) if cutoff and cache else 0
                schedule, limits = _device_pairs(meta, layout, pair_bound, cutoff, capacity)
                words = capacity * width
                extra = (limits,)
            else:
                pairs, groups, ends = layout
                words = _cache_size(ends[-1], max_l, deriv, second) if cache else 0
                starts = np.zeros(len(pairs), dtype=np.int32)
                if words:
                    starts[1:] = ends[:-1]
                schedule = jnp.asarray(np.column_stack((pairs, starts)))
                if cutoff:
                    a, b = ao[pairs, 7].T
                    if hasattr(handle, "GradSCFLibintXJKRSHCUDA"):
                        schedule, words = _optimized_schedule(
                            schedule, groups, pair_bound[a, b], cutoff, ends, max_l,
                            deriv, second, cache=cache)
                    else:
                        schedule = _screened_schedule(
                            schedule, groups, pair_bound[a, b], cutoff,
                            compact=hasattr(handle, "GradSCFLibintXJKCompactCUDA"))

            def convert(matrix, *, to_cart):
                if transform is None:
                    return matrix
                if large:
                    return _project_matrix(matrix, transform if to_cart else projection)
                t = jnp.asarray(transform)
                return t @ matrix @ t.T if to_cart else t.T @ matrix @ t

            dm = convert(density, to_cart=True)
            density_pull = density.ndim == 4
            if density_pull:
                shape = dm.shape[1:]
                dm = dm.reshape(-1, *dm.shape[-2:])
                payload = empty
            elif transpose:
                weights = vector if vector.ndim == 5 else vector[None]
                payload = convert(weights, to_cart=True)
                shape = (weights.shape[0], env.size)
            else:
                payload = vector
                shape = (nops, *dm.shape)
            mode = 2 if density_pull else int(transpose)
            target = "gradscf_libintx_jk_cuda_v4"
            direction = tangent
            if rsh_mix is not None:
                target = "gradscf_libintx_jk_rsh_cuda_v1"
                direction, payload = jnp.asarray(rsh_mix, env.dtype), lr_bounds
            if parameter is not None:
                kind, slots = parameter
                mode = (3 if kind == "coefficient" else 5) + int(transpose)
                target = "gradscf_libintx_jk_basis_cuda_v1"
                if not transpose:
                    payload = jnp.zeros_like(env).at[slots].set(vector, unique_indices=True)
            op = jax.ffi.ffi_call(target,
                (jax.ShapeDtypeStruct(shape, env.dtype), jax.ShapeDtypeStruct((words,), env.dtype)),
                vmap_method="sequential")
            output, _ = op(meta, schedule, env, dm, bounds, direction, payload, *extra,
                           with_j=np.int32(with_j), with_k=np.int32(with_k),
                           transpose=np.int32(mode), max_l=np.int32(max_l),
                           cutoff=np.float64(cutoff))
            if transpose:
                if parameter is not None:
                    return output[0, slots]
                return output if vector.ndim == 5 else output[0]
            return convert(output, to_cart=False)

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
