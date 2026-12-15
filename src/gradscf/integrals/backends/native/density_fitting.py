"""Native Coulomb metric and packed three-center integrals."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import ad, batching

from ..._native import register_integrals
from ...basis.representation import _spherical_shell_blocks
from .ffi import evaluate_compact


def cuda_ri_available():
    return hasattr(register_integrals(), "GradSCFLibintXRICUDA")


def cuda_ri_range_available():
    """A range-aware J/K library can still have Coulomb-only RI kernels."""
    return cuda_ri_available() and hasattr(register_integrals(), "GradSCFLibintXRIRangeCUDA")


def require_ri_range(integral_device):
    if integral_device != "gpu" and not hasattr(register_integrals(), "GradSCFRIRange"):
        raise RuntimeError("Rebuild the native CPU extension for RI with positive omega.")
    if integral_device == "gpu" and not cuda_ri_range_available():
        raise NotImplementedError("GPU RI with positive omega requires the range-aware CUDA extension.")


def cuda_projection_available():
    return hasattr(register_integrals(), "GradSCFLibintXRIProjectCUDA")


def supports_cuda_ri(angular, contractions):
    """Check the combined Cartesian table before creating device metadata."""
    return (max(angular) <= 4
            and sum((l+1)*(l+2)//2 * nc for l, nc in zip(angular, contractions)) <= 65535)


def _key(table):
    return tuple(map(tuple, np.asarray(table, dtype=np.int32).tolist()))


@lru_cache(maxsize=16)
def _metadata(atoms, basis, cart, split):
    """Sparse shell maps and a bounded permutation of physical AO pairs."""
    from .autodiff.libintx_jk import _ao_rows, _projection

    rows, offsets, exponents = _ao_rows(atoms, np.asarray(basis, np.int32), cart)
    if cart:
        indices, weights = _projection(None, len(rows))
    else:
        blocks = _spherical_shell_blocks()
        maps = [_projection(t, t.shape[1]) for t in blocks]
        width = max(maps[b[1]][0].shape[1] for b in basis)
        indices = np.full((offsets[-1], width), -1, np.int32)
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
    n = int(offsets[split])
    # Keep similar contraction lengths and angular workloads in the same
    # warp. Only the launch order changes. Storage stays in tril order.
    size = n or len(indices)
    order = np.empty(0, np.int32)
    if 40 <= size <= 2048:
        first = rows[indices[:size, 0]]
        cost = first[:, 3] * np.count_nonzero(weights[:size], axis=1)
        degree = first[:, 4:7].sum(axis=1)
        i, j = np.tril_indices(size)
        order = np.lexsort((degree[i], degree[j], cost[i]*cost[j])).astype(np.int32)
    return rows, indices, order, weights, exponents, n


def register_ri_product(primitive, host, output_shape, atm, bas, cart, split, layout, shape, *,
                        integral_device, **options):
    """Use the same device policy and output signature for every RI primitive."""
    from .autodiff.common import register_cpu_product

    rule = None
    if integral_device != "cpu":
        rule = cuda_ri_rule(atm, bas, cart, split, layout, shape, **options,
                            strict_shape=output_shape if integral_device == "gpu" else None)
    register_cpu_product(primitive, host, output_shape, cuda_rule=rule, integral_device=integral_device)


def cuda_ri_rule(atm, bas, cart, split, layout, shape, *, derivative=0, suffix="",
                 projection_mode=None, strict_shape=None):
    """Lower RI values, basis products, geometry products or a linear MO map."""
    geometry = suffix.startswith("geometry")
    project = suffix.startswith("project")
    pull = suffix.endswith("vjp")
    atoms, basis = _key(atm), _key(bas)
    if not 0 < split < len(basis):
        raise ValueError("Invalid orbital/auxiliary shell split")
    lift = False
    if layout == 2:
        # Only lift a small spherical metric if its Cartesian matrix, transform,
        # intermediate and result fit the ordinary SCF factor workspace.
        orbital, basis = basis[:split], basis[split:]
        split = 0
        n = sum((2*b[1]+1)*b[3] for b in orbital)
        m = shape[0]
        mc = sum((b[1]+1)*(b[1]+2)//2*b[3] for b in basis)
        lift = (not geometry and not cart and mc > m and m <= 256
                and (mc+m)**2 <= 2*m*m + m*n*(2*n+1))
    angular = tuple(b[1] for b in basis)
    contractions = tuple(b[3] for b in basis)
    max_l = max(angular)
    if projection_mode is not None:
        target = "gradscf_libintx_ri_project_geometry_cuda_v1"
    elif geometry:
        target = "gradscf_libintx_ri_geometry_cuda_v1"
    elif project:
        target = "gradscf_libintx_ri_project_cuda_v1"
    else:
        target = "gradscf_libintx_ri_cuda_v1"

    def lower(via_host, env, *args):
        def host():
            return via_host(env, *args)

        available = (hasattr(register_integrals(), "GradSCFLibintXRIProjectGeometryCUDA")
                     if projection_mode is not None else
                     hasattr(register_integrals(), "GradSCFLibintXRIGeometryCUDA") if geometry else
                     cuda_projection_available() if project else cuda_ri_available())
        if not available or not supports_cuda_ri(angular, contractions):
            if strict_shape is not None:
                if not available:
                    raise RuntimeError(f"Rebuild the CUDA integral extension for {target}.")
                raise NotImplementedError("GPU RI requires s–g shells and at most 65535 Cartesian AOs.")
            return host()
        rows, indices, order, weights, exponents, n = _metadata(atoms, basis, cart or lift, split)
        # Do not send a positive range to an older kernel that ignores it.
        max_omega = np.sqrt(np.finfo(np.float64).max)/2 if cuda_ri_range_available() else 0.
        valid = ((env[8] >= 0.) & (env[8] <= max_omega)
                 & jnp.all(jnp.isfinite(env)) & jnp.all(env[exponents] > 0.))
        for arg in args:
            valid &= jnp.all(jnp.isfinite(arg))

        def device():
            packed = env
            vector = args[-1] if project or geometry else jnp.empty(0, env.dtype)
            if derivative:
                offsets = np.concatenate([
                    np.arange(b[6], b[6]+b[2]*b[3]) if derivative == 1 else np.arange(b[5], b[5]+b[2])
                    for b in basis[:split]])
                if derivative == 1:
                    # The coefficient Hessian action equals the first product
                    # evaluated at its first direction (quadratic in c).
                    packed = env.at[offsets].set(args[-2], unique_indices=True)
                vector = args[-1] if pull else jnp.zeros_like(env).at[offsets].set(
                    args[-1], unique_indices=True)
            result_shape = (len(rows), len(rows)) if lift else shape
            if pull and (derivative or geometry):
                result_shape = env.shape
            # Geometry Hessian products carry a second, fixed ENV direction.
            extra = args[:-1] if geometry else ()
            mode = 3 + len(extra) if geometry else derivative
            transpose = int(pull)
            if projection_mode is not None:
                # The second geometry direction is absent on first derivatives.
                operand, vector, *directions = args
                extra = (directions[0] if directions else jnp.empty(0, env.dtype), operand)
                joint = projection_mode >= 3
                mode = (5 if joint else 3) + len(directions)
                transpose = (0 if projection_mode == 3 else 2) if joint else projection_mode
                if transpose == 2:
                    result_shape = (env.size + operand.size,) if joint else env.shape
            op = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(result_shape, env.dtype),
                                  vmap_method="sequential")
            result = op(jnp.asarray(rows), jnp.asarray(indices), jnp.asarray(order),
                        jnp.asarray(weights), packed, vector, *extra,
                        n=np.int32(n), max_l=np.int32(max_l), derivative=np.int32(mode),
                        transpose=np.int32(transpose))
            if lift:
                from ...basis.representation import _spherical_transform
                transform = jnp.asarray(_spherical_transform(angular, contractions))
                result = transform.T @ result @ transform
                result = .5 * (result + result.T)
            return result[offsets] if pull and derivative else result

        if strict_shape is not None:
            # Invalid dynamic parameters cannot enter CUDA or dispatch to CPU.
            invalid = lambda: jnp.full(strict_shape(env, *args), jnp.nan, dtype=env.dtype)
            return jax.lax.cond(valid, device, invalid)
        return jax.lax.cond(valid, device, host)

    return lower


def _apply_packed(packed, left):
    """Rematerialize only a symmetric gather during the coefficient pullback."""
    from ...molecular.density_fitting import unpack_factors

    m, (n, width) = len(packed), left.shape
    rows = min(m, max(1, (4 << 20)//(n*n*packed.dtype.itemsize)))

    def contract(data):
        return jnp.einsum("Pij,ia->Paj", unpack_factors(data, n), left, precision="highest")

    if rows == m:
        return jax.checkpoint(contract)(packed)

    @jax.checkpoint
    def step(i, out):
        start = i*rows
        tile = jax.lax.dynamic_slice_in_dim(packed, start, rows, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(out, contract(tile), start, axis=0)

    full, tail = divmod(m, rows)
    initial = jnp.zeros((m, width, n), dtype=left.dtype)
    result = jax.lax.fori_loop(0, full, step, initial)
    if tail:
        result = result.at[full*rows:].set(jax.checkpoint(contract)(packed[full*rows:]))
    return result


@lru_cache(maxsize=32)
def _project(atoms, basis, cart, split, m, n, width, retain, *, moving=False, integral_device="auto"):
    """Linear MO projection, its transpose, and contracted coordinate products.

    At geometry order d, the forward map consumes C and d directions.
    Its MO transpose replaces C with a panel cotangent. Its coordinate
    transpose takes C, the panel cotangent and d-1 remaining directions.
    """
    from .autodiff.common import batch_product
    from ...molecular.density_fitting import unpack_factors

    atm, bas = np.asarray(atoms, np.int32), np.asarray(basis, np.int32)
    ops = {}

    def join(coords, coeff):
        return jnp.concatenate((coords, coeff.ravel()))

    def combined(env, coeff, vector, direction, pull):
        """CPU expansion of the joint derivative into shell-wise products."""
        def apply(order, mode, *args):
            return ops[order, mode].bind(env, *args)

        def split_direction(u):
            return u[:env.size], u[env.size:].reshape(n, width)

        second = bool(direction)
        if second:
            du, cu = split_direction(direction[0])
        if pull:
            if not second:
                return join(apply(1, 2, coeff, vector), apply(0, 1, vector))
            return join(apply(2, 2, coeff, vector, du) + apply(1, 2, cu, vector),
                        apply(1, 1, vector, du))
        dv, cv = split_direction(vector)
        if not second:
            return apply(1, 0, coeff, dv) + apply(0, 0, cv)
        return (apply(2, 0, coeff, dv, du) + apply(1, 0, cu, dv) + apply(1, 0, cv, du))

    def install(order, mode):
        name = ("project", "project_transpose", "project_center_pull",
                "project_joint", "project_joint_pull")[mode]
        op = ops[order, mode] = core.Primitive(f"gradscf_ri_{name}_{order}")
        shape = ((m, width, n), (n, width), None, (m, width, n), None)[mode]

        def output_shape(env, *args):
            if mode == 4:
                return (env.size + n*width,)
            return shape or env.shape

        def host(env, operand, *args):
            if not order:
                packed = evaluate_compact(atm, bas, env, (m, n*(n+1)//2), layout=3,
                                          cart=cart, split=split)
                contraction = "Pij,Paj->ia" if mode else "Pij,ia->Paj"
                return jnp.einsum(contraction, unpack_factors(packed, n), operand, precision="highest")
            if mode >= 3:
                return combined(env, operand, args[0], args[1:], mode == 4)
            if not hasattr(register_integrals(), "GradSCFRIProjectGeometry"):
                raise RuntimeError("Rebuild the native library for projected RI geometry products.")
            call = jax.ffi.ffi_call("gradscf_ri_project_geometry_cpu_v1",
                jax.ShapeDtypeStruct(shape or env.shape, env.dtype), vmap_method="sequential")
            direction = args[1] if order == 2 else jnp.empty(0, env.dtype)
            return call(jnp.asarray(atm), jnp.asarray(bas), env, operand, args[0], direction,
                        cart=np.int32(cart), split=np.int32(split), mode=np.int32(mode))

        def jvp(primals, tangents):
            env, *args = primals
            denv, *vectors = tangents
            if not isinstance(denv, ad.Zero):
                if not moving:
                    raise NotImplementedError("Three-center MO projection requires fixed basis and geometry")
                if order == 2:
                    raise NotImplementedError("Third RI geometry derivatives are not supported")
            if retain and not order and not mode and not isinstance(vectors[0], ad.Zero):
                packed = evaluate(atm, bas, env, (m, n*(n+1)//2), layout=3, cart=cart, split=split,
                                  integral_device=integral_device)
                return jax.jvp(partial(_apply_packed, packed), primals[1:], tangents[1:])
            value = op.bind(*primals)
            terms = []
            # A joint direction lets CUDA reuse the same Hermite recurrence
            # for the integral, the gradient and the mixed coefficient terms.
            if not order and not mode and not isinstance(denv, ad.Zero) and not isinstance(vectors[0], ad.Zero):
                return value, ops[1, 3].bind(*primals, join(denv, vectors[0]))
            if mode >= 3:
                if not all(isinstance(t, ad.Zero) for t in (denv, vectors[0])):
                    if order == 2:
                        raise NotImplementedError("Third RI geometry derivatives are not supported")
                    u = join(ad.instantiate_zeros(denv), ad.instantiate_zeros(vectors[0]))
                    terms.append(ops[2, mode].bind(*primals, u))
            elif not isinstance(denv, ad.Zero):
                terms.append(ops[order+1, mode].bind(*primals, denv))
            start = 1 if mode >= 3 else 0
            for i, v in enumerate(vectors[start:], start):
                if not isinstance(v, ad.Zero):
                    terms.append(op.bind(env, *args[:i], v, *args[i+1:]))
            return value, sum(terms) if terms else ad.Zero(jax.typeof(value).to_tangent_aval())

        def transpose(cotangent, env, *args):
            if ad.is_undefined_primal(env):
                raise NotImplementedError("RI projection transpose requires a known geometry")
            result = [None] * (1+len(args))
            unknown = [i for i, arg in enumerate(args) if ad.is_undefined_primal(arg)]
            if not unknown:
                return tuple(result)
            i, = unknown
            if isinstance(cotangent, ad.Zero):
                result[i+1] = ad.Zero(args[i].aval)
                return tuple(result)
            # Transpose the one live slot of a multilinear contraction.
            if mode >= 3:
                if i == 0:
                    raise NotImplementedError("Joint RI transpose requires known MO coefficients")
                target = 3 if mode == 4 and i == 1 else 4
                inputs = ((args[0], args[1], cotangent) if mode == 4 and i == 2 else
                          (args[0], cotangent, *args[1:i], *args[i+1:]))
            elif mode != 2 and i == 0:
                target, inputs = 1-mode, (cotangent, *args[1:])
            elif mode == 2 and i < 2:
                target, inputs = 1-i, (args[1-i], cotangent, *args[2:])
            elif mode == 2:
                target, inputs = 2, (*args[:2], cotangent)
            else:
                pair = (cotangent, args[0]) if mode else (args[0], cotangent)
                target, inputs = 2, (*pair, *args[1:i], *args[i+1:])
            result[i+1] = ops[order, target].bind(env, *inputs)
            return tuple(result)

        suffix = "project_vjp" if mode else "project"
        register_ri_product(op, host, output_shape, atm, bas, cart, split, 3, shape,
                            integral_device=integral_device, suffix=suffix,
                            projection_mode=mode if order else None)
        ad.primitive_jvps[op] = jvp
        ad.primitive_transposes[op] = transpose
        batching.primitive_batchers[op] = partial(batch_product, op)

    for order in range(3 if moving else 1):
        for mode in range(5 if order else 2):
            install(order, mode)
    return ops[0, 0].bind


def project(atm, bas, env, left, *, naux, cart, split, ad_cache_bytes=64 << 20,
            integral_device="auto"):
    from gradscf._memory import validate_reserved_bytes

    n = left.shape[0]
    limit = validate_reserved_bytes(ad_cache_bytes, name="ad_cache_bytes")
    retain = naux * (n*(n+1)//2) * env.dtype.itemsize <= limit
    return _project(_key(atm), _key(bas), cart, split, naux, *left.shape, retain,
                    integral_device=integral_device)(env, left)


@lru_cache(maxsize=32)
def _value(atoms, basis, shape, layout, cart, split, integral_device):
    from .autodiff.common import batch_product

    atm, bas = np.asarray(atoms, np.int32), np.asarray(basis, np.int32)
    primitive = core.Primitive(f"gradscf_ri_{layout}c")

    def host(env):
        return evaluate_compact(atm, bas, env, shape, layout=layout, cart=cart, split=split)

    register_ri_product(primitive, host, lambda env: shape, atm, bas, cart, split, layout, shape,
                        integral_device=integral_device)
    batching.primitive_batchers[primitive] = partial(batch_product, primitive)
    return primitive.bind


def evaluate(atm, bas, env, shape, *, layout, cart, split=0, integral_device="auto"):
    if layout not in (2, 3) or jnp.asarray(env).dtype != jnp.float64:
        raise ValueError("Native RI requires layout 2 or 3 and float64 ENV.")
    return _value(_key(atm), _key(bas), tuple(shape), layout, cart, split, integral_device)(env)
