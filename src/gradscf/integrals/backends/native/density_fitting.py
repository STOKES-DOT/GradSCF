"""Native Coulomb metric and packed three-center integrals."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import batching

from ..._native import register_integrals
from ...basis.representation import _spherical_shell_blocks
from .ffi import evaluate_compact


def cuda_ri_available():
    return hasattr(register_integrals(), "GradSCFLibintXRICUDA")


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


def cuda_ri_rule(atm, bas, cart, split, layout, shape, *, derivative=0, suffix=""):
    """Lower values or an existing fixed-metric basis product on CUDA."""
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
        lift = (not cart and mc > m and m <= 256
                and (mc+m)**2 <= 2*m*m + m*n*(2*n+1))
    angular = tuple(b[1] for b in basis)
    contractions = tuple(b[3] for b in basis)
    max_l = max(angular)
    pull = suffix.endswith("vjp")

    def lower(via_host, env, *args):
        def host():
            return via_host(env, *args)

        if not supports_cuda_ri(angular, contractions) or not cuda_ri_available():
            return host()
        rows, indices, order, weights, exponents, n = _metadata(atoms, basis, cart or lift, split)
        valid = (env[8] == 0.) & jnp.all(jnp.isfinite(env)) & jnp.all(env[exponents] > 0.)
        for arg in args:
            valid &= jnp.all(jnp.isfinite(arg))

        def device():
            packed = env
            vector = jnp.empty(0, env.dtype)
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
            op = jax.ffi.ffi_call("gradscf_libintx_ri_cuda_v1",
                jax.ShapeDtypeStruct(env.shape if pull else result_shape, env.dtype), vmap_method="sequential")
            result = op(jnp.asarray(rows), jnp.asarray(indices), jnp.asarray(order),
                        jnp.asarray(weights), packed, vector,
                        n=np.int32(n), max_l=np.int32(max_l), derivative=np.int32(derivative),
                        transpose=np.int32(pull))
            if lift:
                from ...basis.representation import _spherical_transform
                transform = jnp.asarray(_spherical_transform(angular, contractions))
                result = transform.T @ result @ transform
                result = .5 * (result + result.T)
            return result[offsets] if pull else result

        return jax.lax.cond(valid, device, host)

    return lower


@lru_cache(maxsize=32)
def _value(atoms, basis, shape, layout, cart, split):
    from .autodiff.common import batch_product, register_cpu_product

    atm, bas = np.asarray(atoms, np.int32), np.asarray(basis, np.int32)
    primitive = core.Primitive(f"gradscf_ri_{layout}c")

    def host(env):
        return evaluate_compact(atm, bas, env, shape, layout=layout, cart=cart, split=split)

    register_cpu_product(primitive, host, lambda env: shape,
                         cuda_rule=cuda_ri_rule(atm, bas, cart, split, layout, shape))
    batching.primitive_batchers[primitive] = partial(batch_product, primitive)
    return primitive.bind


def evaluate(atm, bas, env, shape, *, layout, cart, split=0):
    if layout not in (2, 3) or jnp.asarray(env).dtype != jnp.float64:
        raise ValueError("Native RI requires layout 2 or 3 and float64 ENV.")
    return _value(_key(atm), _key(bas), tuple(shape), layout, cart, split)(env)
