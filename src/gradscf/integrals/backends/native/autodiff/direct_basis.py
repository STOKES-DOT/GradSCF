"""Streamed direct J/K basis and mixed geometry products with explicit operands.

JAX owns raw-coefficient and primitive normalization. Native products contract
one shell at a time. Pure/cross basis Hessians and third derivatives fail
explicitly; first/second geometry products retain the shared screened kernels.
"""
from functools import lru_cache, partial

import jax
from jax.custom_derivatives import SymbolicZero
from jax.extend import core
from jax.interpreters import ad, batching, mlir
import jax.numpy as jnp
import numpy as np

from ...._native import register_integrals
from .common import batch_product, register_cpu_product, register_eager_dispatch, register_target_batch
from .direct_jk import geometry_products
from .libintx_jk import cuda_basis_available, cuda_jk_rule


@lru_cache(maxsize=32)
def basis_value(atoms_key, basis_key, cart, cutoff, workers, with_j, with_k,
                private_output_bytes, screened, integral_device="auto", rsh_mix=None):
    from ..jk import (_density_transpose, _direct_operator, _jk_shape, _register_density_rules,
                      _zero_basis_tangent)

    atoms, basis = np.asarray(atoms_key, np.int32), np.asarray(basis_key, np.int32)
    coordinates = atoms[:, 1, None]+np.arange(3)[None, :]
    coefficients = np.concatenate([np.arange(int(b[6]), int(b[6])+int(b[2])*int(b[3])) for b in basis])
    exponents = np.concatenate([np.arange(int(b[5]), int(b[5])+int(b[2])) for b in basis])
    groups = (coordinates.ravel(), coefficients, exponents, np.arange(20))
    if any(np.unique(group).size != group.size for group in groups) or any(
            np.intersect1d(left, right).size for i, left in enumerate(groups) for right in groups[i+1:]):
        raise ValueError("Direct coordinate, coefficient, exponent and control storage must be independent")
    nops = int(with_j)+int(with_k)
    operator = _direct_operator(atoms_key, basis_key, cart, cutoff, workers,
                                with_j, with_k, private_output_bytes, screened, integral_device, rsh_mix)
    push_env, pull_env = geometry_products(atoms_key, basis_key, cart, with_j, with_k,
                                          workers=workers, cutoff=cutoff, private_output_bytes=private_output_bytes,
                                          integral_device=integral_device)

    def pack(env, c, a, r):
        return (env.at[coefficients].set(c, unique_indices=True)
                .at[exponents].set(a, unique_indices=True)
                .at[coordinates].set(r, unique_indices=True))

    def geometry_direction(env, vector):
        return jnp.zeros_like(env).at[coordinates].set(vector, unique_indices=True)

    def guard(tangents, message):
        result = 0.
        for tangent in tangents:
            if not isinstance(tangent, (ad.Zero, SymbolicZero)):
                result = result + _zero_basis_tangent(message, strict=integral_device == "gpu").bind(tangent)
        return result

    mixed = {}
    for kind, size in (("coefficient", len(coefficients)), ("exponent", len(exponents))):
        products = tuple(core.Primitive(f"gradscf_direct_jk_{kind}_geometry_{mode}")
                         for mode in ("jvp", "parameter_vjp", "coordinate_vjp"))
        mixed[kind] = products

        def mixed_call(kind, size, mode, env, c, a, r, density, reference, left, right):
            angular = basis[:, 1].astype(np.int64)
            ordinary = int(np.max(basis[:, 3]*((angular+1)*(angular+2)//2)))
            if kind == "exponent":
                if np.any(angular > 10):
                    raise NotImplementedError("Direct exponent angular raising requires l <= 10")
                largest = int(np.max(basis[:, 3]*((angular+3)*(angular+4)//2)))
            else:
                largest = int(np.max(np.maximum(basis[:, 2], basis[:, 3])
                                     *((angular+1)*(angular+2)//2)))
            if 9*largest*ordinary**3 >= np.iinfo(np.int32).max:
                raise ValueError("Direct mixed Cartesian shell cache exceeds int32 indexing")
            register_integrals()
            shape = (nops, *density.shape) if mode == 0 else ((size,) if mode == 1 else env.shape)
            function = jax.ffi.ffi_call(f"gradscf_direct_jk_{kind}_geometry_cpu_v1",
                jax.ShapeDtypeStruct(shape, jnp.float64), vmap_method="sequential")
            operands = (c,) if kind == "coefficient" else ()
            coordinate = geometry_direction(env, left) if mode < 2 else left
            result = function(jnp.asarray(atoms), jnp.asarray(basis), pack(env, c, a, r),
                              *operands, density, reference, coordinate, right,
                              cart=np.int32(cart), cutoff=np.float64(cutoff),
                              with_j=np.int32(with_j), with_k=np.int32(with_k),
                              workers=np.int32(workers), mode=np.int32(mode))
            return result[coordinates] if mode == 2 else result

        def mixed_derivative(primitive, primals, tangents):
            env, c, a, r, density, reference, left, right = primals
            denv, dc, da, dr, dd, _, dl, dv = tangents
            primal = primitive.bind(*primals)
            zero = guard((denv, dc, da, dr),
                         "Direct J/K third or higher mixed basis derivatives are not implemented")
            terms = [jnp.zeros_like(primal)+zero]
            for index, tangent in ((4, dd), (6, dl), (7, dv)):
                if not isinstance(tangent, ad.Zero):
                    changed = list(primals)
                    changed[index] = tangent
                    terms.append(primitive.bind(*changed))
            return primal, sum(terms)

        def mixed_transpose(products, mode, cotangent, env, c, a, r, density, reference, left, right):
            if any(ad.is_undefined_primal(x) for x in (env, c, a, r, reference)):
                raise NotImplementedError("Direct mixed transpose requires its primal physical inputs")
            unknown = [index for index, x in ((4, density), (6, left), (7, right))
                       if ad.is_undefined_primal(x)]
            result = [None]*8
            if not unknown:
                return tuple(result)
            if len(unknown) != 1:
                raise NotImplementedError("A direct mixed transpose needs one unknown multilinear argument")
            index = unknown[0]
            if isinstance(cotangent, ad.Zero):
                result[index] = ad.Zero({4: density, 6: left, 7: right}[index].aval)
                return tuple(result)
            base = (env, c, a, r, density, reference)
            push, parameter_pull, coordinate_pull = products
            if index == 4:
                u, v, weights = ((left, right, cotangent) if mode == 0 else
                                  (left, cotangent, right) if mode == 1 else
                                  (cotangent, left, right))
                result[4] = _density_transpose(lambda d: push.bind(
                    env, c, a, r, d, reference, u, v), weights)
            elif mode == 0:
                result[index] = (coordinate_pull.bind(*base, right, cotangent) if index == 6
                                 else parameter_pull.bind(*base, left, cotangent))
            elif mode == 1:
                result[index] = (coordinate_pull.bind(*base, cotangent, right) if index == 6
                                 else push.bind(*base, left, cotangent))
            else:
                result[index] = (parameter_pull.bind(*base, cotangent, right) if index == 6
                                 else push.bind(*base, cotangent, left))
            return tuple(result)

        for mode, primitive in enumerate(products):
            def shape(env, c, a, r, density, reference, left, right, mode=mode, size=size):
                return (nops, *density.shape) if mode == 0 else ((size,) if mode == 1 else r.shape)
            # Nested geometry JVPs can materialize a zero basis tangent
            # inside custom_root. Only the mixed push has that last slot.
            register_cpu_product(primitive, partial(mixed_call, kind, size, mode), shape,
                                 skip_zero_direction=(mode == 0), integral_device=integral_device)
            batching.primitive_batchers[primitive] = partial(batch_product, primitive)
            ad.primitive_jvps[primitive] = partial(mixed_derivative, primitive)
            ad.primitive_transposes[primitive] = partial(mixed_transpose, products, mode)

    geometry_push, geometry_pull = {}, {}
    for order in (1, 2):
        push = core.Primitive(f"gradscf_direct_jk_physical_geometry_order{order}_jvp")
        pull = core.Primitive(f"gradscf_direct_jk_physical_geometry_order{order}_vjp")
        geometry_push[order], geometry_pull[order] = push, pull

        def geometry_call(is_pull, order, env, c, a, r, density, reference, *vectors):
            # Pack on the selected device. The same inner primitives serve
            # both physical basis AD and coordinate-only differentiation.
            base = pack(env, c, a, r), density, reference
            if is_pull:
                directions = [geometry_direction(env, v) for v in vectors[:-1]]
                result = pull_env[order].bind(*base, *directions, vectors[-1])
                return result[..., coordinates]
            directions = [geometry_direction(env, v) for v in vectors]
            return push_env[order].bind(*base, *directions)

        push.def_abstract_eval(lambda env, c, a, r, density, *args:
            jax.core.ShapedArray((nops, *density.shape), density.dtype))
        pull.def_abstract_eval(lambda env, c, a, r, *args:
            jax.core.ShapedArray((*args[-1].shape[:-4], *r.shape), r.dtype))
        for primitive, is_pull in ((push, False), (pull, True)):
            register_eager_dispatch(primitive)
            mlir.register_lowering(primitive, mlir.lower_fun(
                partial(geometry_call, is_pull, order), multiple_results=False))
            batching.primitive_batchers[primitive] = partial(batch_product, primitive)

    def geometry_derivative(order, is_pull, primals, tangents):
        env, c, a, r, density, reference, *vectors = primals
        denv, dc, da, dr, dd, _, *dvectors = tangents
        family = geometry_pull if is_pull else geometry_push
        primitive = family[order]
        primal = primitive.bind(*primals)
        terms = [jnp.zeros_like(primal)+guard((denv,),
                 "Direct geometry AD requires fixed environment control data")]
        base = (env, c, a, r, density, reference)
        for kind, tangent in (("coefficient", dc), ("exponent", da)):
            if not isinstance(tangent, ad.Zero):
                if integral_device == "gpu":
                    terms.append(jnp.zeros_like(primal)+guard((tangent,),
                        f"GPU direct J/K does not support {kind} derivatives"))
                elif order == 2:
                    terms.append(jnp.zeros_like(primal)+guard((tangent,),
                        "Direct J/K third mixed geometry/basis derivatives are not implemented"))
                elif is_pull:
                    contract = partial(mixed[kind][2].bind, *base, tangent)
                    weights = vectors[-1]
                    # The basis tangent is shared. Keep its transpose out
                    # of a nested scan (at most eight cotangents per call).
                    terms.append(jnp.stack([contract(w) for w in weights])
                                 if weights.ndim == 5 else contract(weights))
                else:
                    terms.append(mixed[kind][0].bind(*base, vectors[0], tangent))
        if not isinstance(dr, ad.Zero):
            if order == 2:
                terms.append(jnp.zeros_like(primal)+guard((dr,),
                    "Native direct J/K third geometry derivatives are not supported"))
            else:
                terms.append(family[2].bind(*base, dr, *vectors))
        if not isinstance(dd, ad.Zero):
            terms.append(primitive.bind(env, c, a, r, dd, reference, *vectors))
        for index, tangent in enumerate(dvectors):
            if not isinstance(tangent, ad.Zero):
                changed = list(vectors)
                changed[index] = tangent
                terms.append(primitive.bind(*base, *changed))
        return primal, sum(terms)

    def geometry_transpose(order, is_pull, cotangent, env, c, a, r, density, reference, *vectors):
        if any(ad.is_undefined_primal(x) for x in (env, c, a, r, reference)):
            raise NotImplementedError("Direct geometry transpose requires its primal physical inputs")
        arguments = (density, *vectors)
        unknown = [i for i, x in enumerate(arguments) if ad.is_undefined_primal(x)]
        result = [None]*(6+len(vectors))
        if not unknown:
            return tuple(result)
        if len(unknown) != 1:
            raise NotImplementedError("A direct geometry transpose needs one unknown multilinear argument")
        index = unknown[0]
        destination = 4 if index == 0 else 5+index
        base = (env, c, a, r, density, reference)
        if isinstance(cotangent, ad.Zero):
            result[destination] = ad.Zero(arguments[index].aval)
        elif not is_pull:
            if index == 0:
                result[4] = _density_transpose(lambda d: geometry_push[order].bind(
                    env, c, a, r, d, reference, *vectors), cotangent)
            else:
                fixed = [v for i, v in enumerate(vectors) if i != index-1]
                result[destination] = geometry_pull[order].bind(*base, *fixed, cotangent)
        elif index == 0:
            result[4] = _density_transpose(lambda d: geometry_push[order].bind(
                env, c, a, r, d, reference, *vectors[:-1], cotangent), vectors[-1])
        elif index == len(arguments)-1:
            result[destination] = geometry_push[order].bind(*base, *vectors[:-1], cotangent)
        else:
            result[destination] = geometry_pull[order].bind(*base, cotangent, vectors[-1])
        return tuple(result)

    for order in (1, 2):
        for primitive, is_pull in ((geometry_push[order], False), (geometry_pull[order], True)):
            ad.primitive_jvps[primitive] = partial(geometry_derivative, order, is_pull)
            ad.primitive_transposes[primitive] = partial(geometry_transpose, order, is_pull)

        register_target_batch(geometry_pull[order])

    def cuda_call(kernel, transpose, via_host, env, c, a, r, density, reference, vector):
        def host(*_):
            return via_host(env, c, a, r, density, reference, vector)
        return kernel(transpose, host, pack(env, c, a, r), density, reference, vector)

    families = {}
    for kind, size in (("coefficient", len(coefficients)), ("exponent", len(exponents))):
        push = core.Primitive(f"gradscf_direct_jk_{kind}_jvp")
        pull = core.Primitive(f"gradscf_direct_jk_{kind}_vjp")
        families[kind] = push, pull

        def call(transpose, kind, size, env, c, a, r, density, reference, vector):
            angular = basis[:, 1].astype(np.int64)
            ordinary = int(np.max(basis[:, 3]*((angular+1)*(angular+2)//2)))
            if kind == "exponent":
                if np.any(angular > 10):
                    raise NotImplementedError("Direct exponent angular raising requires l <= 10")
                largest = int(np.max(basis[:, 3]*((angular+3)*(angular+4)//2)))
            elif transpose:
                largest = int(np.max(basis[:, 2]*((angular+1)*(angular+2)//2)))
            else:
                largest = ordinary
            if 3*largest*ordinary**3 >= np.iinfo(np.int32).max:
                raise ValueError("Direct basis Cartesian shell cache exceeds int32 indexing")
            register_integrals()
            suffix = "vjp" if transpose else "jvp"
            shape = (size,) if transpose else (nops, *density.shape)
            function = jax.ffi.ffi_call(f"gradscf_direct_jk_{kind}_{suffix}_cpu_v1",
                jax.ShapeDtypeStruct(shape, jnp.float64), vmap_method="sequential")
            operands = (c,) if kind == "coefficient" else ()
            return function(jnp.asarray(atoms), jnp.asarray(basis), pack(env, c, a, r),
                            *operands, density, reference, vector,
                            cart=np.int32(cart), cutoff=np.float64(cutoff),
                            with_j=np.int32(with_j), with_k=np.int32(with_k),
                            workers=np.int32(workers))

        kernel = cuda_jk_rule(atoms_key, basis_key, cart, cutoff, with_j, with_k,
                              strict=integral_device == "gpu",
                              parameter=(kind, coefficients if kind == "coefficient" else exponents))
        register_cpu_product(push, partial(call, False, kind, size),
                             lambda env, c, a, r, density, reference, vector: (nops, *density.shape),
                             skip_zero_direction=True, cuda_rule=partial(cuda_call, kernel, False),
                             integral_device=integral_device)
        register_cpu_product(pull, partial(call, True, kind, size),
                             lambda *args, size=size: (size,), cuda_rule=partial(cuda_call, kernel, True),
                             integral_device=integral_device)
        for primitive in (push, pull):
            batching.primitive_batchers[primitive] = partial(batch_product, primitive)

        def derivative(primitive, kind, is_pull, primals, tangents):
            env, c, a, r, density, reference, vector = primals
            denv, dc, da, dr, dd, _, dv = tangents
            primal = primitive.bind(*primals)
            zero = guard((denv, dc, da),
                         "Direct J/K pure or cross basis second derivatives are not implemented")
            terms = [jnp.zeros_like(primal)+zero]
            if not isinstance(dr, ad.Zero):
                terms.append(mixed[kind][1 if is_pull else 0].bind(
                    env, c, a, r, density, reference, dr, vector))
            if not isinstance(dd, ad.Zero):
                terms.append(primitive.bind(env, c, a, r, dd, reference, vector))
            if not isinstance(dv, ad.Zero):
                terms.append(primitive.bind(env, c, a, r, density, reference, dv))
            return primal, sum(terms)

        def transpose(is_pull, push, pull, cotangent, env, c, a, r, density, reference, vector):
            if any(ad.is_undefined_primal(x) for x in (env, c, a, r, reference)):
                raise NotImplementedError("Direct basis transposition requires its primal physical inputs")
            unknown_d, unknown_v = map(ad.is_undefined_primal, (density, vector))
            if unknown_d and unknown_v:
                raise NotImplementedError("A direct basis transpose requires one fixed linear argument")
            result = [None]*7
            if isinstance(cotangent, ad.Zero):
                if unknown_d: result[4] = ad.Zero(density.aval)
                if unknown_v: result[6] = ad.Zero(vector.aval)
            elif unknown_v:
                result[6] = (push if is_pull else pull).bind(
                    env, c, a, r, density, reference, cotangent)
            elif unknown_d:
                direction, weights = (cotangent, vector) if is_pull else (vector, cotangent)
                result[4] = _density_transpose(lambda d: push.bind(
                    env, c, a, r, d, reference, direction), weights)
            return tuple(result)

        for primitive, is_pull in ((push, False), (pull, True)):
            ad.primitive_jvps[primitive] = partial(derivative, primitive, kind, is_pull)
            ad.primitive_transposes[primitive] = partial(transpose, is_pull, push, pull)

    value = core.Primitive("gradscf_direct_jk_basis")

    def apply(env, c, a, r, density, reference):
        return operator.bind(pack(env, c, a, r), density, *((reference,) if screened else ()))

    value.def_impl(apply)
    value.def_abstract_eval(lambda env, c, a, r, density, reference:
                            jax.core.ShapedArray(_jk_shape(density, nops), jnp.float64))
    mlir.register_lowering(value, mlir.lower_fun(apply, multiple_results=False))

    def value_jvp(primals, tangents):
        env, c, a, r, density, reference = primals
        denv, dc, da, dr, dd, _ = tangents
        primal = value.bind(*primals)
        terms = []
        if rsh_mix is not None:
            # Density products and their transposes use the fused traversal.
            # Reuse the two analytic physical response rules for moving
            # centers and radial parameters, keeping inactive slots symbolic.
            active = [i for i in range(4) if not isinstance(tangents[i], ad.Zero)]
            if active:
                def physical(*operands):
                    args = list(primals[:4])
                    for i, operand in zip(active, operands):
                        args[i] = operand
                    def part(j, e):
                        apply = basis_value(atoms_key, basis_key, cart, cutoff, workers, j, True,
                                            private_output_bytes, screened, integral_device)
                        return apply(e, *args[1:], density, reference)
                    full = part(True, args[0].at[8].set(0.))
                    lr = part(False, args[0])
                    return jnp.stack((full[0], rsh_mix[0]*full[1] + rsh_mix[1]*lr[0]))
                terms.append(jax.jvp(physical, tuple(primals[i] for i in active),
                                     tuple(tangents[i] for i in active))[1])
            if not isinstance(dd, ad.Zero):
                terms.append(value.bind(env, c, a, r, dd, reference))
            return primal, sum(terms) if terms else ad.Zero.from_primal_value(primal)
        if not isinstance(denv, ad.Zero):
            terms.append(jnp.zeros_like(primal)+guard((denv,),
                "Direct J/K basis AD requires fixed environment control data"))
        for kind, tangent in (("coefficient", dc), ("exponent", da)):
            if isinstance(tangent, ad.Zero):
                continue
            # Old plugins must still accept closure zeros from custom_root
            # without silently discarding any nonzero basis direction.
            if integral_device == "gpu" and not cuda_basis_available():
                terms.append(jnp.zeros_like(primal)+guard((tangent,),
                    f"GPU direct J/K does not support {kind} derivatives"))
            else:
                terms.append(families[kind][0].bind(*primals, tangent))
        if not isinstance(dr, ad.Zero):
            terms.append(geometry_push[1].bind(*primals, dr))
        if not isinstance(dd, ad.Zero):
            terms.append(value.bind(env, c, a, r, dd, reference))
        return primal, sum(terms) if terms else ad.Zero.from_primal_value(primal)

    _register_density_rules(value, 4, nops, value_jvp)
    return value.bind
