"""First/second coordinate response with the same primal quartet selection.

Screen indicators have zero derivative away from their thresholds. Products
differentiate that screened approximation, without a physical error bound.
"""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import ad, batching

from ...._native import register_integrals
from .libintx_jk import cuda_jk_rule
from .common import batch_product, register_cpu_product, register_target_batch


@lru_cache(maxsize=32)
def geometry_products(atoms_key, basis_key, cart, with_j, with_k, *, workers=1, cutoff=0.,
                      private_output_bytes=None, integral_device="auto"):
    from ..jk import _density_transpose, _private_output_limit, _zero_basis_tangent

    quota = _private_output_limit(private_output_bytes)

    atoms = np.asarray(atoms_key, dtype=np.int32)
    basis = np.asarray(basis_key, dtype=np.int32)
    nops = int(with_j) + int(with_k)
    products, adjoints = {}, {}
    cuda_rule = cuda_jk_rule(atoms_key, basis_key, cart, cutoff, with_j, with_k,
                             strict=integral_device == "gpu")

    for order in (1, 2):
        push = core.Primitive(f"gradscf_direct_jk_geometry_order{order}_jvp")
        pull = core.Primitive(f"gradscf_direct_jk_geometry_order{order}_vjp")
        products[order], adjoints[order] = push, pull

        def call(transpose, order, env, density, reference, *vectors):
            handle = register_integrals()
            empty = jnp.zeros((0,), dtype=env.dtype)
            direction = vectors[0] if (order == 2 or not transpose) else empty
            vector = vectors[-1] if (order == 2 or transpose) else empty
            shape = env.shape if transpose else (nops, *density.shape)
            target = "gradscf_direct_jk_geometry_vjp_cpu_v2" if transpose else "gradscf_direct_jk_geometry_jvp_cpu_v1"
            options = dict(workers=np.int32(workers)) if transpose else {}
            operands = (direction, vector)
            if transpose and vector.ndim == 5:
                if not hasattr(handle, "GradSCFDirectJKGeometryVJPBatch"):
                    raise RuntimeError("Rebuild native integrals for batched direct J/K geometry VJPs.")
                target = "gradscf_direct_jk_geometry_vjp_batch_cpu_v1"
                shape = (vector.shape[0], *env.shape)
                options["cutoff"] = np.float64(cutoff)
                operands = (reference, *operands)
            elif not transpose and workers > 1 and quota and hasattr(handle, "GradSCFDirectJKGeometryJVPParallel"):
                target = "gradscf_direct_jk_geometry_jvp_cpu_v2"
                options = dict(workers=np.int32(workers), cutoff=np.float64(cutoff),
                               private_output_bytes=np.int64(quota))
                operands = (reference, *operands)
            elif cutoff > 0:
                suffix = "VJP" if transpose else "JVP"
                if not hasattr(handle, f"GradSCFDirectJKGeometryScreened{suffix}"):
                    raise RuntimeError("Screened direct geometry requires rebuilding with "
                                       "python -m gradscf.integrals._native.build and restarting the process")
                target = f"gradscf_direct_jk_geometry_screened_{suffix.lower()}_cpu_v1"
                options["cutoff"] = np.float64(cutoff)
                operands = (reference, *operands)
            function = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(shape, jnp.float64),
                                         vmap_method="sequential")
            return function(jnp.asarray(atoms), jnp.asarray(basis), env, density, *operands,
                            order=np.int32(order), cart=np.int32(cart),
                            with_j=np.int32(with_j), with_k=np.int32(with_k), **options)

        register_cpu_product(push, partial(call, False, order),
                             lambda env, density, *vectors: (nops, *density.shape),
                             cuda_rule=partial(cuda_rule, False), integral_device=integral_device)
        register_cpu_product(pull, partial(call, True, order),
                             lambda env, density, *vectors: (*vectors[-1].shape[:-4], *env.shape),
                             cuda_rule=partial(cuda_rule, True), integral_device=integral_device)
        for primitive in (push, pull):
            batching.primitive_batchers[primitive] = partial(batch_product, primitive)

    def derivative(order, transpose, primals, tangents):
        env, density, reference, *vectors = primals
        denv, ddensity, _, *dvectors = tangents
        family = adjoints if transpose else products
        primitive = family[order]
        primal = primitive.bind(*primals)
        terms = []
        if not isinstance(denv, ad.Zero):
            if order == 2:
                # Permit instantiated closure zeros, but no genuine third
                # coordinate derivative. This guard has its own linear rule.
                zero = _zero_basis_tangent("Native direct J/K third geometry derivatives are not supported",
                                           strict=integral_device == "gpu").bind(denv)
                terms.append(jnp.zeros_like(primal) + zero)
            else:
                terms.append(family[2].bind(env, density, reference, denv, *vectors))
        if not isinstance(ddensity, ad.Zero):
            terms.append(primitive.bind(env, ddensity, reference, *vectors))
        for index, tangent in enumerate(dvectors):
            if not isinstance(tangent, ad.Zero):
                changed = list(vectors)
                changed[index] = tangent
                terms.append(primitive.bind(env, density, reference, *changed))
        return primal, sum(terms) if terms else ad.Zero.from_primal_value(primal)

    def transpose_rule(order, is_adjoint, cotangent, env, density, reference, *vectors):
        if ad.is_undefined_primal(env) or ad.is_undefined_primal(reference):
            raise NotImplementedError("Direct J/K geometry transposition requires its primal environment and screen reference")
        arguments = (density, *vectors)
        unknown = [index for index, value in enumerate(arguments) if ad.is_undefined_primal(value)]
        result = [None] * (len(arguments)+1)
        # Reference selects a discrete primal mask. It is independent of the
        # multilinear density/direction slots, including their transpose batches.

        def with_reference():
            return (result[0], result[1], None, *result[2:])

        if not unknown:
            return with_reference()
        if len(unknown) != 1:
            raise NotImplementedError("A direct geometry transpose needs one unknown multilinear argument")
        index = unknown[0]
        if isinstance(cotangent, ad.Zero):
            result[index+1] = ad.Zero(arguments[index].aval)
        elif not is_adjoint:
            if index == 0:
                result[1] = _density_transpose(
                    lambda dm: products[order].bind(env, dm, reference, *vectors), cotangent)
            else:
                fixed = [value for position, value in enumerate(vectors) if position != index-1]
                result[index+1] = adjoints[order].bind(env, density, reference, *fixed, cotangent)
        elif index == 0:
            result[1] = _density_transpose(
                lambda dm: products[order].bind(env, dm, reference, *vectors[:-1], cotangent), vectors[-1])
        elif index == len(arguments)-1:
            result[index+1] = products[order].bind(env, density, reference, *vectors[:-1], cotangent)
        else:
            # Coordinate slots of a Hessian are symmetric; its output adjoint
            # supplies the free slot when transposing the fixed direction.
            result[index+1] = adjoints[order].bind(env, density, reference, cotangent, vectors[-1])
        return with_reference()

    for order in (1, 2):
        for primitive, is_adjoint in ((products[order], False), (adjoints[order], True)):
            ad.primitive_jvps[primitive] = partial(derivative, order, is_adjoint)
            ad.primitive_transposes[primitive] = partial(transpose_rule, order, is_adjoint)
        register_target_batch(adjoints[order])
    return products, adjoints
