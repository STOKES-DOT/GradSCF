"""Shared batching for native derivative product primitives."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.interpreters import ad, batching, mlir


def batch_product(primitive, args, axes, **params):
    size = next(a.shape[axis] for a, axis in zip(args, axes) if axis is not None)
    arrays = tuple(batching.bdim_at_front(a, axis, size) for a, axis in zip(args, axes))
    return jax.lax.map(lambda xs: primitive.bind(*xs, **params), arrays), 0


def register_eager_dispatch(primitive):
    """Dispatch eager calls through lowerings even inside ``disable_jit``."""
    jit_bind = jax.jit(primitive.bind)

    def dispatch(*args):
        # A primitive still needs compilation; an uncompiled bind recurses
        # into this implementation when the caller disables ordinary JIT.
        with jax.disable_jit(False):
            return jit_bind(*args)

    primitive.def_impl(dispatch)


def validate_integral_device(integral_device):
    if not isinstance(integral_device, str) or integral_device not in ("auto", "cpu", "gpu"):
        raise ValueError("integral_device must be a static 'auto', 'cpu' or 'gpu'.")
    return integral_device


def register_cpu_product(primitive, call, shape, *, skip_zero_direction=False, cuda_rule=None,
                         integral_device="auto"):
    """Bind the integral route once per primitive, independently of the SCF device."""
    validate_integral_device(integral_device)
    # Eager calls must also dispatch through the platform-specific lowering.
    register_eager_dispatch(primitive)
    primitive.def_abstract_eval(lambda *args: jax.core.ShapedArray(shape(*args), jnp.float64))
    def lowering(implementation):
        # A nested implicit solve can supply a materialized zero direction.
        # Branch only in the lowering: AD must still see a linear primitive
        # with its full transpose, even at a zero-valued live direction.
        if skip_zero_direction:
            def evaluate(*args):
                return jax.lax.cond(
                    jnp.any(args[-1] != 0),
                    lambda: implementation(*args),
                    lambda: jnp.zeros(shape(*args), dtype=jnp.float64),
                )
        else:
            evaluate = implementation
        return mlir.lower_fun(evaluate, multiple_results=False)

    def reject_cpu(*args):
        raise RuntimeError(f"{primitive.name} requires GPU execution but was lowered on CPU.")

    mlir.register_lowering(primitive, lowering(reject_cpu if integral_device == "gpu" else call),
                           platform="cpu")
    host_call = jax.jit(call)

    def callback(*args):
        cpu = jax.local_devices(backend="cpu")[0]
        return np.asarray(host_call(*(jax.device_put(arg, cpu) for arg in args)))

    def via_host(*args):
        if integral_device == "gpu":
            raise NotImplementedError(f"{primitive.name} has no native GPU route for this request.")
        return jax.pure_callback(callback, jax.ShapeDtypeStruct(shape(*args), jnp.float64),
                                 *args, vmap_method="sequential")

    def cuda(*args):
        if integral_device != "cpu" and cuda_rule is not None:
            return cuda_rule(via_host, *args)
        return via_host(*args)

    mlir.register_lowering(primitive, lowering(cuda), platform="cuda")


# Keep in sync with the bounded private shell scratch in direct_jk_geometry.cc.
MAX_GEOMETRY_TARGETS = 8


def batch_density(primitive, index, args, axes):
    """Fold a mapped set of densities into the existing real J/K batch."""
    if axes[index] is None or any(a is not None for i, a in enumerate(axes) if i != index):
        return batch_product(primitive, args, axes)
    density = jnp.moveaxis(args[index], axes[index], 0)
    if not density.shape[0]:
        return batch_product(primitive, args, axes)
    if density.ndim == 5:
        # Keep all J weights before all K weights across mapped targets.
        flat = density.swapaxes(0, 1).reshape(2, -1, *density.shape[-2:])
        out = primitive.bind(*args[:index], flat, *args[index+1:])
        return out.reshape(density.shape[0], *density.shape[2:]), 0
    flat = density.reshape(-1, *density.shape[-2:])
    out = primitive.bind(*args[:index], flat, *args[index+1:])
    return out.reshape(out.shape[0], *density.shape), 1


def register_target_batch(pull, *, weight_ndim=4):
    """Fuse only cotangents of the same primal, mask and Hessian direction.

    A row is a J/K batch or a one-electron matrix. The native ABI also accepts
    a leading target dimension. JVPs keep that axis, while transposing
    a shared input requires summing all of the targets' contributions.
    """
    transpose = ad.primitive_transposes[pull]

    def batch(args, axes):
        if any(a is not None for a in axes[:-1]) or args[-1].ndim != weight_ndim + 1:
            return batch_product(pull, args, axes)
        weights = jnp.moveaxis(args[-1], axes[-1], 0)
        size = len(weights)
        if size < 2:
            return batch_product(pull, args, axes)
        apply = lambda block: pull.bind(*args[:-1], block)
        if size <= MAX_GEOMETRY_TARGETS:
            return apply(weights), 0
        blocks, tail = divmod(size, MAX_GEOMETRY_TARGETS)
        main = size - tail
        chunks = weights[:main].reshape(blocks, MAX_GEOMETRY_TARGETS, *weights.shape[1:])
        result = jax.lax.map(apply, chunks)
        result = result.reshape(main, *result.shape[2:])
        if tail:
            result = jnp.concatenate((result, apply(weights[main:])))
        return result, 0

    def grouped_transpose(cot, *args):
        weights = args[-1]
        unknown = ad.is_undefined_primal(weights)
        shape = weights.aval.shape if unknown else weights.shape
        if len(shape) == weight_ndim or isinstance(cot, ad.Zero):
            return transpose(cot, *args)
        rows = []
        for i in range(shape[0]):
            w = (ad.UndefinedPrimal(weights.aval.update(shape=shape[1:]))
                 if unknown else weights[i])
            rows.append(transpose(cot[i], *args[:-1], w))
        # A shared primal collects contributions from every target.
        return tuple(None if x[0] is None else (jnp.stack(x) if k == len(args)-1 else sum(x))
                     for k, x in enumerate(zip(*rows)))

    batching.primitive_batchers[pull] = batch
    ad.primitive_transposes[pull] = grouped_transpose
