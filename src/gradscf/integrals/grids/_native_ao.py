"""Shell-local AO collocation with JAX-linearizable geometry and basis response."""

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir
import numpy as np

from ..backends.native.autodiff.common import batch_product
from ..basis.cartesian import cartesian_angular_tuples
from ..basis.representation import _spherical_shell_blocks
from .ao import _coordinate_power, _primitive_cartesian_norm_array


_MAX_NATIVE_L = 4


@dataclass(frozen=True)
class _ShellLayout:
    shells: tuple
    row_ptr: tuple
    powers: tuple
    projection: tuple
    cart_starts: tuple
    output_shells: tuple
    term_outputs: tuple

    @property
    def nao(self):
        return len(self.output_shells)


def _supports_shell_layout(basis):
    shells = getattr(basis, "shells", ())
    return bool(shells) and all(sum(shell.angulars[0]) <= _MAX_NATIVE_L for shell in shells)


def _shell_layout(basis, *, spherical):
    """Pack a canonical contracted basis in shell and contraction order."""
    specs = tuple((tuple(shell.angulars), len(shell.exponents)) for shell in basis.shells)
    offset = 0
    for shell in basis.shells:
        next_offset = offset + len(shell.angulars)
        if not np.array_equal(shell.ao_indices, np.arange(offset, next_offset)):
            raise ValueError("Native grid collocation requires contiguous Cartesian shells.")
        offset = next_offset
    if offset != basis.nao or not specs:
        raise ValueError("Native grid collocation requires a complete contracted shell basis.")
    return _pack_shell_layout(specs, spherical)


@lru_cache(maxsize=64)
def _pack_shell_layout(specs, spherical):
    blocks = _spherical_shell_blocks() if spherical else None
    shells, powers, projection, cart_starts, output_shells, term_outputs = (
        [], [], [], [], [], [],
    )
    row_ptr = [0]
    cart_start = 0
    for index, (angulars, nprims) in enumerate(specs):
        l = sum(angulars[0])
        if l > _MAX_NATIVE_L:
            raise NotImplementedError("Native grid collocation supports s through g shells.")
        block = blocks[l] if spherical else np.eye(len(angulars))
        if spherical and angulars != tuple(cartesian_angular_tuples(l)):
            raise ValueError("Native real-spherical projection requires complete Cartesian shells.")
        out_start = len(output_shells)
        for col in range(block.shape[1]):
            for row in np.flatnonzero(block[:, col]):
                powers.append(angulars[row])
                projection.append(float(block[row, col]))
                term_outputs.append(len(output_shells))
            output_shells.append(index)
            row_ptr.append(len(powers))
        cart_starts.append(cart_start)
        cart_start += len(angulars)
        shells.append((l, nprims, out_start, len(output_shells)))
    return _ShellLayout(*map(tuple, (shells, row_ptr, powers, projection, cart_starts,
                                    output_shells, term_outputs)))


def _shell_ao_reference(coords, centers, exponents, prefactors, layout, deriv):
    """Differentiable shell radial moments and sparse angular polynomials."""
    shell_ids = jnp.asarray(layout.output_shells, dtype=jnp.int32)
    term_ids = jnp.asarray(layout.term_outputs, dtype=jnp.int32)
    powers = jnp.asarray(layout.powers, dtype=jnp.int32)
    projection = jnp.asarray(layout.projection, dtype=coords.dtype)
    delta = coords[:, None, :] - centers[None, :, :]
    r2 = jnp.sum(delta**2, axis=-1)
    gaussian = jnp.exp(-r2[..., None] * exponents) * prefactors
    f0 = jnp.sum(gaussian, axis=-1)[:, shell_ids]

    def angular(monomials):
        terms = (monomials * projection).T
        return jax.ops.segment_sum(terms, term_ids, layout.nao, indices_are_sorted=True).T

    xyz = delta[:, shell_ids, :]
    terms = xyz[:, term_ids, :]
    monomials = _coordinate_power(terms, powers)
    x, y, z = jnp.moveaxis(monomials, -1, 0)
    polynomial = angular(x * y * z)
    values = f0 * polynomial
    if deriv == 0:
        return values[None, :, :]

    lower1 = _coordinate_power(terms, jnp.maximum(powers - 1, 0)) * powers
    cyclic = monomials[..., (1, 2, 0)] * monomials[..., (2, 0, 1)]
    dpoly = jnp.stack(tuple(angular(p) for p in
                            jnp.moveaxis(lower1 * cyclic, -1, 0)))
    f1 = jnp.sum(gaussian * exponents, axis=-1)[:, shell_ids]
    xyz = jnp.moveaxis(xyz, -1, 0)
    gradient = f0 * dpoly - 2 * f1 * xyz * polynomial
    result = jnp.concatenate((values[None], gradient))
    if deriv == 1:
        return result

    lower2 = (_coordinate_power(terms, jnp.maximum(powers - 2, 0)) * powers
              * jnp.maximum(powers - 1, 0))
    lap_poly = angular(jnp.sum(lower2 * cyclic, axis=-1))
    f2 = jnp.sum(gaussian * exponents**2, axis=-1)[:, shell_ids]
    order = jnp.asarray(tuple(shell[0] for shell in layout.shells))[shell_ids]
    # Each angular polynomial is homogeneous, so r dot grad(P) = l P.
    lap = f0 * lap_poly + polynomial * (4 * r2[:, shell_ids] * f2 - 2 * (2 * order + 3) * f1)
    return jnp.concatenate((result, lap[None]))


def _collocate_impl(coords, centers, exponents, prefactors, layout, deriv):
    from .._native import register_ao_grid

    platforms = register_ao_grid() if coords.dtype == jnp.float64 else ()
    reference = partial(_shell_ao_reference, layout=layout, deriv=deriv)
    if not platforms:
        return reference(coords, centers, exponents, prefactors)
    ncomponents = (1, 4, 5)[deriv]
    signature = jax.ShapeDtypeStruct((ncomponents, layout.nao, coords.shape[0]), coords.dtype)
    metadata = (
        jnp.asarray(layout.shells, dtype=jnp.int32),
        jnp.asarray(layout.row_ptr, dtype=jnp.int32),
        jnp.asarray(layout.powers, dtype=jnp.int32),
        jnp.asarray(layout.projection, dtype=coords.dtype),
    )
    targets = {platform: partial(
        jax.ffi.ffi_call(f"gradscf_ao_grid_{platform}_v1", signature, vmap_method="sequential"),
        deriv=np.int64(deriv),
    ) for platform in platforms}
    def portable(coords, centers, exponents, prefactors, *_):
        return reference(coords, centers, exponents, prefactors).transpose(0, 2, 1)

    values = jax.lax.platform_dependent(coords, centers, exponents, prefactors, *metadata,
                                        default=portable, **targets)
    return values.transpose(0, 2, 1)


# A scan can partially evaluate a checkpointed custom_jvp, exposing its
# raw FFI call in the linearized body. Keep the operation opaque until MLIR
# lowering so a second differentiation still sees the shell JVP. Static
# layouts share a single primitive rather than growing the global AD tables.
_collocate = core.Primitive("gradscf_grid_collocate")
_collocate.def_impl(_collocate_impl)


@_collocate.def_abstract_eval
def _collocate_shape(coords, centers, exponents, prefactors, *, layout, deriv):
    return jax.core.ShapedArray(((1, 4, 5)[deriv], coords.shape[0], layout.nao), coords.dtype)


def _collocate_jvp(primals, tangents, *, layout, deriv):
    value = _collocate.bind(*primals, layout=layout, deriv=deriv)
    reference = jax.checkpoint(partial(_shell_ao_reference, layout=layout, deriv=deriv))
    directions = tuple(ad.instantiate_zeros(t) for t in tangents)
    return value, jax.jvp(reference, primals, directions)[1]


mlir.register_lowering(_collocate, mlir.lower_fun(_collocate_impl, multiple_results=False))
batching.primitive_batchers[_collocate] = partial(batch_product, _collocate)
ad.primitive_jvps[_collocate] = _collocate_jvp


@partial(jax.jit, static_argnames=("layout", "deriv"))
def evaluate_shell_ao(coords, centers, exponents, coefficients, layout, *, deriv=0):
    """Collocate packed shells, with exact JVPs and transposable VJPs."""
    if deriv not in (0, 1, 2):
        raise ValueError("Native grid collocation requires deriv in (0,1,2).")
    dtype = jnp.result_type(coords, exponents, coefficients)
    coords, centers, exponents, coefficients = (
        jnp.asarray(a, dtype=dtype) for a in (coords, centers, exponents, coefficients)
    )
    nshell = len(layout.shells)
    if (coords.ndim != 2 or coords.shape[1] != 3 or centers.shape != (nshell, 3)
            or exponents.ndim != 2 or exponents.shape[0] != nshell
            or exponents.shape != coefficients.shape
            or exponents.shape[1] < max(shell[1] for shell in layout.shells)):
        raise ValueError("Invalid coordinate or packed shell operand shapes for native AO collocation.")
    if coords.shape[0] == 0:
        values = jnp.zeros(((1, 4, 5)[deriv], 0, layout.nao), dtype=dtype)
        return values if deriv else values[0]

    shell_info = jnp.asarray(layout.shells, dtype=jnp.int32)
    active = jnp.arange(exponents.shape[1]) < shell_info[:, 1, None]
    exponents = jnp.where(active, exponents, 1.)
    angulars = jnp.stack((shell_info[:, 0], jnp.zeros(nshell, dtype=jnp.int32),
                          jnp.zeros(nshell, dtype=jnp.int32)), axis=1)
    norms = _primitive_cartesian_norm_array(exponents, angulars)
    prefactors = jnp.where(active, coefficients, 0.) * norms
    values = _collocate.bind(coords, centers, exponents, prefactors, layout=layout, deriv=deriv)
    return values if deriv else values[0]
