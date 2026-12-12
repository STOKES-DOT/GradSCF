from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from jaxtyping import Array

from gradscf.integrals.basis import CartesianBasis


_DOUBLE_FACTORIAL_LOOKUP = (1.0, 1.0, 3.0, 15.0, 105.0)


@jax.custom_jvp
def _coordinate_power(base: Array, power: Array) -> Array:
    """Exact nonnegative integer powers with polynomial AD at zero.

    Angular powers are discrete integers. Dynamic ``base**power`` can form
    ``0 * base**-1`` when differentiating a linear monomial twice at zero.
    Clamping the lowered integer power avoids that undefined intermediate;
    the integer prefactor gives the exact zero derivative at every order.
    """
    power = jnp.asarray(power)
    if not jnp.issubdtype(power.dtype, jnp.integer):
        return base**power

    def low_order(x):
        square = x * x
        return jnp.where(power == 0, jnp.ones_like(x),
               jnp.where(power == 1, x,
               jnp.where(power == 2, square,
               jnp.where(power == 3, square * x, square * square))))

    # Use explicit products for small powers and the integer-power path for
    # higher powers, including those in derivatives of g functions.
    return jax.lax.cond(jnp.all((power >= 0) & (power <= 4)),
                        low_order, lambda x: x**power, base)


@_coordinate_power.defjvp
def _coordinate_power_jvp(primals, tangents):
    base, power = primals
    base_tangent, _ = tangents
    value = _coordinate_power(base, power)
    lowered = _coordinate_power(base, jnp.maximum(power - 1, 0))
    return value, power.astype(base.dtype) * lowered * base_tangent


def _as_device_array(value, dtype=None):
    if isinstance(value, jax.core.Tracer):
        return jnp.asarray(value, dtype=dtype)
    if isinstance(value, jax.Array):
        return value if dtype is None else value.astype(dtype)
    return jax.device_put(np.asarray(value, dtype=dtype))


def _primitive_cartesian_norm_array(exponents: Array, angulars: Array) -> Array:
    """Vectorized primitive cartesian normalization matching PySCF cart convention."""

    exponents = jnp.asarray(exponents)
    angulars = jnp.asarray(angulars, dtype=jnp.int32)
    double_factorial_lookup = jnp.asarray(_DOUBLE_FACTORIAL_LOOKUP, dtype=exponents.dtype)
    lx = angulars[:, 0][:, None]
    ly = angulars[:, 1][:, None]
    lz = angulars[:, 2][:, None]
    ltot = lx + ly + lz

    pref = (2.0 * exponents / jnp.pi) ** 0.75
    denom = (
        double_factorial_lookup[lx]
        * double_factorial_lookup[ly]
        * double_factorial_lookup[lz]
    )
    cart = pref * jnp.sqrt((4.0 * exponents) ** ltot / denom)

    ltot_f = ltot.astype(exponents.dtype)
    numerator = (2.0 ** (2.0 * ltot_f + 3.0)) * jnp.exp(gammaln(ltot_f + 2.0))
    denominator = jnp.exp(gammaln(2.0 * ltot_f + 3.0)) * jnp.sqrt(jnp.pi)
    radial = jnp.sqrt(
        numerator * (2.0 * exponents) ** (ltot_f + 1.5) / denominator
    )
    return jnp.where(ltot <= 1, cart, radial)


@functools.partial(jax.jit, static_argnames=("deriv",))
def _evaluate_cartesian_ao_kernel(
    coords: Array,
    centers: Array,
    exponents: Array,
    coefficients: Array,
    nprims: Array,
    angulars: Array,
    *,
    deriv: int = 0,
) -> Array:
    if deriv not in (0, 1, 2):
        raise NotImplementedError("_evaluate_cartesian_ao_kernel supports deriv=0, 1, or 2.")

    ngrids = int(coords.shape[0])
    nao = int(centers.shape[0])
    if nao == 0:
        if deriv == 0:
            return jnp.zeros((ngrids, 0), dtype=coords.dtype)
        return jnp.zeros((4, ngrids, 0), dtype=coords.dtype)

    dtype = jnp.result_type(coords.dtype, exponents.dtype, coefficients.dtype)
    coords = coords.astype(dtype)
    centers = centers.astype(dtype)
    exponents = exponents.astype(dtype)
    coefficients = coefficients.astype(dtype)

    dx = coords[:, None, 0:1] - centers[None, :, 0:1]
    dy = coords[:, None, 1:2] - centers[None, :, 1:2]
    dz = coords[:, None, 2:3] - centers[None, :, 2:3]
    r2 = dx * dx + dy * dy + dz * dz

    lx = angulars[:, 0].astype(jnp.int32)[None, :, None]
    ly = angulars[:, 1].astype(jnp.int32)[None, :, None]
    lz = angulars[:, 2].astype(jnp.int32)[None, :, None]

    prim_mask = (
        jnp.arange(exponents.shape[1], dtype=jnp.int32)[None, None, :]
        < nprims[None, :, None]
    ).astype(dtype)
    # Padding is not a physical primitive. Normalizing alpha=0 before its
    # eventual zero mask introduces singular higher parameter derivatives.
    # Keep every active exponent dynamic and use a finite dummy value only
    # outside nprims, where the primitive contribution is identically zero.
    exponents = jnp.where(prim_mask[0] != 0, exponents, 1.)
    norms = _primitive_cartesian_norm_array(exponents, angulars).astype(dtype)

    exp_term = jnp.exp(-exponents[None, :, :] * r2)
    coeff_pref = coefficients[None, :, :] * norms[None, :, :] * prim_mask

    x_l = _coordinate_power(dx, lx)
    y_l = _coordinate_power(dy, ly)
    z_l = _coordinate_power(dz, lz)
    xyz = x_l * y_l * z_l
    primitive_values = coeff_pref * xyz * exp_term
    ao = jnp.sum(primitive_values, axis=-1)
    if deriv == 0:
        return ao

    x_lm1 = _coordinate_power(dx, jnp.maximum(lx - 1, 0))
    y_lm1 = _coordinate_power(dy, jnp.maximum(ly - 1, 0))
    z_lm1 = _coordinate_power(dz, jnp.maximum(lz - 1, 0))
    x_lp1 = _coordinate_power(dx, lx + 1)
    y_lp1 = _coordinate_power(dy, ly + 1)
    z_lp1 = _coordinate_power(dz, lz + 1)

    d_primitive_x = coeff_pref * exp_term * (
        lx.astype(dtype) * x_lm1 * y_l * z_l
        - 2.0 * exponents[None, :, :] * x_lp1 * y_l * z_l
    )
    d_primitive_y = coeff_pref * exp_term * (
        ly.astype(dtype) * x_l * y_lm1 * z_l
        - 2.0 * exponents[None, :, :] * x_l * y_lp1 * z_l
    )
    d_primitive_z = coeff_pref * exp_term * (
        lz.astype(dtype) * x_l * y_l * z_lm1
        - 2.0 * exponents[None, :, :] * x_l * y_l * z_lp1
    )

    deriv_x = jnp.sum(d_primitive_x, axis=-1)
    deriv_y = jnp.sum(d_primitive_y, axis=-1)
    deriv_z = jnp.sum(d_primitive_z, axis=-1)
    if deriv == 1:
        return jnp.stack([ao, deriv_x, deriv_y, deriv_z], axis=0)

    lx_minus_two = jnp.maximum(lx - 2, 0)
    ly_minus_two = jnp.maximum(ly - 2, 0)
    lz_minus_two = jnp.maximum(lz - 2, 0)
    x_lm2 = _coordinate_power(dx, lx_minus_two)
    y_lm2 = _coordinate_power(dy, ly_minus_two)
    z_lm2 = _coordinate_power(dz, lz_minus_two)

    lx_f = lx.astype(dtype)
    ly_f = ly.astype(dtype)
    lz_f = lz.astype(dtype)
    exponents_b = exponents[None, :, :]
    two_alpha = 2.0 * exponents_b
    four_alpha_sq = 4.0 * exponents_b * exponents_b

    d2_primitive_x = coeff_pref * exp_term * (
        lx_f * jnp.maximum(lx_f - 1.0, 0.0) * x_lm2 * y_l * z_l
        - two_alpha * (2.0 * lx_f + 1.0) * x_l * y_l * z_l
        + four_alpha_sq * x_lp1 * dx * y_l * z_l
    )
    d2_primitive_y = coeff_pref * exp_term * (
        ly_f * jnp.maximum(ly_f - 1.0, 0.0) * x_l * y_lm2 * z_l
        - two_alpha * (2.0 * ly_f + 1.0) * x_l * y_l * z_l
        + four_alpha_sq * x_l * y_lp1 * dy * z_l
    )
    d2_primitive_z = coeff_pref * exp_term * (
        lz_f * jnp.maximum(lz_f - 1.0, 0.0) * x_l * y_l * z_lm2
        - two_alpha * (2.0 * lz_f + 1.0) * x_l * y_l * z_l
        + four_alpha_sq * x_l * y_l * z_lp1 * dz
    )
    laplacian = jnp.sum(d2_primitive_x + d2_primitive_y + d2_primitive_z, axis=-1)
    return jnp.stack([ao, deriv_x, deriv_y, deriv_z, laplacian], axis=0)


@functools.partial(jax.jit, static_argnames=("deriv",))
def _evaluate_cartesian_ao_value_and_derivatives_kernel(
    coords: Array,
    centers: Array,
    exponents: Array,
    coefficients: Array,
    nprims: Array,
    angulars: Array,
    *,
    deriv: int,
) -> tuple[Array, Array]:
    values = _evaluate_cartesian_ao_kernel.__wrapped__(
        coords,
        centers,
        exponents,
        coefficients,
        nprims,
        angulars,
        deriv=deriv,
    )
    return values[0], values


def _basis_kernel_arrays(basis: CartesianBasis, coords: Array):
    return (
        _as_device_array(coords),
        _as_device_array(basis.ao_centers),
        _as_device_array(basis.ao_exponents_padded),
        _as_device_array(basis.ao_coefficients_padded),
        _as_device_array(basis.ao_nprims, dtype=np.int32),
        _as_device_array(basis.ao_angulars, dtype=np.int32),
    )


def evaluate_cartesian_ao(
    basis: CartesianBasis,
    coords: Array,
    *,
    deriv: int = 0,
    chunk_size: int | None = None,
) -> Array:
    """Evaluate contracted cartesian AO values on a quadrature grid.

    Shapes:
    - ``deriv=0``: ``(ngrids, nao)``
    - ``deriv=1``: ``(4, ngrids, nao)`` where axis 0 is ``[value, dx, dy, dz]``
    - ``deriv=2``: ``(5, ngrids, nao)`` where axis 0 is ``[value, dx, dy, dz, laplacian]``
    """

    coords_arr, centers, exponents, coefficients, nprims, angulars = _basis_kernel_arrays(
        basis,
        coords,
    )

    if chunk_size is None or int(chunk_size) <= 0:
        return _evaluate_cartesian_ao_kernel(
            coords_arr,
            centers,
            exponents,
            coefficients,
            nprims,
            angulars,
            deriv=deriv,
        )

    block = int(chunk_size)
    ngrids = int(coords_arr.shape[0])
    if ngrids <= block:
        return _evaluate_cartesian_ao_kernel(
            coords_arr,
            centers,
            exponents,
            coefficients,
            nprims,
            angulars,
            deriv=deriv,
        )

    outputs: list[Array] = []
    for start in range(0, ngrids, block):
        stop = min(start + block, ngrids)
        coords_block = coords_arr[start:stop]
        block_len = stop - start
        if block_len < block:
            coords_block = jnp.pad(coords_block, ((0, block - block_len), (0, 0)))
        block_out = _evaluate_cartesian_ao_kernel(
            coords_block,
            centers,
            exponents,
            coefficients,
            nprims,
            angulars,
            deriv=deriv,
        )
        if block_len < block:
            if deriv == 0:
                block_out = block_out[:block_len, :]
            else:
                block_out = block_out[:, :block_len, :]
        outputs.append(block_out)

    if deriv == 0:
        return jnp.concatenate(outputs, axis=0)
    return jnp.concatenate(outputs, axis=1)


def evaluate_cartesian_ao_with_derivatives(
    basis: CartesianBasis,
    coords: Array,
    *,
    deriv: int = 1,
    spherical: bool | None = None,
) -> tuple[Array, Array]:
    """Evaluate AO values and derivatives.

    For a canonical contracted basis, a boolean spherical flag selects
    shell-local Cartesian or real spherical columns. The default treats
    independently supplied Cartesian AO rows as independent parameters.
    """
    if deriv not in (1, 2):
        raise NotImplementedError("evaluate_cartesian_ao_with_derivatives supports deriv=1 or 2.")
    if spherical is not None and getattr(basis, "shells", ()):
        from ._native_ao import _shell_layout, _supports_shell_layout, evaluate_shell_ao

        if spherical or _supports_shell_layout(basis):
            layout = _shell_layout(basis, spherical=spherical)
            values = evaluate_shell_ao(_as_device_array(coords), _as_device_array(basis.shell_centers),
                _as_device_array(basis.shell_exponents_padded),
                _as_device_array(basis.shell_coefficients_padded), layout, deriv=deriv)
            return values[0], values
    if spherical:
        raise ValueError("Spherical AO derivatives require a contracted shell basis.")
    coords_arr, centers, exponents, coefficients, nprims, angulars = _basis_kernel_arrays(
        basis,
        coords,
    )
    return _evaluate_cartesian_ao_value_and_derivatives_kernel(
        coords_arr,
        centers,
        exponents,
        coefficients,
        nprims,
        angulars,
        deriv=deriv,
    )
