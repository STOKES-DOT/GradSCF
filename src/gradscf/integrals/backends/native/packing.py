"""Libcint ATM/BAS topology tables and differentiable ENV packing.

Nuclear atoms and floating basis-center atoms have independent storage.
"""
from dataclasses import replace
from functools import partial
from math import gamma

import jax
import jax.numpy as jnp
import numpy as np

from ...basis.types import check_parameter_shapes
from ...basis.normalization import _normalized_radial, normalized_shell_coefficients


def _templates(topology, parameters):
    """Pass shared immutable shell leaves only once across the JIT boundary.

    Only identical objects are shared. AD supplies distinct tracers for
    independent parameters, even when their initial values are identical.
    """
    slots = {}
    labels, exponents, coefficients, order = [], [], [], []
    for l, a, c in zip(topology.angular_momenta, parameters.exponents, parameters.coefficients):
        key = l, id(a), id(c)
        if key not in slots:
            slots[key] = len(labels)
            labels.append(l)
            exponents.append(a)
            coefficients.append(c)
        order.append(slots[key])
    return (tuple(labels), tuple(order)), tuple(exponents), tuple(coefficients)


def _shell_data(layout, exponents, coefficients):
    """Batch by radial shape, including distinct angular momenta, then expand."""
    labels, order = layout
    groups = {}
    for i, c in enumerate(coefficients):
        groups.setdefault(c.shape, []).append(i)
    chunks = []
    offsets = [None] * len(labels)
    start = 0
    for (nprim, nctr), indices in groups.items():
        alpha = jnp.stack([exponents[i] for i in indices])
        raw = jnp.stack([coefficients[i] for i in indices])
        powers = [labels[i]+1.5 for i in indices]
        dtype = jnp.result_type(alpha, 1.)
        normalized = jax.vmap(_normalized_radial)(
            alpha, raw, jnp.asarray(powers, dtype),
            jnp.asarray([gamma(n) for n in powers], dtype))
        chunks.append(jnp.concatenate((alpha[:, None, :], normalized.swapaxes(1, 2)), axis=1).ravel())
        width = nprim*(1+nctr)
        for i in indices:
            offsets[i] = np.arange(start, start+width, dtype=np.int32)
            start += width
    return jnp.concatenate(chunks)[np.concatenate([offsets[i] for i in order])]


@partial(jax.jit, static_argnums=0)
def _normalized_data(layout, exponents, coefficients, coords, centers, origin):
    packed = _shell_data(layout, exponents, coefficients)
    return _environment(coords, centers, (packed,), origin)


def pack(plan, parameters, *, origin=None):
    """Pack libcint ATM/BAS/ENV without freezing dynamic numerical values.

    Nuclear atoms and zero-charge basis-center atoms are separate. This
    permits floating centers without spuriously moving nuclear potentials.
    """
    check_parameter_shapes(plan.topology, parameters)
    return plan.atm, plan.bas, _normalized_data(
        *_templates(plan.topology, parameters), parameters.nuclear_coords, parameters.centers, origin)


def _environment(coords, centers, shells, origin):
    # build_tables lays out header, all coordinates, then consecutive
    # (exponents, contraction-major coefficients) pairs without padding.
    if not jax.config.x64_enabled:
        raise ValueError("The native integral backend requires JAX float64 enabled.")
    env = jnp.zeros(20, dtype=jnp.float64)
    if origin is not None:
        origin = jnp.asarray(origin)
        if origin.shape != (3,):
            raise ValueError("Integral origin must have shape (3,).")
        env = env.at[1:4].set(origin)
    return jnp.concatenate((env, coords.ravel(), centers.ravel(),
                            *shells), dtype=jnp.float64)


def pack_environment(plan, parameters, coefficients, *, origin=None):
    check_parameter_shapes(plan.topology, parameters)
    shells = (v for a, c in zip(parameters.exponents, coefficients) for v in (a, c.T.ravel()))
    return plan.atm, plan.bas, _environment(parameters.nuclear_coords, parameters.centers, shells, origin)


@partial(jax.jit, static_argnums=(0, 5))
def _separated_data(layout, exponents, coefficients, coords, centers, with_one):
    """Normalize once for independent direct AD operands and optional device S/T/V."""
    packed = _shell_data(layout, exponents, coefficients)
    offset = 0
    alpha, coeff = [], []
    for slot in layout[1]:
        n, k = coefficients[slot].shape
        alpha.extend(range(offset, offset+n))
        coeff.extend(range(offset+n, offset+n*(k+1)))
        offset += n*(k+1)
    # Live data in ENV would introduce spurious basis tangents. In particular
    # gather exponents from their own leaves, independently of coefficients.
    static = np.zeros(offset, dtype=np.float64)
    static[alpha] = 1.
    if with_one:
        one = _environment(coords, centers, (packed,), None)
        coords, centers = jnp.zeros_like(coords), jnp.zeros_like(centers)
    env = _environment(coords, centers, (jnp.asarray(static),), None)
    inputs = env, packed[np.asarray(coeff, np.int32)], jnp.concatenate([exponents[i] for i in layout[1]])
    return (inputs, one) if with_one else inputs


def direct_and_one_electron(plan, parameters):
    """Return the direct operands and the fully populated one-electron ENV."""
    check_parameter_shapes(plan.topology, parameters)
    return _separated_data(*_templates(plan.topology, parameters),
                           parameters.nuclear_coords, parameters.centers, True)


def coefficient_data(plan, parameters, *, active_shells=None, separate_exponents=False):
    """Separate active normalized coefficients and optionally exponents.

    Normalization follows the actual exponents in JAX. With separate
    exponents, their ENV placeholders are constant so native exponent
    products and the normalization chain both contribute to the gradient.
    ``active_shells`` selects leading orbital shells for a combined RI plan.
    """
    check_parameter_shapes(plan.topology, parameters)
    count = len(plan.bas) if active_shells is None else int(active_shells)
    if not 0 < count <= len(plan.bas):
        raise ValueError("Invalid active coefficient shell count.")
    if separate_exponents and count == len(plan.bas):
        return plan.atm, plan.bas, *_separated_data(
            *_templates(plan.topology, parameters), parameters.nuclear_coords, parameters.centers, False)
    normalized = tuple(normalized_shell_coefficients(l, a, c)
                       for l, a, c in zip(plan.topology.angular_momenta,
                                         parameters.exponents, parameters.coefficients))
    fixed = tuple(jnp.zeros_like(c) if i < count else c
                  for i, c in enumerate(normalized))
    packed_parameters = parameters
    if separate_exponents:
        packed_parameters = replace(parameters, exponents=tuple(
            jnp.ones_like(a) if i < count else a
            for i,a in enumerate(parameters.exponents)))
    atm, bas, env = pack_environment(plan, packed_parameters, fixed)
    coefficients = jnp.concatenate(tuple(c.T.ravel() for c in normalized[:count]))
    if separate_exponents:
        return atm, bas, env, coefficients, jnp.concatenate(parameters.exponents[:count])
    return atm, bas, env, coefficients


def build_tables(topology):
    nnuc = len(topology.nuclear_charges)
    nsh = len(topology.angular_momenta)
    atm = np.zeros((nnuc+nsh, 6), dtype=np.int32)
    atm[:nnuc, 0] = topology.nuclear_charges
    atm[:, 2] = 1  # point nuclear model; basis-center atoms have zero charge
    atm[:, 1] = 20 + np.arange(nnuc+nsh)*3
    offset = 20 + 3*(nnuc+nsh)
    bas = np.zeros((nsh, 8), dtype=np.int32)
    for i, (l, np_, nc) in enumerate(zip(topology.angular_momenta,
                                        topology.primitive_counts, topology.contraction_counts)):
        bas[i, :4] = (nnuc+i, l, np_, nc)
        bas[i, 5] = offset
        bas[i, 6] = offset + np_
        offset += np_ + np_*nc
    atm.setflags(write=False)
    bas.setflags(write=False)
    return atm, bas, offset
