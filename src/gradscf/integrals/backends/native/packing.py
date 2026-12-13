"""Libcint ATM/BAS topology tables and differentiable ENV packing.

Nuclear atoms and floating basis-center atoms have independent storage.
"""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ...basis.types import check_parameter_shapes
from ...basis.normalization import normalized_shell_coefficients


def _shell_data(topology, parameters):
    """Batch equal shell shapes, then restore the static libcint shell order."""
    groups = {}
    for i, key in enumerate(zip(topology.angular_momenta, topology.primitive_counts,
                                topology.contraction_counts)):
        groups.setdefault(key, []).append(i)
    chunks = []
    offsets = [None] * len(parameters.exponents)
    start = 0
    for (l, nprim, nctr), indices in groups.items():
        alpha = jnp.stack([parameters.exponents[i] for i in indices])
        raw = jnp.stack([parameters.coefficients[i] for i in indices])
        normalized = jax.vmap(normalized_shell_coefficients, in_axes=(None, 0, 0))(l, alpha, raw)
        chunks.append(jnp.concatenate((alpha[:, None, :], normalized.swapaxes(1, 2)), axis=1).ravel())
        width = nprim*(1+nctr)
        for i in indices:
            offsets[i] = np.arange(start, start+width, dtype=np.int32)
            start += width
    return jnp.concatenate(chunks)[np.concatenate(offsets)]


@partial(jax.jit, static_argnums=0)
def _normalized_data(topology, parameters, origin):
    return _environment(parameters, (_shell_data(topology, parameters),), origin)


def pack(plan, parameters, *, origin=None):
    """Pack libcint ATM/BAS/ENV without freezing dynamic numerical values.

    Nuclear atoms and zero-charge basis-center atoms are separate. This
    permits floating centers without spuriously moving nuclear potentials.
    """
    check_parameter_shapes(plan.topology, parameters)
    return plan.atm, plan.bas, _normalized_data(plan.topology, parameters, origin)


def _environment(parameters, shells, origin):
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
    return jnp.concatenate((env, parameters.nuclear_coords.ravel(), parameters.centers.ravel(),
                            *shells), dtype=jnp.float64)


def pack_environment(plan, parameters, coefficients, *, origin=None):
    check_parameter_shapes(plan.topology, parameters)
    shells = (v for a, c in zip(parameters.exponents, coefficients) for v in (a, c.T.ravel()))
    return plan.atm, plan.bas, _environment(parameters, shells, origin)


@partial(jax.jit, static_argnums=0)
def _separated_data(topology, parameters):
    """Split normalized orbital data in one program, with an independent ENV."""
    packed = _shell_data(topology, parameters)
    offset = 0
    alpha, coeff = [], []
    for n, k in zip(topology.primitive_counts, topology.contraction_counts):
        alpha.extend(range(offset, offset+n))
        coeff.extend(range(offset+n, offset+n*(k+1)))
        offset += n*(k+1)
    # A live scatter into packed could retain a spurious ENV tangent. The
    # placeholders must be constant even for nested basis/geometry AD.
    static = np.zeros(offset, dtype=np.float64)
    static[alpha] = 1.
    env = _environment(parameters, (jnp.asarray(static),), None)
    # Gathering exponents from the packed table would introduce a structural
    # dependence on coefficients under transposition, even for a zero tangent.
    return env, packed[np.asarray(coeff, np.int32)], jnp.concatenate(parameters.exponents)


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
        return plan.atm, plan.bas, *_separated_data(plan.topology, parameters)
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
