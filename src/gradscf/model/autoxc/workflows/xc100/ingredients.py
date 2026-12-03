"""Lazy fixed-reference fields for candidate-defined pointwise expressions."""
from types import SimpleNamespace

import jax.numpy as jnp

from gradscf.tools.features import _spin_tau
from .molecule import ORBITAL_FIELDS, _density_fields


def validate_pointwise_potential(candidate, fields, *, orbital_terms=()):
    """Check the candidate's reachable expressions before numerical evaluation."""
    if candidate.pair_operators:
        operators = ', '.join(sorted(candidate.pair_operators))
        raise ValueError(f'Operators outside the XC100 pointwise design space: {operators}')
    if candidate.kind != 'potential' or candidate.features - set(fields):
        raise ValueError('XC100 requires a local potential and declared physical inputs '
                         f'from {", ".join(sorted(fields))}')
    if {term.kind for term in candidate.orbital_terms} - set(orbital_terms):
        raise ValueError('Explicit orbital terms require the frozen_hybrid XC100 scoring mode')
    if len(candidate.energy_only_parameters) > 1:
        raise ValueError('Declare at most one PT2 coefficient exclusive to the energy score')
    if overlap := set(candidate.initial) & ORBITAL_FIELDS:
        raise ValueError(f'Parameters mask orbital features: {", ".join(sorted(overlap))}')


def features_for_candidate(case, names):
    """Return scalar fields from the same archived KS density matrix."""
    names = set(names)
    if not names <= case.fields:
        raise ValueError('Unknown density fields: ' + ', '.join(sorted(names - case.fields)))
    a = case.arrays
    if not hasattr(case, '_open_inputs'):
        physical = SimpleNamespace(rho=jnp.asarray(a['rho']), grad_rho=jnp.asarray(a['grad_rho']),
                                   laplacian_rho=jnp.asarray(a['laplacian_rho']),
                                   weights=jnp.asarray(a['grid_weights']))
        case._open_inputs = case.inputs(physical, case.fields - ORBITAL_FIELDS)
    if names & ORBITAL_FIELDS and 'tau' not in case._open_inputs:
        density = case.transform@case.target.density@case.transform.T
        tau = case.grid.map(lambda ao, derivative, *_: _spin_tau(derivative, density), deriv=1)
        orbital = _density_fields(jnp.asarray(a['rho']), jnp.asarray(a['grad_rho']), None,
                                  ORBITAL_FIELDS, case.floor, tau=tau)
        case._open_inputs.update({name: orbital[name] for name in ORBITAL_FIELDS})
    return {name: case._open_inputs[name] for name in names}
