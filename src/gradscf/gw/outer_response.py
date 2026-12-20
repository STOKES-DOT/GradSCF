"""Shared attachment policy for molecular GW self-consistency response."""
from functools import partial

import jax
import jax.numpy as jnp

from ..solvers import LinearSolverConfig


def require_real(*inputs):
    if any(jnp.iscomplexobj(x) for x in jax.tree.leaves(inputs)):
        raise NotImplementedError('Molecular GW outer response requires real inputs.')


def linear_config(config):
    if config.mode != 'implicit':
        raise ValueError("GW outer differentiation requires mode='implicit'.")
    if not config.require_converged or config.regularization != 0:
        raise ValueError('GW outer response requires converged states and zero regularization.')
    return LinearSolverConfig(rtol=config.tolerance, maxiter=config.max_iter,
                              restart=20 if config.restart is None else config.restart)


@partial(jax.jit, static_argnames=("method",))
def require_valid(valid, residual, method):
    # These are failure certificates, not physical observables. A live
    # callback payload can retain the eager-seed loop in reverse-mode AD
    # despite attaching the final root through its implicit rule.
    valid = jax.lax.stop_gradient(jnp.asarray(valid))
    residual = jax.lax.stop_gradient(jnp.asarray(residual))
    def fail(value):
        raise ArithmeticError(f'{method} outer solve failed convergence/response validity (residual {float(value):.3e}).')
    jax.lax.cond(valid, lambda: None, lambda: jax.debug.callback(fail, residual))


def occupation_gap(energy, nocc):
    """Minimum spin-preserving gap, including flattened trial spectra."""
    counts = jnp.asarray(nocc).reshape(-1, 1)
    levels = energy.reshape(counts.size, -1) if isinstance(nocc, tuple) else energy
    occ = jnp.arange(levels.shape[-1]) < counts
    homo = jnp.max(jnp.where(occ, levels, -jnp.inf), axis=-1)
    lumo = jnp.min(jnp.where(occ, jnp.inf, levels), axis=-1)
    return jnp.where(jnp.all(jnp.isfinite(levels)), jnp.min(lumo-homo), jnp.nan)


def require_occupation_gap(energy, nocc, method):
    """Validate fixed occupied/virtual labels without ordering each sector.

    A zero-temperature molecular G/W spectrum needs a positive gap between
    every occupied and virtual level. Degeneracy within either sector is
    permitted. Empty/full individual spin sectors have no gap condition.
    """
    energy = jnp.asarray(energy)
    if isinstance(nocc, tuple):
        if energy.ndim != 2 or len(nocc) != energy.shape[0]:
            raise ValueError('Spin occupations must match the stacked spectra.')
    counts = nocc if isinstance(nocc, tuple) else (nocc,)
    if any(not 0 <= n <= energy.shape[-1] for n in counts):
        raise ValueError('Occupation count must lie between zero and nmo.')
    gap = occupation_gap(energy, nocc)
    require_valid(gap > 0, gap, f'{method} occupation gap')
