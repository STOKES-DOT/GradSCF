"""Shared attachment policy for molecular GW self-consistency response."""
from functools import partial

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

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


@custom_vmap
def _first_failure(valid, details):
    return valid, details


@_first_failure.def_vmap
def _first_failure_vmap(size, mapped, valid, details):
    # A batched cond runs both branches. Reduce to one scalar predicate
    # and one consistent diagnostic record before dispatching the callback.
    # Re-enter the rule to cover nested trajectory and spin batches.
    if size:
        index = jnp.argmin(valid) if mapped[0] else 0
        pick = lambda x: x[index]
    else:
        pick = lambda x: jnp.zeros(x.shape[1:], x.dtype)
    record = jax.tree.map(lambda x, batched: pick(x) if batched else x, details, mapped[1])
    result = _first_failure(jnp.all(valid) if size else jnp.asarray(True), record)
    return result, jax.tree.map(lambda _: False, result)


def _on_failure(valid, fail, *args, **kwargs):
    """Keep diagnostic payloads off the physical AD path and the all-valid host path."""
    valid, (args, kwargs) = _first_failure(*jax.tree.map(
        jax.lax.stop_gradient, (valid, (args, kwargs))))
    jax.lax.cond(valid, lambda: None, lambda: jax.debug.callback(fail, *args, **kwargs))


@partial(jax.jit, static_argnames=("method",))
def require_valid(valid, residual, method):
    # These are failure certificates, not physical observables. A live
    # callback payload can retain the eager-seed loop in reverse-mode AD
    # despite attaching the final root through its implicit rule.
    def fail(value):
        raise ArithmeticError(f'{method} outer solve failed convergence/response validity (residual {float(value):.3e}).')
    _on_failure(valid, fail, residual)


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
