"""Off-diagonal CD-WAC for the two mode-A qsGW endpoints.

One shared set of complex reference matrices suffices for an orbital frame.
Each internal G level contributes a symmetric matrix of samples. Contract
both ordered vertices before interpolation and discard that level's table
before moving to the next one.
"""
from dataclasses import replace

import jax
import jax.numpy as jnp

from .._memory import workspace_bytes
from . import _wac


def _dense(plan):
    return plan.real_axis_config is None or plan.real_axis_config.method == "direct"


def reserve(plan, wac, q, n, device):
    """Account for the reference bank, one level's samples and a fit tile."""
    if wac is None or n == 2:
        return plan
    if wac.moment or wac.guarded:
        raise ValueError("WAC moment and per-transfer guards require diagonal molecular GW")
    m = wac.n_imag + wac.n_real + wac.refine
    bank = (3 if wac.refine else 2)*m*q*q if _dense(plan) else 0
    extra = 16*(bank + 4*m*n*n + 6*q*n) + _wac.fit_bytes(wac, n*n)
    workspace_bytes(plan.max_memory, device=device,
                    resident_bytes=plan.resident_bytes+plan.working_bytes+extra)
    return replace(plan, working_bytes=plan.working_bytes+extra)


def residue(factors, frequencies, weights, eta, plan, config, action, exact):
    """Return non-own residue rows. The caller handles all own terms exactly."""
    q, n, _ = factors.shape
    weights = weights.at[jnp.diag_indices(n)].set(0.)
    maximum = jnp.max(jnp.where(weights != 0., frequencies, 0.))
    nodes = _wac.nodes(config, maximum, eta)

    def references(grid):
        # action(w, B) adds i*eta to its argument internally.
        arguments = grid - 1j*eta
        if not _dense(plan):
            return arguments
        eye = jnp.eye(q, dtype=factors.dtype)
        return jax.lax.map(jax.checkpoint(lambda w: action(w, eye)), arguments)

    def samples(m, refs, *, diagonal=False):
        left, right = factors[:, :, m], factors[:, m, :]

        def project(ref):
            # GMRES works only on this level's RHS, without a dense bank.
            screened = ref @ right if _dense(plan) else action(ref, right)
            if diagonal:
                return jnp.sum(left*screened, axis=0)
            values = left.T @ screened
            return .5*(values+values.T)

        return jnp.moveaxis(jax.lax.map(jax.checkpoint(project), refs), 0, -1)

    refs = references(nodes)
    if config.refine:
        # Use diagonal elements to choose additional nodes shared by all
        # off-diagonal entries. This probe has only n² pairs.
        probe = jax.lax.map(jax.checkpoint(lambda m: samples(m, refs, diagonal=True)), jnp.arange(n))
        extra = _wac._extra_nodes(config, nodes, probe, _wac._upper(config, maximum),
                                  eta, jnp.where(weights != 0., frequencies, 0.).T)
        nodes = jnp.concatenate((nodes, extra))
        refs = jnp.concatenate((refs, references(extra)))

    # Fit only active rows. Every endpoint includes all external columns.
    width = min(n, max(1, config.batch_size // n))
    ntiles = (n+width-1)//width

    def level(m, matrix):
        freq = frequencies[:, m]
        active = weights[:, m] != 0.
        count = jnp.sum(active)
        groups = jnp.nonzero(active, size=width*ntiles)[0].reshape(ntiles, width)
        table = samples(m, refs)

        def tile(k, result):
            def accumulate():
                ids = groups[k]
                valid = k*width+jnp.arange(width) < count
                z = freq[ids] + 1j*eta
                model = _wac._fit(config, nodes, table[ids])
                fitted, ok = _wac._query(model, z[:, None])
                repair = ~ok.all(axis=1) | (freq[ids] == 0.)
                if config.max_frequency is not None:
                    repair |= freq[ids] > config.max_frequency

                repair &= valid

                def corrected():
                    def row(i):
                        return jax.lax.cond(repair[i], lambda: exact(ids[i], m),
                                            lambda: fitted[i].real)
                    return jax.lax.map(jax.checkpoint(row), jnp.arange(width))

                values = jax.lax.cond(jnp.any(repair), corrected, lambda: fitted.real)
                scale = jnp.where(valid, weights[ids, m], 0.)
                return result.at[ids].add(scale[:, None]*values)
            return jax.lax.cond(k*width < count, accumulate, lambda: result)

        return jax.lax.fori_loop(0, ntiles, jax.checkpoint(tile), matrix)

    return jax.lax.fori_loop(0, n, jax.checkpoint(level), jnp.zeros_like(weights))
