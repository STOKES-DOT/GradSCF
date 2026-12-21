"""Call-local spectral preconditioning during a moving-W evGW trajectory.

Only the numerical inverse can lag the accepted iterate. The physical RI
operator, its response and the final residual always use the current gaps.
"""
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import array_device
from . import _ri_panel as ri


class _Frame(NamedTuple):
    gaps: jax.Array
    omega: jax.Array
    projection: jax.Array


def prepare_recycler(data, nocc, eta):
    """Return a trial evaluator when both the pending and old frames fit."""
    spin = isinstance(nocc, tuple)
    vertices = data["vertices"] if spin else (data["vertices"],)
    q, n, _ = vertices[0]["b_mp"].shape
    t = sum(v["b_ov"].shape[1]*v["b_ov"].shape[2] for v in vertices)
    plan = data["plan"]
    # During a rebuild the accepted frame must survive a rejected step.
    charged = replace(plan, resident_bytes=plan.resident_bytes+8*t*(q+2))
    if not ri.spectral_fits(charged, q, t, n*n*len(vertices), array_device(vertices[0]["b_mp"])):
        return None

    def recycle(energy, previous=None):
        levels = energy.reshape(len(vertices), n)
        channels = tuple((x, v["b_ov"], 1. if spin else 2.)
                         for x, v in zip(levels, vertices))
        b, gaps, mult = ri.pack_channels(channels)
        zero = jnp.zeros((), gaps.dtype)

        def rebuild():
            poles = ri.spectral_modes(b, gaps, mult)
            return _Frame(jax.lax.stop_gradient(gaps), *poles), zero

        if previous is None:
            frame, shift = rebuild()
        else:
            # Compare to the factorized gaps, not to the last trial.
            # A nearly rigid shift c of all gaps translates the resonant
            # inverse to w-c. The smooth antiresonant term is still refined.
            delta = jax.lax.stop_gradient(gaps)-previous.gaps
            center = .5*(jnp.max(delta)+jnp.min(delta))
            center = jnp.where(jnp.max(abs(delta)) <= .1*eta, zero, center)
            reuse = (abs(center) <= eta) & (jnp.max(abs(delta-center)) <= .1*eta)
            frame, shift = jax.lax.cond(reuse, lambda: (previous, center), rebuild)
        inverse = frame.omega, frame.projection, shift
        return ri.RIPanel(b, gaps, mult, jnp.asarray(eta), inverse), frame

    return recycle
