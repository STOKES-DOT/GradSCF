"""Piecewise W models on the physical, near-real transfer line.

Each local approximation is rational. A smooth blend in the real frequency
connects neighboring windows. The combined function is intended for CD
transfers on a line, without assuming a holomorphic blend off that line.
"""
from math import prod
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Local(NamedTuple):
    models: object
    lower: jax.Array
    upper: jax.Array


def window_size(n_real, pieces):
    """Number of near-real samples per segment, including both overlap nodes."""
    if not isinstance(pieces, Integral) or isinstance(pieces, bool) or pieces < 1:
        raise ValueError("WAC pieces must be a positive integer")
    if pieces == 1:
        return n_real
    if n_real < 2*pieces:
        raise ValueError("Local WAC requires at least two near-real samples per piece")
    return min(n_real-1, (n_real+pieces-1)//pieces+2)


def fit(grid, values, n_imag, pieces, fit_fn):
    """Fit contiguous near-real windows with a shared imaginary prefix."""
    grid, values = jnp.asarray(grid), jnp.asarray(values)
    if (grid.ndim != 1 or not values.ndim or values.shape[-1] != grid.size
            or not 0 <= n_imag <= grid.size):
        raise ValueError("WAC expected reference nodes (M,) and values (..., M)")
    leading = values.shape[:-1]
    n = grid.size-n_imag
    width = window_size(n, pieces)
    # Refinement appends extra anchors in order of estimated error. Keep
    # the live node coordinates, including the two edges of each overlap.
    order = n_imag+jnp.argsort(grid[n_imag:].real)
    cuts = jnp.arange(1, pieces)*n//pieces
    starts = jnp.clip(jnp.r_[0, cuts-1], 0, n-width)

    def one(start):
        real = jax.lax.dynamic_slice_in_dim(order, start, width)
        ids = jnp.concatenate((jnp.arange(n_imag), real))
        return fit_fn(grid[ids], values[..., ids])

    windows = jax.lax.map(jax.checkpoint(one), starts)
    models = jax.tree.map(lambda a: jnp.moveaxis(a, 0, len(leading)), windows)

    def edge(i):
        return jnp.broadcast_to(grid[order[i]].real, (*leading, pieces-1))

    return Local(models, edge(cuts-1), edge(cuts))


def _query(model, z, query_fn):
    """Evaluate one window per lane, or the adjacent pair in a narrow overlap."""
    windows, lower, upper = model
    leading = lower.shape[:-1]
    pieces = lower.shape[-1]+1
    z = jnp.asarray(z)
    finite = jnp.isfinite(z)
    z = jnp.where(finite, z, 0.)
    freq = abs(z.real)
    lane = jnp.arange(prod(leading)).reshape(leading)
    left = jnp.sum(freq[..., None] >= upper, axis=-1)

    def evaluate(index):
        # A single gather addresses a (lane, window) pair even if the query
        # adds a frequency batch. No (query, lane, window, sample) broadcast.
        offsets = lane*pieces+index
        def pick(a):
            return a.reshape((-1, *a.shape[len(leading)+1:]))[offsets]
        return query_fn(jax.tree.map(pick, windows), z)

    value, ok = evaluate(left)
    if pieces > 1:
        bound = lane*(pieces-1)+jnp.minimum(left, pieces-2)
        lo, hi = lower.ravel()[bound], upper.ravel()[bound]
        inside = (freq > lo) & (freq < hi)

        def blend():
            other, other_ok = evaluate(left+inside)
            t = jnp.where(inside, freq-lo, 0.)/jnp.where(inside, hi-lo, 1.)
            # Quintic smoothstep has zero slope and curvature at both edges.
            alpha = t**3*(10.+t*(6.*t-15.))
            return value+alpha*(other-value), ok & other_ok

        value, ok = jax.lax.cond(jnp.any(inside), blend, lambda: (value, ok))
        ok &= jnp.all(upper > lower, axis=-1)
    ok = ok & finite & jnp.isfinite(value)
    return jnp.where(ok, value, 0.), ok
