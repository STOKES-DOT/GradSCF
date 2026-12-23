"""Polar transport of real electronic frames."""
from math import isfinite
from numbers import Integral
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array


class PolarOverlap(NamedTuple):
    rotation: Array
    minimum: Array
    valid: Array


def _matrix(overlap, threshold):
    x = jnp.asarray(overlap)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not x.size or jnp.iscomplexobj(x):
        raise ValueError("Expected a nonempty square real state overlap")
    if not isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("min_overlap must be in (0,1]")
    finite = jnp.all(jnp.isfinite(x))
    return jnp.where(finite, x, jnp.eye(x.shape[0], dtype=jnp.result_type(x, 1.))), finite


@jax.custom_jvp
def _polar(x):
    u, s, vt = jnp.linalg.svd(x, full_matrices=False)
    return u@vt, s[-1]


@_polar.defjvp
def _polar_jvp(primals, tangents):
    # The polar factor stays smooth even for repeated positive singular
    # values. The minimum singular value is a diagnostic only.
    u, s, vt = jnp.linalg.svd(primals[0], full_matrices=False)
    a = u.T @ tangents[0] @ vt.T
    dx = u @ ((a-a.T)/(s[:, None]+s)) @ vt
    return (u@vt, s[-1]), (dx, jnp.zeros_like(s[-1]))


def polar_overlap(overlap, *, min_overlap=.5):
    """Nearest orthogonal signed overlap, mapping new coefficients to old.

    Reflections and permutations are physical changes of frame. A singular
    or insufficiently overlapping window invalidates the transport.
    """
    x, finite = _matrix(overlap, min_overlap)
    rotation, minimum = _polar(x)
    valid = finite & (minimum >= min_overlap)
    return PolarOverlap(jnp.where(valid, rotation, jnp.nan),
                        jnp.where(finite, minimum, jnp.nan), valid)


class StateMatch(NamedTuple):
    rotation: Array
    permutation: Array
    minimum: Array
    valid: Array


def _assignment(cost):
    """JAX shortest augmenting paths. Slot n is the unmatched column."""
    n = len(cost)
    cols = jnp.arange(n)
    zero = jnp.zeros(n, dtype=cost.dtype)

    def augment(row, state):
        u, v, match = state
        match = match.at[n].set(row)

        def search(step):
            j, u, v, slack, parent, used = step
            used = used.at[j].set(True)
            i = match[j]
            price = cost[i] - u[i] - v
            improve = (~used[:n]) & (price < slack)
            parent = jnp.where(improve, j, parent)
            slack = jnp.where(improve, price, slack)
            scores = jnp.where(used[:n], jnp.inf, slack)
            j = jnp.argmin(scores)
            delta = scores[j]
            u = u.at[match].add(used * delta)
            v -= used[:n]*delta
            return j, u, v, slack-delta, parent, used

        seed = (jnp.asarray(n), u, v, zero+jnp.inf, cols, jnp.zeros(n+1, dtype=bool))
        j, u, v, _, parent, _ = jax.lax.while_loop(lambda t: match[t[0]] != n, search, seed)

        def link(pair):
            j, match = pair
            return parent[j], match.at[j].set(match[parent[j]])

        _, match = jax.lax.while_loop(lambda t: t[0] != n, link, (j, match))
        return u, v, match

    start = (zero, zero, jnp.full(n+1, n))
    _, _, match = jax.lax.fori_loop(0, n, augment, start)
    return jnp.argsort(match[:n])


def track(overlap, *, clusters=(), min_overlap=.5, margin=1.e-8):
    """Match old rows to new columns and align the new frame by rotation.T.

    Maximize total absolute overlap. For each explicitly declared block of
    zero-based old indices, match by projection length onto its full span,
    then align by a block polar factor. The permutation inside a cluster is
    arbitrary. Low singular values or comparable out-of-block matches fail.
    This discrete diagnostic never changes energy order in propagation.
    """
    x, finite = _matrix(overlap, min_overlap)
    if not isfinite(margin) or margin < 0.:
        raise ValueError("Need a finite nonnegative margin")
    n = len(x)
    groups = [tuple(g) for g in clusters]
    ids = [i for group in groups for i in group]
    if (len(set(ids)) != len(ids) or any(len(g) < 2 for g in groups)
            or any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < n for i in ids)):
        raise ValueError("Clusters must contain disjoint valid state indices")
    scores = jnp.abs(x)
    together = jnp.eye(n, dtype=bool)
    for group in groups:
        idx = jnp.array(group)
        scores = scores.at[idx].set(jnp.linalg.norm(x[idx], axis=0))
        together = together.at[jnp.ix_(idx, idx)].set(True)
    order = _assignment(-jax.lax.stop_gradient(scores))
    matched = x[:, order]
    rotation = jnp.diag(jnp.sign(jnp.diag(matched)))
    strength = abs(jnp.diag(matched))
    for group in groups:
        idx = jnp.array(group)
        block = jnp.ix_(idx, idx)
        overlap = polar_overlap(matched[block], min_overlap=min_overlap)
        rotation = rotation.at[block].set(overlap.rotation)
        strength = strength.at[idx].set(overlap.minimum)
    rivals = jnp.where(together, 0., scores[:, order])
    strongest = jnp.maximum(rivals.max(axis=0), rivals.max(axis=1))
    # Good individual assignments do not imply full subspace coverage.
    minimum = jnp.minimum(jnp.min(strength), jnp.linalg.svd(x, compute_uv=False)[-1])
    valid = finite & (minimum >= min_overlap) & jnp.all(strength > strongest+margin)
    return StateMatch(jnp.where(valid, rotation[:, jnp.argsort(order)], jnp.nan),
                      order, jnp.where(finite, minimum, jnp.nan), valid)
