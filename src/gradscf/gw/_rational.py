"""Batched Thiele interpolation in z² for molecular CD-WAC.

The reciprocal differences follow Panadés-Barrueta and Golze, JCTC 2023,
Eqs. 28–31 (doi:10.1021/acs.jctc.3c00555). Each lane chooses its own
pivots. JAX differentiates the selected nodes and samples with a fixed
discrete pivot sequence. Numerical validity alone cannot certify a fit
between the nodes. The caller should check independent CD transfers.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Rational(NamedTuple):
    abscissa: jax.Array
    coefficients: jax.Array
    reliable: jax.Array


def _advance(state, t):
    """Two adjacent convergents with a common scale, including at inner poles."""
    n0, d0, n1, d1 = state
    n, d = n1+t*n0, d1+t*d0
    # Normalize against the local denominator terms. An absolute floor of
    # one would make regular high-order denominators look like poles.
    scale = jnp.maximum(abs(d1), abs(t*d0))
    # Zero tails must preserve the last relative cancellation indicator.
    scale = jax.lax.stop_gradient(jnp.where((t != 0.) & (scale > 0.), scale, 1.))
    return n1/scale, d1/scale, n/scale, d/scale


def _initial(value):
    one = jnp.ones_like(value)
    return jnp.zeros_like(value), one, value, one


def _pick(values, index):
    return jnp.take_along_axis(values, index[..., None], axis=-1)[..., 0]


def _squares(z):
    # Guard before squaring so a discarded lane cannot send 0 * NaN through
    # the transpose of z -> z². Leave room for the difference of two nodes.
    ok = jnp.isfinite(z) & (abs(z) < .5*jnp.sqrt(jnp.finfo(z.dtype).max))
    return jnp.where(ok, z, 0.)**2, ok


def fit(nodes, values):
    """Interpolate values[..., j] at shared, unsquared frequencies nodes[j].

    Incremental convergents give O(M²) work and O(M) forward workspace per
    lane for M samples. A zero tail terminates lanes at their numerical rank.
    """
    z, y = jnp.asarray(nodes), jnp.asarray(values)
    if z.ndim != 1 or not z.size or not y.ndim or y.shape[-1] != z.size:
        raise ValueError("Expected nonempty nodes (M,) and samples (..., M)")
    dtype = jnp.result_type(z, y, 1j)
    eps = jnp.finfo(dtype).eps
    x, safe = _squares(z.astype(dtype))
    finite = jnp.all(safe) & jnp.all(jnp.isfinite(y), axis=-1)
    y = jnp.where(finite[..., None], y.astype(dtype), 0.)
    first = jnp.argmax(abs(y), axis=-1)
    a = _pick(y, first)
    u = x[first]
    if z.size == 1:
        return Rational(u[..., None], a[..., None], finite)
    tol = jnp.maximum(512*eps*abs(a), jnp.finfo(dtype).tiny)[..., None]
    initial = _initial(jnp.broadcast_to(a[..., None], y.shape))
    unused = jnp.arange(z.size) != first[..., None]

    def step(carry, _):
        state, g, remaining, node, coeff = carry
        delta = x-node[..., None]
        distinct = abs(delta) > 64*eps*jnp.maximum(abs(x), abs(node[..., None]))
        den = g*delta
        eligible = remaining & distinct & (abs(den) > jnp.finfo(dtype).tiny)
        diff = (coeff[..., None]-g)/jnp.where(eligible, den, 1.)
        eligible &= jnp.isfinite(diff) & (abs(diff) > 0.)
        num, denom = state[-2:]
        # Prioritize the worst unresolved sample. Discard a pivot if the
        # reciprocal difference would divide by zero or repeat a node.
        error = abs(num-y*denom)/jnp.maximum(abs(denom), eps)
        live = eligible & (error > tol)
        index = jnp.argmax(jnp.where(live, error, -1.), axis=-1)
        active = jnp.any(live, axis=-1)
        a = jnp.where(active, _pick(diff, index), 0.)
        u = x[index]
        state = _advance(state, a[..., None]*delta)
        remaining = eligible & active[..., None] & (jnp.arange(z.size) != index[..., None])
        return (state, jnp.where(remaining, diff, 0.), remaining, u, a), (u, a)

    final, (points, coeffs) = jax.lax.scan(
        jax.checkpoint(step), (initial, y, unused, u, a), None, length=z.size-1)
    num, denom = final[0][-2:]
    ok = (abs(denom) > jnp.sqrt(eps)) & (abs(num-y*denom) <= 256*tol*abs(denom))

    def prepend(head, tail):
        return jnp.concatenate((head[..., None], jnp.moveaxis(tail, 0, -1)), axis=-1)

    return Rational(prepend(u, points), prepend(a, coeffs), finite & jnp.all(ok, axis=-1))


def _query(model, z):
    z, a = jnp.broadcast_arrays(jnp.asarray(z), model.coefficients[..., 0])
    x, finite = _squares(z.astype(a.dtype))

    def step(state, pair):
        u, coeff = pair
        return _advance(state, coeff*(x-u)), None

    pairs = (jnp.moveaxis(model.abscissa[..., :-1], -1, 0),
             jnp.moveaxis(model.coefficients[..., 1:], -1, 0))
    state, _ = jax.lax.scan(step, _initial(a), pairs)
    n, d = state[-2:]
    ok = (model.reliable & finite & jnp.isfinite(n) & jnp.isfinite(d)
          & (abs(d) > jnp.sqrt(jnp.finfo(a.dtype).eps)))
    return jnp.where(ok, n, 0.)/jnp.where(ok, d, 1.), ok


def evaluate(model, z):
    """Evaluate at broadcastable unsquared z. Check valid before use."""
    return _query(model, z)[0]


def valid(model, z):
    """Reject unresolved samples, nonfinite values and near-singular denominators."""
    return _query(model, z)[1]


def value_and_slope(model, z):
    """Value and complex frequency derivative, with model parameters fixed."""
    z = jnp.asarray(z, dtype=model.coefficients.dtype)
    return jax.jvp(lambda w: evaluate(model, w), (z,), (jnp.ones_like(z),))
