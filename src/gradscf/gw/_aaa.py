"""Batched adaptive Antoulas–Anderson interpolation of W in z².

The greedy support selection and Loewner least-squares problem follow
Nakatsukasa, Sète and Trefethen, SIAM J. Sci. Comput. 40 (2018), §3,
doi:10.1137/16M1106122. AD is local to fixed supports and numerical rank.
"""
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._rational import _squares


class AAA(NamedTuple):
    abscissa: jax.Array
    values: jax.Array
    weights: jax.Array
    reliable: jax.Array


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _adjoint(a):
    return a.swapaxes(-1, -2).conj()


def _decompose(a):
    full = a
    # Thin QR preserves the right singular directions. Keeping the SVD
    # at most 32 by 32 enables batched Jacobi on CUDA for short fits.
    if a.shape[-2] > 32:
        a = jnp.linalg.qr(a, mode="reduced")[1]
    _, s, vh = jnp.linalg.svd(a, full_matrices=False)
    # An ambiguous minimum cannot define a stable derivative or support.
    gap = s[..., -2] - s[..., -1]
    good = gap > 128*jnp.finfo(s.dtype).eps*s[..., 0]
    v = vh[..., -1, :].conj()
    if full.shape[-2] > 32:
        # A small absolute error in the Jacobi SVD of R can dominate a
        # near-zero Loewner residual after division by a small denominator.
        # Refine the null direction against the original tall matrix.
        r = _mv(full, v)
        null = jnp.max(abs(r), axis=-1) <= 32*full.shape[-2]*jnp.finfo(s.dtype).eps
        comp = vh[..., :-1, :]
        sigma = s[..., :-1]
        denom = jnp.where(good[..., None] & (sigma > 0.), sigma, 1.)
        # Project using the normalized left vectors to avoid forming A†A.
        left = (full @ _adjoint(comp))/denom[..., None, :]
        update = _mv(_adjoint(comp), _mv(_adjoint(left), r)/denom)
        v = v-jnp.where((null & good)[..., None], update, 0.)
        v /= jnp.linalg.norm(v, axis=-1, keepdims=True)
    return jnp.where(good[..., None], v, 0.), s, vh


@jax.custom_jvp
def _right(a):
    return _decompose(a)[0]


@_right.defjvp
def _right_jvp(primals, tangents):
    """Differentiate only the smallest right singular direction.

    The arbitrary phase cancels between the two barycentric sums. Project
    the differential of A†A onto the complementary subspace, using only
    gaps to the selected singular value. Its value may itself be zero.
    """
    a, = primals
    da, = tangents
    v, s, vh = _decompose(a)
    df = _mv(_adjoint(da), _mv(a, v)) + _mv(_adjoint(a), _mv(da, v))
    gap = (s[..., :-1]-s[..., -1:])*(s[..., :-1]+s[..., -1:])
    complement = vh[..., :-1, :]
    coeff = _mv(complement, df)/jnp.where(gap > 0., gap, 1.)
    return v, -_mv(_adjoint(complement), coeff)


def _system(x, y, support):
    active = support >= 0
    ids = jnp.maximum(support, 0)
    u = x[ids]
    f = jnp.take_along_axis(y, ids, axis=-1)
    dist = x[:, None]-u[..., None, :]
    eps = jnp.finfo(y.dtype).eps
    scale = 64*eps*jnp.maximum(abs(x[:, None]), abs(u[..., None, :]))
    close = abs(dist) <= jnp.maximum(scale, jnp.sqrt(jnp.finfo(y.dtype).tiny))
    covered = close & active[..., None, :]
    free = ~jnp.any(covered, axis=-1)
    use = free[..., None] & active[..., None, :]
    cauchy = use/jnp.where(use, dist, 1.)
    differences = y[..., :, None]-f[..., None, :]
    matrix = differences*cauchy
    scale = jax.lax.stop_gradient(jnp.max(abs(matrix), axis=(-2, -1), keepdims=True))
    matrix = matrix/jnp.where(scale > 0., scale, 1.)
    # Keep a common shape for all lanes. Inactive columns have singular
    # values larger than the Frobenius norm of the active matrix.
    k = support.shape[-1]
    # Separate dummy singular values to avoid artificial degeneracy in HVPs.
    dummy = (1.+(x.size*k)**.5)*(1.+jnp.arange(k, dtype=y.real.dtype)/k)
    # The common tiny diagonal shifts the active Gram block by eps² I.
    # It preserves its eigenvectors and keeps QR differentiable at rank loss.
    padding = jnp.eye(k, dtype=y.dtype)*jnp.where(active, eps, dummy)[..., None, :]
    a = jnp.concatenate((matrix, padding), axis=-2)
    weights = jnp.where(active, _right(a), 0.)
    # A tiny barycentric denominator can magnify roundoff in fD-N even
    # when the scaled Loewner matrix has already reached a null direction.
    # Another support would then make the minimum singular vector ambiguous.
    residual = jnp.max(abs(_mv(matrix, weights)), axis=-1)
    resolved = residual <= 32*x.size*eps
    consistent = jnp.all(~covered | (abs(differences) <= 512*eps), axis=(-2, -1))
    ok = consistent & jnp.all(~active | (abs(weights) > 64*eps), axis=-1)
    return u, weights, ok, cauchy, free, f, resolved


def fit(nodes, values, degree):
    """Fit values[..., j] at unsquared nodes[j] with at most degree supports."""
    z, y = jnp.asarray(nodes), jnp.asarray(values)
    if z.ndim != 1 or not y.ndim or y.shape[-1] != z.size:
        raise ValueError("Expected nodes (M,) and samples (..., M)")
    if isinstance(degree, bool) or not isinstance(degree, Integral) or not 1 <= degree <= z.size//2:
        raise ValueError("AAA degree must be a positive integer at most half the sample count")
    dtype = jnp.result_type(z, y, 1j)
    x, safe = _squares(z.astype(dtype))
    good = jnp.all(safe) & jnp.all(jnp.isfinite(y), axis=-1)
    y = jnp.where(good[..., None], y.astype(dtype), 0.)
    scale = jax.lax.stop_gradient(jnp.max(abs(y), axis=-1, keepdims=True))
    normalized = y/jnp.where(scale > 0., scale, 1.)
    first = jnp.argmax(abs(normalized-normalized.mean(-1, keepdims=True)), axis=-1)
    support = jnp.full((*y.shape[:-1], degree), -1, first.dtype).at[..., 0].set(first)
    # One support produces a constant. Its residual gives the second
    # pivot directly, avoiding a trivial SVD on all lanes.
    tol = max(1.e-11, 512*jnp.finfo(dtype).eps)
    u = x[first][..., None]
    error = abs(normalized-jnp.take_along_axis(normalized, first[..., None], axis=-1))
    close = abs(x-u) <= 64*jnp.finfo(dtype).eps*jnp.maximum(abs(x), abs(u))
    good &= jnp.all(~close | (error <= tol), axis=-1)
    if degree == 1:
        return AAA(u, jnp.take_along_axis(y, support, -1), jnp.ones(support.shape, dtype), good)
    error = jnp.where(close, 0., error)
    second = jnp.where(jnp.max(error, axis=-1) > tol, jnp.argmax(error, axis=-1), -1)
    support = support.at[..., 1].set(second)

    # Earlier singular vectors affect only the discrete choice of samples.
    # Differentiate the final Loewner system once, without a tape of SVDs.
    sx, sy = jax.lax.stop_gradient((x, normalized))

    def select(i, indices):
        _, w, ok, c, free, f, resolved = _system(sx, sy, indices)
        den = _mv(c, w)
        num = _mv(c, w*f)
        error = abs(sy*den-num)/jnp.where(abs(den) > 0., abs(den), 1.)
        error = jnp.where(free, jnp.where(den == 0., jnp.inf, error), 0.)
        candidate = jnp.argmax(error, axis=-1)
        useful = ok & ~resolved & (jnp.max(error, axis=-1) > tol)
        return indices.at[..., i].set(jnp.where(useful, candidate, -1))

    support = jax.lax.fori_loop(2, degree, select, support)
    u, w, ok, *_ = _system(x, normalized, support)
    f = jnp.take_along_axis(y, jnp.maximum(support, 0), axis=-1)
    return AAA(u, f, w, good & ok)


def _query(model, z):
    """Evaluate unsquared z, including smooth derivatives at exact supports."""
    x, finite = _squares(jnp.asarray(z, dtype=model.weights.dtype))
    dist = x[..., None]-model.abscissa
    active = model.weights != 0.
    nearest = jnp.argmin(jnp.where(active, abs(dist), jnp.inf), axis=-1)
    pivot = jnp.arange(dist.shape[-1]) == nearest[..., None]
    # Multiply both sums by the distance to the nearest support. Its
    # contribution is analytic at zero and all other terms retain slopes.
    d = jnp.take_along_axis(dist, nearest[..., None], axis=-1)
    use = active & ~pivot
    terms = model.weights*jnp.where(pivot, 1., d/jnp.where(use, dist, 1.))
    den = jnp.sum(terms, axis=-1)
    num = jnp.sum(terms*model.values, axis=-1)
    valid = (finite & model.reliable & jnp.isfinite(den) & jnp.isfinite(num)
             & (abs(den) > jnp.sqrt(jnp.finfo(den.dtype).eps)*jnp.sum(abs(terms), axis=-1)))
    return jnp.where(valid, num, 0.)/jnp.where(valid, den, 1.), valid
