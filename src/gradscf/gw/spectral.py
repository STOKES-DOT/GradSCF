"""Central spectral measure of a real diagonal GW arrowhead.

Here base = epsilon + delta_v, bath = epsilon_m ± Omega_s and vertices
are the signed real couplings including the 1/sqrt(2 Omega_s) factor.
For complex z every denominator sees the same z. This diagnostic does
not implement the asymmetric broadening of contour deformation.

References
----------
Golub and Meurant, Matrices, moments and quadrature, Secs. 3–4,
https://www.gerard-meurant.fr/mmq_1993.pdf (Gauss–Lanczos relation).
Monino and Loos, doi:10.1063/5.0089317 (diagonal GW pole model).
Scott, Backhouse and Booth, doi:10.1063/5.0143291 (moment GW context).
Here the projection targets one diagonal propagator, with no RPA or
self-energy moment approximation upstream.
"""
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import DEFAULT_MAX_MEMORY_MB, array_device, workspace_bytes


def _inputs(base, bath, vertices):
    if not jax.config.x64_enabled:
        raise ValueError("Spectral diagnostics require JAX float64")
    if any(jnp.iscomplexobj(v) for v in (base, bath, vertices)):
        raise ValueError("The GW arrowhead must have real entries")
    a, d, v = (jnp.asarray(x, jnp.float64) for x in (base, bath, vertices))
    if a.ndim or d.ndim != 1 or d.shape != v.shape:
        raise ValueError("Expected a scalar base and matching (nbath,) bath and vertex shapes")
    return a, d, v


def _action(a, d, v, x):
    return jnp.append(a*x[0]+v@x[1:], d*x[1:]+v*x[0])


def _frequencies(z):
    z = jnp.asarray(z, dtype=jnp.complex128)
    # Avoid evaluating 0/0 for a dark state exactly on a real pole.
    return jnp.where(jnp.isfinite(z) & (z.imag != 0.), z, jnp.nan+1j*jnp.nan)


def spectral_propagator(base, bath, vertices, z):
    """Exact scalar or grid G(z) in inverse Ha. Real-axis samples yield NaN.

    Use z=omega+1j*eta with positive eta for the retarded diagnostic.
    Leading orbital batches may be applied with vmap.
    """
    a, d, v = _inputs(base, bath, vertices)
    z = _frequencies(z)
    if not z.size:
        return z
    def sample(w):
        return 1/(w-a-jnp.sum(v**2/(w-d)))
    if not z.ndim:
        return sample(z)
    return jax.lax.map(sample, z.ravel(), batch_size=min(64, z.size)).reshape(z.shape)


def projected_weight(static, bath, vertices, center, width, *, count=None):
    """Normalized Lorentzian-window mass of a real block arrowhead.

    For H = [[static, V.T], [V, diag(bath)]], return the central trace
    of width² / ((H-center)² + width²), divided by its dimension. Use a
    Schur solve in that block only. For a padded block, the first count
    columns are physical and the others must be decoupled.
    """
    size = static.shape[0]
    count = size if count is None else count
    z = center + 1j*width
    eye = jnp.eye(size, dtype=static.dtype)
    sigma = vertices.T @ (vertices/(z-bath)[:, None])
    green = jnp.linalg.solve(z*eye-static-sigma, eye)
    trace = jnp.sum(jnp.where(jnp.arange(size) < count, jnp.diag(green).imag, 0.))
    return -width*trace/count


def _moments(apply, size, order, center, scale):
    if isinstance(order, bool) or not isinstance(order, Integral) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    if jnp.ndim(center) or jnp.ndim(scale) or jnp.iscomplexobj(center) or jnp.iscomplexobj(scale):
        raise ValueError("center and scale must be real scalars")
    norm = jnp.where(jnp.isfinite(scale) & (scale > 0), scale, jnp.nan)
    def step(x, _):
        y = (apply(x)-center*x)/norm
        return y, y[0]
    first = jnp.zeros((size,), jnp.float64).at[0].set(1.)
    _, moments = jax.lax.scan(step, first, None, length=order)
    return jnp.append(first[0], moments)


def spectral_moments(base, bath, vertices, order, *, center=0., scale=1.):
    """Return e0ᵀ[(H-center I)/scale]^k e0, k=0,...,order, in linear storage.

    Positive scale and center have the same units as base. Shift and scale
    wide spectra before requesting high powers. The default yields raw moments.
    """
    a, d, v = _inputs(base, bath, vertices)
    return _moments(lambda x: _action(a, d, v, x), d.size+1, order, center, scale)


class ReducedPropagator(NamedTuple):
    """Lanczos Jacobi coefficients, active rank and final recurrence norm.

    Rows beyond rank are disconnected. The stopped tail_norm in Ha measures
    the last Krylov residual, not a pointwise error estimate near a pole.
    """
    diagonal: jax.Array
    off_diagonal: jax.Array
    rank: jax.Array
    tail_norm: jax.Array

    def evaluate(self, z):
        """Evaluate the continued fraction off the real axis."""
        z = _frequencies(z)
        def step(tail, pair):
            a, b = pair
            return b**2/(z-a-tail), None
        tail, _ = jax.lax.scan(step, jnp.zeros_like(z),
                               (self.diagonal[1:], self.off_diagonal), reverse=True)
        return 1/(z-self.diagonal[0]-tail)

    def moments(self, order, *, center=0., scale=1.):
        """Power moments of the projected tridiagonal matrix."""
        def apply(x):
            b = self.off_diagonal
            return (self.diagonal*x + jnp.append(0., b*x[:-1])
                    + jnp.append(b*x[1:], 0.))
        return _moments(apply, self.diagonal.size, order, center, scale)


def reduce_propagator(base, bath, vertices, *, steps=16, max_memory=DEFAULT_MAX_MEMORY_MB):
    """Project one real GW arrowhead with two-pass reorthogonalized Lanczos.

    In exact arithmetic k Lanczos vectors match moments through degree 2k-1.
    Exact breakdown spans the whole central spectral measure, including for
    repeated and dark poles. Near numerical breakdown inspect tail_norm and
    validate against spectral_propagator. JVP/VJP assume fixed numerical rank.
    Storage for the primal basis is O(steps * nbath), with no dense H.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("steps must be a positive integer")
    a, d, v = _inputs(base, bath, vertices)
    n = d.size+1
    k = min(steps, n)
    if 8*((3*k+12)*n + 16*k) > workspace_bytes(max_memory, device=array_device(a, d, v)):
        raise ValueError("Lanczos basis and workspace exceed max_memory")
    eps = jnp.finfo(a.dtype).eps

    def advance(state, i):
        basis, q, rank, tail = state
        basis = basis.at[i].set(q)
        hq = _action(a, d, v, q)
        alpha = q@hq
        r = hq-alpha*q
        # Later basis rows are zero, so both projections have static shapes.
        for _ in range(2):
            r = r-basis.T@(basis@r)
        squared = r@r
        beta = jnp.where(squared > 0, jnp.sqrt(jnp.where(squared > 0, squared, 1.)), 0.)
        active = i < rank
        independent = active & (beta > 64*eps*jnp.linalg.norm(hq))
        q = jnp.where(independent, r/jnp.where(independent, beta, 1.), 0.)
        rank = rank + independent.astype(rank.dtype)
        return (basis, q, rank, jnp.where(active, beta, tail)), (alpha, jnp.where(independent, beta, 0.))

    first = jnp.zeros(n, a.dtype).at[0].set(1.)
    start = (jnp.zeros((k, n), a.dtype), first, jnp.int32(1), jnp.zeros_like(a))
    (_, _, rank, tail), (diagonal, beta) = jax.lax.scan(advance, start, jnp.arange(k))
    return ReducedPropagator(diagonal, beta[:-1], jnp.minimum(rank, k), jax.lax.stop_gradient(tail))


__all__ = ["ReducedPropagator", "reduce_propagator", "spectral_moments", "spectral_propagator"]
