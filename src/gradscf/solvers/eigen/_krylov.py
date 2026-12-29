"""Numerical accelerators for symmetric spectral response equations."""

import jax
import jax.numpy as jnp

from .._gram import _gram
from ..linear._observation import adjoint_observer
from ..linear.block_gmres import block_gmres


def coarse_inverse(base, search, frame, dual, shift, metric=lambda v: v):
    """Symmetric two-level inverse from stored V, H V in the current gauge.

    S = Q V, Y = Q.T (H V - shift M S) with Q = I - frame dual.T.
    Q.T H frame vanishes at convergence. This approximation affects only
    preconditioning. Every residual is still certified with the live action.
    """
    if search is None:
        return base
    v, hv, active = jax.tree.map(jax.lax.stop_gradient, search)
    v, hv = (jnp.where(active, a, 0.) for a in (v, hv))
    s = v - frame @ _gram(dual, v)
    y = hv - shift * metric(s)
    y = y - dual @ _gram(frame, y)
    gram = _gram(s, y)
    eigenvalues, u = jnp.linalg.eigh((gram + gram.T) * .5)
    cutoff = jnp.sqrt(jnp.finfo(v.dtype).eps) * jnp.maximum(1., jnp.max(jnp.abs(eigenvalues)))
    keep = jnp.abs(eigenvalues) > cutoff
    inverse = jnp.where(keep, 1. / jnp.where(keep, eigenvalues, 1.), 0.)
    scaled = (s @ u * inverse) @ u.T

    def apply(r):
        # S C S.T + (I - S C Y.T) base (I - Y C S.T), C = (S.T Y)^+
        t = scaled.T @ r if r.ndim == 1 else _gram(scaled, r)
        b = base(r - y @ t)
        return s @ t + b - scaled @ (y.T @ b if b.ndim == 1 else _gram(y, b))

    return apply


def shifted_solve(operator, rhs, action, shifts, config, *, metric=None, gauges=None,
                  preconditioner=None, rotation=None, valid=True):
    """Share block trials for a symmetric pencil, differentiating the live operator.

    An optional small orthogonal rotation diagonalizes the right factor of a
    Sylvester equation. The numerical rotation is internal to the opaque solve.
    """
    observer = adjoint_observer()

    def solve(_, value, *, adjoint=False):
        rotated = value if rotation is None else value @ rotation
        x, norms, ok = block_gmres(
            action, rotated, shifts=shifts, metric=metric, gauges=gauges, config=config,
            preconditioner=preconditioner)
        if rotation is not None:
            x = x @ rotation.T
        passed = valid & jnp.all(ok)
        if adjoint and observer is not None:
            observer.record(config, config.method, value, jnp.linalg.norm(norms), passed)
        return jnp.where(passed, x, jnp.nan)

    return jax.lax.custom_linear_solve(
        operator, rhs, solve=solve, symmetric=True,
        transpose_solve=lambda op, b: solve(op, b, adjoint=True))
