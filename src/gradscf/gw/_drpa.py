"""Positive projected RI spectra for numerical QP prediction only.

The full physical CD operator and its derivatives never use these modes.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class ProjectedSpectrum(NamedTuple):
    omega: jax.Array
    amplitudes: jax.Array

    @property
    def projection(self):
        return self.amplitudes / jnp.sqrt(2*self.omega[:, None])


def projection_bytes(t, q, rank):
    """Conservative FP64 setup scratch, including thin QR and Ritz solve."""
    return 8*(4*t*q + 8*t*rank + 6*q*rank + 10*rank**2 + 8*t)


def _rational_blocks(x, count):
    """Greedy imaginary shifts for a positive diagonal tail, in Ha squared.

    The scalar interpolation remainder has zeros at both spectral edges
    and every previous shift. Maximize the resulting relative error proxy
    on the actual gaps. Residualized columns span the same space as the
    shifted inverses, with their endpoint components already subtracted.
    """
    lo, hi = jnp.min(x), jnp.max(x)
    score = ((x-lo)/(x+lo))*((hi-x)/(hi+x))
    remainder = ((x-lo)/x)*((hi-x)/hi)

    def step(state, _):
        score, remainder = state
        shift = jnp.min(jnp.where(score == jnp.max(score), x, jnp.inf))
        ratio = (x-shift)/(x+shift)
        row = remainder*(shift/(x+shift))
        scale = jnp.max(jnp.abs(row))
        return (score*ratio**2, remainder*ratio), (shift, row/jnp.where(scale > 0, scale, 1.))

    return jax.lax.scan(step, (score, remainder), None, length=count)[1]


def _basis(gap, vertex, rank):
    """Retain the static response range, or approximate its leading directions."""
    q, t = vertex.shape
    if rank >= q:
        # D = diag(gap**2). The span of D^-1 T.T also contains
        # (D + T.T T)^-1 T.T. Extra columns resolve the lowest bare gaps.
        # Disjoint supports allow a thin QR on the tail alone.
        # With two full blocks include the high-frequency moment too.
        blocks, nlow = divmod(rank, q)
        order = jnp.argsort(gap) if nlow else jnp.arange(t)
        tail = order[nlow:]
        x, v = gap[tail]**2, vertex[:, tail].T
        z = v/x[:, None]
        if blocks >= 2:
            z = jnp.concatenate((z, v), axis=1)
        if blocks >= 3:
            _, factors = _rational_blocks(x, blocks-2)
            columns = (factors.T[:, :, None]*v[:, None, :]).reshape(tail.size, -1)
            z = jnp.concatenate((z, columns), axis=1)
        return order, jnp.linalg.qr(z, mode="reduced")[0]

    # Subspace iteration on static pair polarizability, applied as two
    # rectangular GEMMs. The fixed sketch uses transition coordinates
    # so that auxiliary rotations cancel. Neither Gram matrix is formed.
    scaled = vertex / gap
    def apply(x):
        return scaled.T @ (scaled @ x)

    sketch = jax.random.normal(jax.random.key(0), (t, rank), dtype=gap.dtype)
    span = jnp.linalg.qr(apply(sketch), mode="reduced")[0]
    return jnp.arange(t), jnp.linalg.qr(apply(span)/gap[:, None], mode="reduced")[0]


def projected_spectrum(gap, vertex, rank):
    """Project diag(gap²) + T.T T without a transition-square allocation.

    vertex is the real auxiliary-by-transition T including sqrt(2*s*gap).
    Only the numerical search uses the Ritz poles and transition residues.
    """
    if not 0 < rank < gap.size:
        raise ValueError("Projected dRPA requires 0 < drpa_rank < transition count")
    gap, vertex = jax.lax.stop_gradient((gap, vertex))
    valid = jnp.all(jnp.isfinite(gap) & (gap > 0)) & jnp.all(jnp.isfinite(vertex))
    gap = jnp.where(valid, gap, 1.)
    vertex = jnp.where(valid, vertex, 0.)
    order, basis = _basis(gap, vertex, rank)
    return _ritz(gap, vertex, order, basis, valid)


def _ritz(gap, vertex, order, basis, valid, rhs=None):
    """Project onto explicit transition rows and an orthonormal tail."""
    nlow = gap.size-basis.shape[0]
    low, tail = order[:nlow], order[nlow:]
    compressed = vertex[:, tail] @ basis
    weighted = gap[tail, None]*basis
    h = weighted.T @ weighted
    if nlow:
        compressed = jnp.concatenate((vertex[:, low], compressed), axis=1)
        h = jnp.pad(h, ((nlow, 0), (nlow, 0)))
        idx = jnp.arange(nlow)
        h = h.at[idx, idx].set(gap[low]**2)
    values, modes = jnp.linalg.eigh(h + compressed.T @ compressed)
    ok = valid & jnp.all(jnp.isfinite(values) & (values > 0))
    omega = jnp.sqrt(jnp.where(ok, values, jnp.nan))
    source = compressed.T if rhs is None else compressed.T @ rhs
    return ProjectedSpectrum(omega, modes.T @ source)


def charge_factor(gap, vertex, shift):
    """Woodbury factor for (diag(gap²) + T.T T + shift I)^-1 T.T."""
    d = 1/(gap**2 + shift)
    return jnp.linalg.cholesky(jnp.eye(vertex.shape[0], dtype=vertex.dtype)
                               + (vertex*d) @ vertex.T)


def local_spectrum(gap, vertex, order, low, rhs, static, shifted, shift, extra=None):
    """Tangential interpolation for one external orbital's entire Green window.

    Only the tail of each direction needs QR. The retained canonical rows
    supply its other components. Return amplitudes contracted with this
    target, without materializing all auxiliary-space spectral residues.
    """
    from jax.scipy.linalg import cho_solve

    gap, vertex, rhs, static, shifted, shift = jax.lax.stop_gradient(
        (gap, vertex, rhs, static, shifted, shift))
    tail = order[low:]
    d, v = gap[tail, None]**2, vertex[:, tail].T
    def direction(factor, sigma):
        return (v @ cho_solve((factor, True), rhs))/(d+sigma)

    blocks = [direction(static, 0.), direction(shifted, shift), v @ rhs]
    if extra is not None:
        blocks.append(jax.lax.stop_gradient(extra)[tail])
    block = jnp.concatenate(blocks, axis=1)
    basis = jnp.linalg.qr(block, mode="reduced")[0]
    valid = jnp.all(jnp.isfinite(gap) & (gap > 0)) & jnp.all(jnp.isfinite(block))
    return _ritz(gap, vertex, order, basis, valid, rhs)
