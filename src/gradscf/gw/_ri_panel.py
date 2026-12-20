"""Shared auxiliary-space solves for real molecular retarded RI screening.

The dielectric is complex symmetric, so COCG uses the transpose bilinear
form. The real zero-frequency inverse is a numerical preconditioner only.
All decisions are made outside the differentiated linear equation.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve


class RIPanel(NamedTuple):
    vertices: jax.Array
    gaps: jax.Array
    spins: jax.Array
    eta: jax.Array
    inverse: jax.Array


def ri_resident(q, t):
    """Persistent bytes beyond the original real OV tensors, including packing."""
    return 8*(q*t + q*q + 2*t + 1)


def ri_workspace(q, t, width, nrhs=1):
    """Additional bytes including the frame, panel and a single LU repair."""
    return 8*(4*q*t + 24*q*q + width*nrhs*(72*q + 18*t))


def prepare_ri_panel(channels, eta, *, cholesky=None):
    """Pack all spin-conserving transitions and prepare the common static inverse.

    The optional factor is for the real zero-frequency *imaginary-axis*
    dielectric. The retarded operator at zero still depends on eta.
    """
    vertices, gaps, spins = [], [], []
    for energy, ov, multiplicity in channels:
        if jnp.iscomplexobj(ov):
            raise NotImplementedError("Shared RI panels require real molecular factors")
        no = ov.shape[1]
        i, a = energy if isinstance(energy, tuple) else (energy[:no], energy[no:])
        gap = (a[None, :]-i[:, None]).reshape(-1)
        gaps.append(gap)
        spins.append(jnp.full_like(gap, multiplicity))
        vertices.append(ov.reshape(ov.shape[0], gap.size))

    b = jnp.concatenate(vertices, axis=1)
    gap, spin = jnp.concatenate(gaps), jnp.concatenate(spins)
    eye = jnp.eye(b.shape[0], dtype=b.dtype)
    if cholesky is None:
        static = eye + (b*(2*spin/gap)) @ b.T
        cholesky = jnp.linalg.cholesky(jax.lax.stop_gradient(static))
    inverse = cho_solve((jax.lax.stop_gradient(cholesky), True), eye)
    return RIPanel(b, gap, spin, jnp.asarray(eta), inverse)


def _weights(state, freq):
    w = freq[None, :]
    d = state.gaps[:, None]
    return state.spins[:, None]*(1/(w-d+2j*state.eta)-1/(w+d))


def _product(real, x):
    """GEMM for many complex columns with no full complex copy of real."""
    packed = jnp.concatenate((x.real, x.imag), axis=1)
    y, z = jnp.split(real @ packed, 2, axis=1)
    return jax.lax.complex(y, z)


def _matvec(vertices, weight, x):
    return x-_product(vertices, weight*_product(vertices.T, x))


def ri_operator(state, freq, x):
    """Apply epsilon per frequency. x and the result have shape (width,q,nrhs)."""
    w = jnp.repeat(_weights(state, freq), x.shape[-1], axis=1)
    y = _matvec(state.vertices, w, x.transpose(1, 0, 2).reshape(x.shape[1], -1))
    return y.reshape(x.shape[1], x.shape[0], -1).transpose(1, 0, 2)


def _iterate(apply, b, inverse, bound, maxiter):
    """Batched preconditioned COCG, with independent recurrences per column."""
    def bilinear(x, y):
        return jnp.sum(x*y, axis=0)

    def divide(x, y):
        good = jnp.isfinite(y) & (y != 0)
        return jnp.where(good, x/jnp.where(good, y, 1.), 0.)

    def unconverged(r):
        return jnp.linalg.norm(r, axis=0) > bound

    def step(state):
        k, x, r, p, rho, active = state
        ap = apply(p)
        alpha = divide(rho, bilinear(p, ap))
        x = jnp.where(active, x+p*alpha, x)
        r = r-ap*alpha
        active &= unconverged(r) & jnp.isfinite(alpha) & (alpha != 0.)
        z = _product(inverse, r)
        next_rho = bilinear(r, z)
        p = jnp.where(active, z+p*divide(next_rho, rho), 0.)
        return k+1, x, r, p, next_rho, active

    p = _product(inverse, b)
    state = (0, jnp.zeros_like(b), b, p, bilinear(b, p), unconverged(b))
    k, x, *_ = jax.lax.while_loop(lambda s: (s[0] < maxiter) & jnp.any(s[-1]), step, state)
    # Re-evaluate the physical operator. A failed recurrence, including
    # an isotropic direction under the bilinear form, cannot pass silently.
    error = jnp.linalg.norm(apply(x)-b, axis=0)
    return x, jnp.isfinite(error) & (error <= bound), k


def ri_action(state, freq, rhs, *, rtol=1.e-12, atol=1.e-14, maxiter=192):
    """Checked (epsilon^-1 - I) rhs for one width × auxiliary × RHS panel."""
    width, q, nrhs = rhs.shape
    if freq.shape != (width,) or q != state.vertices.shape[0]:
        raise ValueError("Retarded RI panel shape mismatch")
    weight = _weights(state, freq)
    stacked = jnp.repeat(weight, nrhs, axis=1)
    flat = rhs.transpose(1, 0, 2).reshape(q, width*nrhs).astype(weight.dtype)

    def apply(x):
        return _matvec(state.vertices, stacked, x)

    def solve(operator, b):
        bound = atol+rtol*jnp.linalg.norm(b, axis=0)
        x, valid, _ = _iterate(operator, b, state.inverse, bound, maxiter)
        bad = ~jnp.all(valid.reshape(width, nrhs), axis=1)
        failed = jnp.nonzero(bad, size=width)[0]

        def repair(k, values):
            j = failed[k]
            v = state.vertices
            d = weight[:, j]
            matrix = jnp.eye(q)-jax.lax.complex((v*d.real)@v.T, (v*d.imag)@v.T)
            block = jax.lax.dynamic_slice_in_dim(b, j*nrhs, nrhs, axis=1)
            y = jnp.linalg.solve(matrix, block)
            error = jnp.linalg.norm(_matvec(v, d[:, None], y)-block, axis=0)
            good = jnp.isfinite(error) & (error <= jax.lax.dynamic_slice_in_dim(bound, j*nrhs, nrhs))
            y = jnp.where(good, y, jnp.nan)
            return jax.lax.dynamic_update_slice_in_dim(values, y, j*nrhs, axis=1)
        return jax.lax.fori_loop(0, bad.sum(), repair, x)

    result = jax.lax.custom_linear_solve(apply, flat, solve=solve, symmetric=True)
    return (result-flat).reshape(q, width, nrhs).transpose(1, 0, 2)
