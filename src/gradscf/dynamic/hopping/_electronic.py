"""Small electronic operations in atomic units."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array


class Frame(NamedTuple):
    energies: Array
    vectors: Array

    def resolved(self, tolerance):
        return jnp.all(jnp.diff(self.energies) > tolerance)


def eigenframe(h):
    """Ascending energies and orthonormal columns for real symmetric H."""
    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] < 2 or jnp.iscomplexobj(h):
        raise ValueError("Surface hopping requires a real symmetric Hamiltonian with at least two states")
    tol = 64*jnp.finfo(h.dtype).eps*jnp.maximum(1., jnp.max(abs(h)))
    valid = jnp.all(jnp.isfinite(h)) & jnp.all(abs(h-h.T) <= tol)
    if h.shape[0] > 2:
        e, u = jnp.linalg.eigh(h)
        return Frame(jnp.where(valid, e, jnp.nan), u)
    mean = jnp.where(valid, .5*(h[0, 0]+h[1, 1]), jnp.nan)
    z, x = .5*(h[0, 0]-h[1, 1]), h[0, 1]
    r = jnp.hypot(z, x)
    # Form the upper eigenvector from the longer column of H - E_low I.
    # This preserves exact axial zeros at the sign cut of the half angle.
    a, b = jnp.where(z >= 0., r+z, x), jnp.where(z >= 0., x, r-z)
    length = jnp.hypot(a, b)
    norm = jnp.where(length > 0., length, 1.)
    c = jnp.where(length > 0., a / norm, 1.)
    s = b / norm
    return Frame(jnp.stack((mean-r, mean+r)), jnp.array([[-s, c], [c, s]]))


def unitary(h, dt):
    """exp(-i dt H) for a small Hermitian matrix with a two-state fast path."""
    if h.shape[0] > 2:
        values, vectors = jnp.linalg.eigh(h)
        return (vectors*jnp.exp(-1j*dt*values)) @ vectors.conj().T
    center = jnp.trace(h).real * .5
    eye = jnp.eye(2, dtype=h.dtype)
    k = (h - center*eye)*dt
    # K^2 = x I. Expand in x itself for smooth AD through x=0.
    x = .5*jnp.vdot(k, k).real
    small = x < 1.e-8
    angle = jnp.sqrt(jnp.where(small, 1., x))
    cosine = jnp.where(small, 1.-.5*x+x*x/24., jnp.cos(angle))
    sinc = jnp.where(small, 1.-x/6.+x*x/120., jnp.sin(angle)/angle)
    return jnp.exp(-1j*center*dt)*(cosine*eye - 1j*sinc*k)


def interpolate_unitary(h0, h1, c, dt, substeps):
    """Exponential midpoint integration of a linear Hamiltonian interpolant."""
    def step(i, a):
        h = h0 + ((i+.5)/substeps)*(h1-h0)
        return unitary(h, dt/substeps) @ a

    return jax.lax.fori_loop(0, substeps, step, c)
