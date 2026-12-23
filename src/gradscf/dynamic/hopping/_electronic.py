"""Small two-state operations in atomic units."""
from typing import NamedTuple

import jax.numpy as jnp
from jaxtyping import Array


class Frame(NamedTuple):
    energies: Array
    vectors: Array

    def resolved(self, tolerance):
        return self.energies[1] - self.energies[0] > tolerance


def eigenframe(h):
    """Ascending energies and orthonormal columns for real symmetric H."""
    if h.shape != (2, 2) or jnp.iscomplexobj(h):
        raise ValueError("Surface hopping requires a real two-state Hamiltonian")
    tol = 64*jnp.finfo(h.dtype).eps*jnp.maximum(1., jnp.max(abs(h)))
    valid = jnp.all(jnp.isfinite(h)) & (abs(h[0, 1]-h[1, 0]) <= tol)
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
    """exp(-i dt H) for a Hermitian 2x2 matrix, including repeated roots."""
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
