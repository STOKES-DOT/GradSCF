"""Canonical harmonic Wigner sampling and incoherent state preparation."""
from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
from scipy.constants import Boltzmann, physical_constants

from ..models import Gaussian
from ..models._arrays import ArrayTree, check, real_array


_KB = Boltzmann / physical_constants["Hartree energy"][0]


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ThermalWigner(ArrayTree):
    """Harmonic packet centered at a minimum, with zero mean momentum.

    Position is in bohr, mass in electron masses, temperature in kelvin and
    angular frequencies in atomic units. Supply orthonormal mass-weighted
    mode rows, optionally with shape (nmode,natom,3). Explicitly remove the
    translations, rotations and imaginary modes before construction. Omitted
    directions have zero displacement and momentum. Without mode rows each
    Cartesian coordinate is an independent oscillator.
    """
    position: jax.Array
    frequencies: jax.Array
    mass: jax.Array
    temperature: jax.Array
    modes: jax.Array | None = None

    def __post_init__(self):
        center = real_array(self.position, "position")
        w = real_array(self.frequencies, "frequencies")
        m = real_array(self.mass, "mass")
        t = real_array(self.temperature, "temperature")
        d = center.size
        if not d or not (center.ndim == 1 or (center.ndim == 2 and center.shape[1] == 3)):
            raise ValueError("position must be a vector or (natom,3) array")
        if w.ndim != 1 or not 1 <= w.size <= d or (self.modes is None and w.size != d):
            raise ValueError("Expected one frequency per mode")
        if not m.ndim:
            m = jnp.broadcast_to(m, (d,))
        elif m.ndim == 1 and m.size*3 == d:
            m = jnp.repeat(m, 3)
        elif m.shape not in ((d,), center.shape):
            raise ValueError("Use a scalar mass, one per atom or one per coordinate")
        if t.ndim:
            raise ValueError("temperature must be scalar")
        valid = check(jnp.all((w > 0.) & jnp.isfinite(w)), "Use finite positive frequencies")
        valid &= check(jnp.all((m > 0.) & jnp.isfinite(m)), "Require finite positive mass")
        valid &= check((t >= 0.) & jnp.isfinite(t), "Require finite nonnegative temperature")
        valid &= jnp.all(jnp.isfinite(center))
        if self.modes is not None:
            modes = real_array(self.modes, "modes")
            if modes.shape != (w.size, d) and (d % 3 or modes.shape != (w.size, d//3, 3)):
                raise ValueError("Mode rows must match the coordinate space")
            modes = modes.reshape(w.size, d)
            valid &= check(jnp.allclose(modes @ modes.T, jnp.eye(w.size), atol=1.e-10, rtol=0.),
                            "Mass-weighted modes must be orthonormal")
            object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "position", center.ravel())
        object.__setattr__(self, "mass", m.ravel())
        object.__setattr__(self, "frequencies", jnp.where(valid, w, jnp.nan))
        object.__setattr__(self, "temperature", t)

    def sample(self, key, count):
        """Return flat positions and conjugate momenta, shape (count,d)."""
        w = self.frequencies
        zero = jnp.zeros_like(w)
        q, p = Gaussian(zero, zero, 1./jnp.sqrt(2.*w)).sample(key, count)
        # Both zero-point standard deviations acquire sqrt(coth(w/2kT)).
        # tanh(32) = 1 in float64. Avoid division by zero at T = 0.
        scale = jax.lax.rsqrt(jnp.tanh(w / jnp.maximum(w/32., 2*_KB*self.temperature)))
        q, p = q*scale, p*scale
        if self.modes is not None:
            q, p = q @ self.modes, p @ self.modes
        root = jnp.sqrt(self.mass)
        return self.position + q/root, p*root


def sample_states(key, populations, count):
    """Sample zero-based pure states from a normalized, incoherent mixture.

    Traced invalid probabilities return -1. Discrete samples have no
    pathwise derivative.
    """
    if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    p = real_array(populations, "populations")
    if p.ndim != 1 or not p.size:
        raise ValueError("Expected a nonempty probability vector")
    cdf = jnp.cumsum(p)
    valid = check(jnp.all(p >= 0) & (abs(cdf[-1]-1.) <= 1.e-10),
                   "Require normalized nonnegative probabilities")
    draws = jax.random.uniform(key, (count,), dtype=p.dtype)
    indices = jnp.searchsorted(cdf/jnp.where(valid, cdf[-1], 1.), draws, side="right")
    return jnp.where(valid, indices, -1).astype(jnp.int32)
