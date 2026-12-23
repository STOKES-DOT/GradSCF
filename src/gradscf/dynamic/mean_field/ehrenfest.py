"""Symmetric kinetic/potential splitting for Ehrenfest dynamics in atomic units."""
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..models._arrays import check, real_array
from ..hopping._electronic import unitary


class EhrenfestResult(NamedTuple):
    time: Array
    position: Array
    momentum: Array
    amplitudes: Array
    populations: Array
    energy: Array
    resolved: Array


def _potential(model, q, p, c, dt):
    """Exact fixed-q flow. Differentiate the whole exponential for the impulse."""
    def evolve(r):
        h = model.hamiltonian(r)
        if h.shape == (2, 2):
            return unitary(h, dt) @ c
        # Avoid eigenvector derivatives at coincident levels.
        return jax.scipy.linalg.expm(jax.lax.complex(jnp.zeros_like(h), -dt*h)) @ c

    final, pull = jax.vjp(evolve, q)
    # Im <final|partial_q final> = -integral <psi|partial_q H|psi> dt.
    # JAX's real pairing with a complex tangent is Re(sum(cot * tangent)).
    impulse, = pull(-1j*final.conj())
    return p+impulse, final


def _basis(h, tol):
    resolved = jnp.all(jnp.diff(jnp.linalg.eigvalsh(jax.lax.stop_gradient(h))) > tol)
    safe = jnp.where(resolved, h, jnp.diag(jnp.arange(len(h), dtype=h.dtype)))
    vectors = jnp.linalg.eigh(safe)[1]
    return jax.lax.complex(vectors, jnp.zeros_like(vectors)), resolved


def ehrenfest(model, position, momentum, *, mass, dt, steps, initial_state=None,
              amplitudes=None, gap_tol=1.e-10):
    """One differentiable trajectory for a real fixed-basis Hamiltonian.

    Choose a zero-based adiabatic state (default 1), or normalized complex
    amplitudes in the fixed diabatic basis. Populations use energy order and
    are undefined for unresolved frames. The diabatic evolution stays valid.
    """
    if not hasattr(model, "hamiltonian"):
        raise TypeError("Ehrenfest propagation needs a fixed-basis Hamiltonian")
    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not all(isfinite(v) and v > 0 for v in (dt, gap_tol)):
        raise ValueError("dt and gap_tol must be positive and finite")
    q = real_array(position, "position")
    p = real_array(momentum, "momentum")
    m = real_array(mass, "mass")
    if q.ndim != 1 or q.shape != p.shape or m.shape not in ((), q.shape):
        raise ValueError("Expected matching vectors and scalar or diagonal mass")
    valid = jnp.all((m > 0.) & jnp.isfinite(m))
    h = model.hamiltonian(q)
    if amplitudes is None:
        a = 1 if initial_state is None else initial_state
        if not isinstance(a, Integral) or isinstance(a, bool) or not 0 <= a < len(h):
            raise ValueError("Invalid initial_state")
        vectors, resolved = _basis(h, gap_tol)
        valid &= resolved
        c = vectors[:, a]
    else:
        c = jnp.asarray(amplitudes, dtype=jnp.complex128)
        if initial_state is not None or c.shape != (len(h),):
            raise ValueError("Supply either initial_state or a single vector of amplitudes")
        valid &= abs(jnp.vdot(c, c).real-1.) < 1.e-10
    check(valid, "Need positive mass and a resolved initial state or normalized amplitudes")
    c = jnp.where(valid, c, jnp.nan)

    def observe(x, momentum, coeff):
        h = model.hamiltonian(x)
        frame, ok = _basis(h, gap_tol)
        populations = jnp.where(ok, abs(frame.T @ coeff)**2, jnp.nan)
        hpsi = jax.lax.complex(h, jnp.zeros_like(h)) @ coeff
        energy = .5*jnp.dot(momentum, momentum/m) + jnp.vdot(coeff, hpsi).real
        return x, momentum, coeff, populations, energy, ok & valid

    def advance(state, _):
        x, momentum, coeff = state
        mid = x+.5*dt*momentum/m
        momentum, coeff = _potential(model, mid, momentum, coeff, dt)
        updated = mid+.5*dt*momentum/m, momentum, coeff
        return updated, observe(*updated)

    start = q, p, c
    _, history = jax.lax.scan(advance, start, None, length=int(steps))
    values = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), observe(*start), history)
    return EhrenfestResult(dt*jnp.arange(steps+1), *values)
