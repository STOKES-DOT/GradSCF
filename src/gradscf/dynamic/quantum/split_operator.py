"""Independent two-dimensional quantum reference for surface hopping."""
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..models._arrays import real_array


class WavepacketResult(NamedTuple):
    """Time series including step zero, in atomic units."""

    time: Array
    populations: Array
    energy: Array
    norm: Array
    edge_probability: Array
    momentum_edge_probability: Array


def _check(ok, message):
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):
        raise ValueError(message)
    return ok


def _eigenframe(model, q):
    h = jnp.asarray(model.hamiltonian(q))
    if h.shape != q.shape + (2,) or jnp.iscomplexobj(h):
        raise ValueError("Expected real two-state Hamiltonians on a two-dimensional grid")
    h = h.astype(q.dtype)
    tol = 64*jnp.finfo(h.dtype).eps*jnp.maximum(1., jnp.max(abs(h), axis=(-1, -2)))
    e, u = jnp.linalg.eigh(h)
    valid = _check(jnp.all(jnp.isfinite(h)) & jnp.all(abs(h[..., 0, 1]-h[..., 1, 0]) <= tol)
                   & jnp.all(e[..., 1]-e[..., 0] > tol),
                   "Need a finite symmetric Hamiltonian and a resolved gap at the center and grid nodes")
    return e, u, valid


def wavepacket(model, packet, *, mass, dt, steps, grid_size=128, half_width=2., initial_state=1):
    """Propagate a Gaussian with a unitary V/2, T, V/2 Strang splitting.

    model.hamiltonian(q) acts in a fixed real diabatic basis. Coordinates
    are in bohr, time in atomic units and masses in electron masses (one
    shared value or two diagonal entries). packet.sigma gives the position
    standard deviations. Populate the lower (0) or upper (1) adiabatic
    state, aligning the initial local eigenvector to the packet center.
    This gauge requires negligible initial weight across its sign cut.

    Use a static even grid on [-half_width, half_width) with cell centers
    displaced from the origin. The wavefunction includes the quadrature
    weight in its discrete norm. No absorption or renormalization follows
    initialization. Check both edge probabilities (outer 10% in either
    coordinate or momentum component) and refine box, grid and time step.
    Invalid traced inputs give NaN diagnostics. Grid and time controls
    and initial_state are static under JIT.
    """
    if not isinstance(grid_size, Integral) or grid_size < 2 or grid_size % 2:
        raise ValueError("grid_size must be an even integer >= 2")
    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not all(isfinite(x) and x > 0 for x in (dt, half_width)):
        raise ValueError("dt and half_width must be positive and finite")
    if (not isinstance(initial_state, Integral) or isinstance(initial_state, bool)
            or initial_state not in (0, 1)):
        raise ValueError("initial_state must be 0 or 1")
    q0, p0, sigma = (real_array(getattr(packet, name), name)
                     for name in ("position", "momentum", "sigma"))
    mass = real_array(mass, "mass")
    if any(x.shape != (2,) for x in (q0, p0, sigma)) or mass.shape not in ((), (2,)):
        raise ValueError("Expected real packet vectors of length 2 and scalar or two-component mass")
    n = int(grid_size)
    dx = 2.*float(half_width)/n
    valid = _check(jnp.all((mass > 0) & jnp.isfinite(mass)) & jnp.all((sigma > 0) & jnp.isfinite(sigma))
                   & jnp.all(abs(q0) < half_width) & jnp.all(abs(p0) < jnp.pi/dx),
                   "Need positive finite mass/sigma, center inside box and momentum below Nyquist")
    x = (jnp.arange(n, dtype=q0.dtype) + .5 - n/2)*dx
    q = jnp.stack(jnp.meshgrid(x, x, indexing="ij"), axis=-1)
    k = 2*jnp.pi*jnp.fft.fftfreq(n, dx)
    p = jnp.stack(jnp.meshgrid(k, k, indexing="ij"), axis=-1)
    kinetic = .5*jnp.sum(p*p/mass, axis=-1)
    kinetic_phase = jnp.exp(-1j*dt*kinetic)
    e, u, grid_ok = _eigenframe(model, q)
    _, center, center_ok = _eigenframe(model, q0)
    sign = jnp.where(u[..., initial_state] @ center[:, initial_state] < 0, -1., 1.)
    # Embed real eigenvectors explicitly so the transpose projects the
    # complex cotangent onto its real part at a single well-defined point.
    u = jax.lax.complex(u, jnp.zeros_like(u))
    half_step = (u*jnp.exp(-.5j*dt*e)[..., None, :]) @ u.swapaxes(-1, -2)
    delta = q - q0
    envelope = -.25*jnp.sum((delta/sigma)**2, axis=-1)
    scalar = sign*jnp.exp(envelope - jnp.max(envelope) + 1j*(delta @ p0))
    psi = scalar[..., None]*u[..., initial_state]
    psi = jnp.where(valid & grid_ok & center_ok, psi/jnp.linalg.norm(psi), jnp.nan)

    q_edge = jnp.any(abs(q) >= jnp.minimum(.9*half_width, x[-1]), axis=-1)
    p_edge = jnp.any(abs(p) >= .9*jnp.pi/dx, axis=-1)

    def observe(state):
        coord = abs(jnp.einsum("...ij,...i->...j", u, state))**2
        momentum = jnp.sum(abs(jnp.fft.fft2(state, axes=(0, 1), norm="ortho"))**2, axis=-1)
        energy = jnp.sum(coord*e) + jnp.sum(momentum*kinetic)
        return (jnp.sum(coord, axis=(0, 1)), energy, jnp.sum(abs(state)**2),
                jnp.sum(coord*q_edge[..., None]), jnp.sum(momentum*p_edge))

    def step(state, _):
        mid = jnp.einsum("...ij,...j->...i", half_step, state)
        modes = jnp.fft.fft2(mid, axes=(0, 1))
        mid = jnp.fft.ifft2(modes * kinetic_phase[..., None], axes=(0, 1))
        state = jnp.einsum("...ij,...j->...i", half_step, mid)
        return state, observe(state)

    _, history = jax.lax.scan(step, psi, None, length=int(steps))
    series = [jnp.concatenate((first[None], rest)) for first, rest in zip(observe(psi), history)]
    return WavepacketResult(dt*jnp.arange(steps+1), *series)
