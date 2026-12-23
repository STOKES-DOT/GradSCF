"""Independent multimode quantum reference for surface hopping."""
from math import isfinite, prod
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..models._arrays import check, real_array


class WavepacketResult(NamedTuple):
    """Time series including step zero, in atomic units."""

    time: Array
    populations: Array
    energy: Array
    norm: Array
    edge_probability: Array
    momentum_edge_probability: Array


def _eigenframe(model, q):
    h = jnp.asarray(model.hamiltonian(q))
    if (h.ndim != q.ndim+1 or h.shape[:-2] != q.shape[:-1] or h.shape[-1] != h.shape[-2]
            or h.shape[-1] < 2 or jnp.iscomplexobj(h)):
        raise ValueError("Expected real square Hamiltonians at each coordinate")
    h = h.astype(q.dtype)
    tol = 64*jnp.finfo(h.dtype).eps*jnp.maximum(1., jnp.max(abs(h), axis=(-1, -2)))
    e, u = jnp.linalg.eigh(h)
    valid = check(jnp.all(jnp.isfinite(h)) & jnp.all(abs(h - h.swapaxes(-1, -2)) <= tol[..., None, None])
                   & jnp.all(jnp.diff(e, axis=-1) > tol[..., None]),
                   "Need a finite symmetric Hamiltonian and a resolved gap at the center and grid nodes")
    return e, u, valid


def _grid(d, grid_size, half_width, max_grid_points):
    sizes = grid_size if isinstance(grid_size, tuple) else (grid_size,)*d
    widths = half_width if isinstance(half_width, tuple) else (half_width,)*d
    if len(sizes) != d or any(not isinstance(n, Integral) or n < 2 or n % 2 for n in sizes):
        raise ValueError("grid_size must give an even integer >= 2 per mode")
    sizes = tuple(map(int, sizes))  # Python product avoids fixed-width overflow.
    if (not isinstance(max_grid_points, Integral) or isinstance(max_grid_points, bool)
            or prod(sizes) > max_grid_points):
        raise ValueError("Dense nuclear grid exceeds max_grid_points")
    if len(widths) != d or any(not isfinite(a) or a <= 0 for a in widths):
        raise ValueError("half_width must give a finite positive extent per mode")
    return sizes, tuple(map(float, widths))


def _fft(state, *, inverse=False, norm=None):
    # XLA supports up to three transform axes per FFT. The final axis
    # indexes electronic components and is never Fourier transformed.
    transform = jnp.fft.ifftn if inverse else jnp.fft.fftn
    d = state.ndim-1
    for i in range(0, d, 3):
        state = transform(state, axes=tuple(range(i, min(i+3, d))), norm=norm)
    return state


def wavepacket(model, packet, *, mass, dt, steps, grid_size=128, half_width=2.,
               initial_state=1, max_grid_points=2**21):
    """Propagate a Gaussian with a unitary V/2, T, V/2 Strang splitting.

    model.hamiltonian(q) acts in a fixed real diabatic basis. Coordinates
    are in bohr, time in atomic units and masses in electron masses (one
    shared value or one diagonal entry per mode). packet.sigma gives the
    position standard deviations. Populate a zero-based adiabatic state,
    aligning its initial local eigenvector to the packet center.
    This gauge requires negligible initial weight across its sign cut.

    grid_size and half_width may be scalars or one tuple entry per mode.
    Each grid is even, periodic and cell centered on [-half_width, half_width).
    max_grid_points bounds the product of grid sizes before allocation.
    It does not bound electronic matrix storage or reverse-mode memory.
    The discrete norm includes the quadrature weight. No absorption or
    renormalization follows initialization. Check the outer 10% of the
    position and momentum grids and refine the box, grid and time step.
    Invalid traced inputs give NaN diagnostics. Grid and time controls
    and initial_state are static under JIT.
    """
    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if (not isinstance(initial_state, Integral) or isinstance(initial_state, bool)
            or initial_state < 0):
        raise ValueError("initial_state must be a nonnegative integer")
    q0, p0, sigma = (real_array(getattr(packet, name), name)
                     for name in ("position", "momentum", "sigma"))
    mass = real_array(mass, "mass")
    if (q0.ndim != 1 or not q0.size or p0.shape != q0.shape or sigma.shape != q0.shape
            or mass.shape not in ((), q0.shape)):
        raise ValueError("Expected matching packet vectors and scalar or per-mode mass")
    d = q0.size
    axes = tuple(range(d))
    sizes, widths = _grid(d, grid_size, half_width, max_grid_points)
    spacing = tuple(2*a/n for n, a in zip(sizes, widths))
    limit = jnp.pi/jnp.asarray(spacing)
    valid = check(jnp.all((mass > 0) & jnp.isfinite(mass)) & jnp.all((sigma > 0) & jnp.isfinite(sigma))
                   & jnp.all(abs(q0) < jnp.asarray(widths)) & jnp.all(abs(p0) < limit),
                   "Need positive finite mass/sigma, center inside box and momentum below Nyquist")
    x = [(jnp.arange(n, dtype=q0.dtype) + .5 - n/2)*dx for n, dx in zip(sizes, spacing)]
    k = [2*jnp.pi*jnp.fft.fftfreq(n, dx) for n, dx in zip(sizes, spacing)]
    q = jnp.stack(jnp.meshgrid(*x, indexing="ij"), axis=-1)
    p = jnp.stack(jnp.meshgrid(*k, indexing="ij"), axis=-1)
    kinetic = .5*jnp.sum(p*p/mass, axis=-1)
    kinetic_phase = jnp.exp(-1j*dt*kinetic)
    e, u, grid_ok = _eigenframe(model, q)
    _, center, center_ok = _eigenframe(model, q0)
    if initial_state >= e.shape[-1] or center.shape != u.shape[-2:]:
        raise ValueError("initial_state or electronic dimensions do not match the model")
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

    edge = jnp.minimum(.9*jnp.asarray(widths), jnp.stack([axis[-1] for axis in x]))
    q_edge = jnp.any(abs(q) >= edge, axis=-1)
    p_edge = jnp.any(abs(p) >= .9*limit, axis=-1)

    def observe(state):
        coord = abs(jnp.einsum("...ij,...i->...j", u, state))**2
        momentum = jnp.sum(abs(_fft(state, norm="ortho"))**2, axis=-1)
        energy = jnp.sum(coord*e) + jnp.sum(momentum*kinetic)
        return (jnp.sum(coord, axis=axes), energy, jnp.sum(abs(state)**2),
                jnp.sum(coord*q_edge[..., None]), jnp.sum(momentum*p_edge))

    def step(state, _):
        mid = jnp.einsum("...ij,...j->...i", half_step, state)
        modes = _fft(mid)
        mid = _fft(modes * kinetic_phase[..., None], inverse=True)
        state = jnp.einsum("...ij,...j->...i", half_step, mid)
        return state, observe(state)

    _, history = jax.lax.scan(step, psi, None, length=int(steps))
    series = [jnp.concatenate((first[None], rest)) for first, rest in zip(observe(psi), history)]
    return WavepacketResult(dt*jnp.arange(steps+1), *series)
