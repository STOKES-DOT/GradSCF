"""Adiabatic propagation using velocity-projected derivative couplings."""
import jax
import jax.numpy as jnp

from ._electronic import eigenframe, interpolate_unitary, unitary


def _phase(signs, c):
    return signs*c if c.ndim == 1 else signs[:, None]*c


def _align(source, target, c):
    # Keep energy labels. Zero same-root overlap cannot fix a phase.
    dots = jnp.sum(source * target, axis=0)
    return _phase(jnp.where(dots < 0, -1., 1.), c), jnp.all(abs(dots) > 1.e-12)


def _generator(energies, derivative, gap_tol):
    gaps = energies[None, :] - energies[:, None]
    mask = abs(gaps) > gap_tol
    tau = jnp.where(mask, derivative / jnp.where(mask, gaps, 1.), 0.)
    return jnp.diag(energies) - 1j*tau


def propagate(model, q0, q1, left, right, c, dt, substeps, gap_tol):
    """Evaluate the adiabatic generator at each electronic midpoint."""
    velocity = (q1-q0)/dt

    def step(i, state):
        a, frame, valid = state
        q = q0 + ((i+.5)/substeps)*(q1-q0)
        h, dh = jax.jvp(model.hamiltonian, (q,), (velocity,))
        mid = eigenframe(h)
        u = mid.vectors
        a, aligned = _align(frame, u, a)
        effective = _generator(mid.energies, u.T @ dh @ u, gap_tol)
        return unitary(effective, dt/substeps) @ a, u, valid & aligned & mid.resolved(gap_tol)

    a, frame, ok = jax.lax.fori_loop(0, substeps, step, (c, left.vectors, jnp.asarray(True)))
    a, aligned = _align(frame, right.vectors, a)
    return a, ok & aligned


def interpolate(left, right, overlap, velocity, c, dt, substeps, gap_tol, min_overlap, *,
                projected=None):
    """Reuse molecular endpoint derivatives, in the left electronic gauge."""
    if projected is None:
        projected = left.gradient @ velocity, right.gradient @ velocity
    outgoing, incoming = projected
    dots = jnp.diag(overlap)
    signs = jnp.where(dots < 0, -1., 1.)
    h0 = _generator(left.energies, outgoing, gap_tol)
    h1 = _generator(right.energies, incoming, gap_tol)
    h1 = signs[:, None] * h1 * signs[None, :]

    final = interpolate_unitary(h0, h1, c, dt, substeps)
    valid = jnp.all(jnp.isfinite(outgoing)) & jnp.all(jnp.isfinite(incoming))
    return _phase(signs, final), valid & jnp.all(abs(dots) >= min_overlap)
