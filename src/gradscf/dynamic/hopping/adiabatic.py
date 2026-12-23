"""Adiabatic propagation using the velocity contraction of a derivative coupling."""
import jax
import jax.numpy as jnp

from ._electronic import eigenframe, unitary


def _align(source, target, coefficients):
    # The frame may flip either real eigenvector independently. Preserve
    # energy labels. A zero same-root overlap cannot fix the relative sign.
    dots = jnp.sum(source * target, axis=0)
    return coefficients*jnp.where(dots < 0, -1., 1.), jnp.all(abs(dots) > 1.e-12)


def propagate(model, q0, q1, left, right, c, dt, substeps, gap_tol):
    """Exponential midpoint rule on a straight nuclear segment."""
    velocity = (q1-q0)/dt

    def step(i, state):
        a, frame, valid = state
        q = q0 + ((i+.5)/substeps)*(q1-q0)
        h, dh = jax.jvp(model.hamiltonian, (q,), (velocity,))
        mid = eigenframe(h)
        u, energies = mid.vectors, mid.energies
        a, aligned = _align(frame, u, a)
        resolved = mid.resolved(gap_tol)
        gap = jnp.where(resolved, energies[1]-energies[0], 1.)
        tau = u[:, 0] @ dh @ u[:, 1] / gap
        effective = jnp.diag(energies) - 1j*jnp.array([[0., tau], [-tau, 0.]])
        return unitary(effective, dt/substeps) @ a, u, valid & aligned & resolved

    a, frame, ok = jax.lax.fori_loop(0, substeps, step, (c, left.vectors, jnp.asarray(True)))
    a, aligned = _align(frame, right.vectors, a)
    return a, ok & aligned
