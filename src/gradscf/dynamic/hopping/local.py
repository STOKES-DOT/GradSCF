"""Local diabatization using signed overlaps (Granucci et al., JCP 114, 10608)."""
import jax
import jax.numpy as jnp

from ._electronic import unitary


def propagate(model, q0, q1, left, right, c, dt, substeps, gap_tol):
    """Interpolate H in the left frame, then return to the endpoint frame."""
    # Both frames span the entire same two-dimensional diabatic space,
    # hence their signed overlap is already orthogonal, even at a swap.
    overlap = left.vectors.T @ right.vectors
    h0 = jnp.diag(left.energies)
    h1 = (overlap*right.energies) @ overlap.T

    def step(i, a):
        h = h0 + ((i+.5)/substeps)*(h1-h0)
        return unitary(h, dt/substeps) @ a

    final = jax.lax.fori_loop(0, substeps, step, c)
    return overlap.T @ final, jnp.asarray(True)
