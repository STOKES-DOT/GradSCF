"""Local diabatization using signed overlaps (Granucci et al., JCP 114, 10608)."""
import jax.numpy as jnp

from ._electronic import interpolate_unitary


def propagate(model, q0, q1, left, right, c, dt, substeps, gap_tol):
    """Interpolate H in the left frame, then return to the endpoint frame."""
    return transport(left, right, left.vectors.T @ right.vectors, c, dt, substeps)


def transport(left, right, overlap, c, dt, substeps):
    """Use an orthogonal signed overlap, after polar transport if truncated."""
    h0 = jnp.diag(left.energies)
    h1 = (overlap*right.energies) @ overlap.T

    final = interpolate_unitary(h0, h1, c, dt, substeps)
    return overlap.T @ final, jnp.asarray(True)
