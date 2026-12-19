"""Exact symmetry reductions of real dRPA spectra used for numerical solves.

All decisions are made on device. Only structural zeros are removed. Distinct
gaps can give a full-rank spectrum even for a rank-one Coulomb interaction.
Differentiate the original linear equations, never these basis choices.
"""
import jax
import jax.numpy as jnp

from .poles import _certified


def reduced_size(n):
    """One static bin for the largest guaranteed two-way split, if profitable."""
    return n if n < 64 else (2*n+2)//3


def projected_poles(evaluate, bath, vertices, width):
    """Remove zero-residue poles, preserving the full sum on dense rows.

    Select a single kernel for an orbital group. An ordinary batched cond
    can execute both grid scans even if all rows satisfy the rank bound.
    """
    if width >= bath.size:
        return evaluate(bath, vertices)
    active = vertices != 0.

    def compact():
        index = jnp.nonzero(active, size=width, fill_value=bath.size)[0]
        def select(x):
            return x.at[index].get(mode="fill", fill_value=0.)
        return evaluate(select(bath), select(vertices))

    fits = (jnp.count_nonzero(active) <= width) & jnp.all(jnp.isfinite(bath))
    return jax.lax.cond(_certified(fits), compact, lambda: evaluate(bath, vertices))


def _partition(matrix, width):
    """Try a balanced bipartition, then verify every discarded off-block entry."""
    n = matrix.shape[0]
    support = matrix != 0.
    # Dense symmetry blocks have a common first nonzero column. Splitting
    # an irregular sparse component will fail the exact check below.
    label = jnp.argmax(support, axis=1)
    counts = jnp.bincount(label, length=n)
    largest = jnp.argmax(counts)
    prefix = jnp.argmax(jnp.cumsum(counts) >= n-width)
    left = jnp.where(counts[largest] >= n-width, label == largest, label <= prefix)
    size = jnp.count_nonzero(left)
    separated = ~jnp.any(support & (left[:, None] != left[None, :]))
    return (size <= width) & (n-size <= width) & separated, left


def drpa_eigh(matrix):
    """Diagonalize disconnected sectors with bounded padding and exact fallback.

    The two projected problems have at most ceil(2n/3) rows each. The
    returned vectors use the original row order and a common sorted spectrum
    so the shifted solves can reuse them unchanged.
    """
    n = matrix.shape[0]
    width = reduced_size(n)
    if n == width:
        return jnp.linalg.eigh(matrix)
    valid, left = _partition(matrix, width)

    def blocks():
        # A padded diagonal strictly above the spectral bound prevents
        # identity mixing with degenerate physical poles.
        padding = 1. + 2*jnp.max(jnp.sum(jnp.abs(matrix), axis=1))

        def block(mask):
            index = jnp.nonzero(mask, size=width, fill_value=n)[0]
            compact = matrix.at[index[:, None], index].get(mode="fill", fill_value=0.)
            compact += jnp.diag(jnp.where(index == n, padding, 0.))
            values, vectors = jnp.linalg.eigh(compact)
            return values, vectors, index

        values, vectors, rows = jax.vmap(block)(jnp.stack((left, ~left)))
        order = jnp.argsort(values.ravel())[:n]
        columns = jnp.full((2*width,), n).at[order].set(jnp.arange(n))
        columns = columns.reshape(2, 1, width)
        basis = jnp.zeros_like(matrix).at[rows[:, :, None], columns].set(vectors, mode="drop")
        return values.ravel()[order], basis

    return jax.lax.cond(valid, blocks, lambda: tuple(jnp.linalg.eigh(matrix)))
