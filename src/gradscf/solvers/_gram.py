"""Shared tall-panel products for Davidson and block Krylov bases."""

import jax
import jax.numpy as jnp
from jaxtyping import Array


def _matmul(lhs: Array, rhs: Array) -> Array:
    return jnp.matmul(lhs, rhs, precision=jax.lax.Precision.HIGHEST)


def _gram(x: Array, y: Array) -> Array:
    """Compute X†Y with parallel row reductions for tall real FP64 blocks.

    One small output tile can leave a long reduction on one GPU block.
    Split the contracted axis instead. The partial Grams take at most
    half the storage of X, and the last incomplete tile needs no padding.
    """
    n, m = x.shape
    k = y.shape[1]
    if n < 1024 or not 2 <= k <= 64 or m > 256 or x.dtype != jnp.float64:
        return _matmul(x.T.conj(), y)
    size = 128
    stop = n - n % size
    left = x[:stop].reshape(-1, size, m)
    right = y[:stop].reshape(-1, size, k)
    gram = jnp.sum(_matmul(left.swapaxes(1, 2), right), axis=0)
    if stop < n:
        gram = gram + _matmul(x[stop:].T, y[stop:])
    return gram
