"""Bounded real-axis CD panels for real molecular vertices."""
from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve

from .polarizability import rho_response_real


@dataclass(frozen=True)
class RetardedBatch:
    """Request at most size simultaneous dense retarded dielectric solves.

    Only identical frequencies in the same tile share an LU factorization.
    The working-memory planner may reduce the width.
    """
    size: int = 8

    def __post_init__(self):
        if isinstance(self.size, bool) or not isinstance(self.size, Integral) or self.size < 1:
            raise ValueError("RetardedBatch size must be a positive integer")


def _panel_action(freq, rhs, channels, eta):
    """Apply (D^-1 - I) to independent columns at sorted frequencies.

    Frequency equality permits reuse only in the numerical solve. The
    implicit linearization sees every original frequency and every RHS,
    even if two equal frequencies have different directional derivatives.
    """
    q = rhs.shape[1]
    eye = jnp.eye(q, dtype=jnp.complex128)
    rhs = rhs.astype(eye.dtype)

    def dielectric(w):
        return eye - sum(rho_response_real(w, e, ov, eta=eta, spin_factor=s)
                         for e, ov, s in channels)

    return panel_solve(freq, rhs, dielectric) - rhs


def panel_solve(freq, rhs, dielectric, config=None):
    """Reuse equal-frequency LU factors while keeping the live operator."""
    def factor(w):
        return lu_factor(dielectric(w))

    def shared(ws):
        def step(carry, w):
            last, lu = carry
            current = jax.lax.cond(w == last, lambda: lu, lambda: factor(w))
            return (w, current), current

        head = factor(ws[0])
        _, rest = jax.lax.scan(step, (ws[0], head), ws[1:])
        return jax.tree.map(lambda x, y: jnp.concatenate((x[None], y)), head, rest)

    if freq.size == 1:
        lu = jax.vmap(factor)(freq)
    else:
        lu = jax.lax.cond(jnp.any(freq[1:] == freq[:-1]), shared, jax.vmap(factor), freq)
    lu = jax.tree.map(jax.lax.stop_gradient, lu)

    def apply(x):
        return jax.vmap(dielectric)(freq) @ x

    def numerical(trans):
        def solve(operator, b):
            x = jax.vmap(lambda factors, v: lu_solve(factors, v, trans=trans))(lu, b)
            if config is None:
                return x
            # Check the original complex equation separately for each pole.
            axes = (1, 2)
            residual = jnp.linalg.norm(operator(x)-b, axis=axes)
            bound = config.atol + config.rtol*jnp.linalg.norm(b, axis=axes)
            return jnp.where((residual <= bound)[:, None, None], x, jnp.nan)
        return solve

    return jax.lax.custom_linear_solve(apply, rhs, solve=numerical(0), transpose_solve=numerical(1))


def contract_poles(frequencies, weights, channels, eta, width, right, contract, *, action=None):
    """Sum signed scalar or vector contributions over active G poles per row.

    Compact only indices. Never form a full batch of transition vertices
    or dielectric matrices. An incomplete final tile uses regular padding.
    """
    nrow, ng = frequencies.shape
    index = jax.ShapeDtypeStruct((), jnp.int32)
    shape = jax.eval_shape(right, index, index).shape
    q = shape[0]
    result = jax.eval_shape(contract, index, index,
                            jax.ShapeDtypeStruct(shape, jnp.complex128))
    output = jnp.zeros((nrow, *result.shape), dtype=result.dtype)
    if not nrow or not ng or not q:
        return output

    def panel(w, rows, cols, valid):
        b = jax.vmap(right)(rows, cols)
        b = jnp.where(valid[:, None, None], b, 0.)
        screened = _panel_action(w, b, channels, eta) if action is None else action(w, b)
        return jax.vmap(contract)(rows, cols, screened)

    return sum_pole_panels(frequencies, weights, width, output, panel)


def sum_pole_panels(frequencies, weights, width, output, panel):
    """Visit only active transfers in frequency order, including a padded tail."""
    nrow, ng = frequencies.shape
    active = weights != 0
    count = jnp.sum(active)
    order = jnp.argsort(jnp.where(active, frequencies, jnp.inf).ravel())
    width = min(int(width), nrow * ng)
    tiles = (order.size + width - 1) // width
    indices = jnp.pad(order, (0, tiles * width - order.size)).reshape(tiles, width)

    def tile(k, total):
        def evaluate(value):
            valid = k*width + jnp.arange(width) < count
            rows, cols = jnp.divmod(indices[k], ng)
            w = jnp.where(valid, frequencies[rows, cols], 0.)
            products = panel(w, rows, cols, valid)
            scale = jnp.where(valid, weights[rows, cols], 0.)
            scale = scale.reshape((width,) + (1,) * (output.ndim-1))
            return value.at[rows].add(jnp.where(scale != 0, scale * products, 0.))
        return jax.lax.cond(k*width < count, evaluate, lambda value: value, total)

    return jax.lax.fori_loop(0, tiles, jax.checkpoint(tile), output)
