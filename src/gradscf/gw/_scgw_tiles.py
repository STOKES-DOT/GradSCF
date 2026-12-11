"""Single-time scGW contractions with bounded dense working panels."""

from operator import index

import jax
import jax.numpy as jnp

from ..integrals.molecular.jk import build_jk_from_df


_PRECISION = jax.lax.Precision.HIGHEST


def _positive_block(block):
    block = index(block)
    if block < 1:
        raise ValueError("scGW block size must be positive")
    return block


def _assemble_rows(shape, dtype, block, evaluate):
    """Assemble the rows in fixed-width panels and handle the narrow tail."""
    block = _positive_block(block)
    rows = shape[0]
    if block >= rows:
        return evaluate(0, rows)

    def update(tile, result):
        start = tile * block
        return jax.lax.dynamic_update_slice_in_dim(result, evaluate(start, block), start, axis=0)

    full, tail = divmod(rows, block)
    # In reverse mode, replay each contraction without saving the panels.
    result = jax.lax.fori_loop(0, full, jax.checkpoint(update), jnp.zeros(shape, dtype=dtype))
    if tail:
        start = full * block
        result = jax.lax.dynamic_update_slice_in_dim(result, evaluate(start, tail), start, axis=0)
    return result


def polarizability(g_tau, g_beta_minus_tau, b, *, auxiliary_block):
    """Return the spin-restricted bubble at one imaginary time.

    The output is -2 Tr(B_P G(tau) B_Q G(beta-tau)). Only the transformed
    vertices for one panel of P indices are needed at a time.
    """
    naux, nmo, _ = b.shape
    vertices = b.reshape(naux, nmo * nmo)

    def evaluate(start, count):
        panel = jax.lax.dynamic_slice_in_dim(b, start, count, axis=0)
        left = jnp.matmul(g_beta_minus_tau, panel, precision=_PRECISION)
        transformed = jnp.matmul(left, g_tau, precision=_PRECISION)
        rows = transformed.swapaxes(-1, -2).reshape(count, nmo * nmo)
        return -2 * jnp.matmul(rows, vertices.T, precision=_PRECISION)

    dtype = jnp.result_type(g_tau, g_beta_minus_tau, b)
    return _assemble_rows((naux, naux), dtype, auxiliary_block, evaluate)


def correlation_self_energy(g_tau, wc_tau, b, *, orbital_block):
    """Contract -B G Wc B at one time in panels of the output MO rows."""
    naux, nmo, _ = b.shape
    vertices = b.reshape(naux * nmo, nmo)

    def evaluate(start, count):
        panel = jax.lax.dynamic_slice_in_dim(b, start, count, axis=1)
        left = jnp.matmul(panel, g_tau, precision=_PRECISION).reshape(naux, count * nmo)
        screened = jnp.matmul(wc_tau.T, left, precision=_PRECISION)
        rows = screened.reshape(naux, count, nmo).swapaxes(0, 1).reshape(count, naux * nmo)
        return -jnp.matmul(rows, vertices, precision=_PRECISION)

    dtype = jnp.result_type(g_tau, wc_tau, b)
    return _assemble_rows((nmo, nmo), dtype, orbital_block, evaluate)



def build_jk(b, density, *, auxiliary_block):
    """Accumulate the shared DF Coulomb and exchange kernel by auxiliary tile."""
    block = _positive_block(auxiliary_block)
    naux = b.shape[0]
    if block >= naux:
        return build_jk_from_df(b, density)

    def contract(start, count):
        panel = jax.lax.dynamic_slice_in_dim(b, start, count, axis=0)
        return build_jk_from_df(panel, density)

    def add_tile(tile, result):
        j_matrix, k_matrix = contract(tile * block, block)
        return result[0] + j_matrix, result[1] + k_matrix

    full, tail = divmod(naux, block)
    zero = jnp.zeros_like(density, dtype=jnp.result_type(b, density))
    j_matrix, k_matrix = jax.lax.fori_loop(0, full, jax.checkpoint(add_tile), (zero, zero))
    if tail:
        j_tail, k_tail = contract(full * block, tail)
        j_matrix = j_matrix + j_tail
        k_matrix = k_matrix + k_tail
    return j_matrix, k_matrix


def transform_mo_factors(b_ao, coeff, *, auxiliary_block):
    """Transform dense or packed AO factors and symmetrize each MO panel."""
    from ..integrals.molecular.density_fitting import unpack_factors
    from .g0w0 import _mo_factors

    b_ao, coeff = jnp.asarray(b_ao), jnp.asarray(coeff)
    if coeff.ndim != 2:
        raise ValueError("Supply a matrix of scGW orbital coefficients")
    nao, nmo = coeff.shape
    packed = b_ao.ndim == 2
    expected = (nao * (nao + 1) // 2,) if packed else (nao, nao)
    if b_ao.shape[1:] != expected:
        raise ValueError("DF factors must match the AO dimension of the coefficient matrix")
    if jnp.iscomplexobj(b_ao) or jnp.iscomplexobj(coeff):
        raise NotImplementedError("scGW requires real DF factors and coefficients")

    def evaluate(start, count):
        panel = jax.lax.dynamic_slice_in_dim(b_ao, start, count, axis=0)
        if packed:
            panel = unpack_factors(panel, nao)
        b_mo = _mo_factors(panel, coeff)
        return .5 * (b_mo + b_mo.swapaxes(-1, -2))

    shape = (b_ao.shape[0], nmo, nmo)
    return _assemble_rows(shape, jnp.result_type(b_ao, coeff, .5), auxiliary_block, evaluate)
