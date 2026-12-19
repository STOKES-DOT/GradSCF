"""Sparse-imaginary-axis contractions for real restricted molecular scGW.

The Dyson reference is diagonal in the starting orthonormal frame. Fit
G - G_ref, add G_ref analytically in time, and evaluate the dressed bubble
and dielectric in auxiliary space. See MOLGW v3.5, m_scgw.f90, and
Li et al., Phys. Rev. B 101, 035144 (2020), DOI:10.1103/PhysRevB.101.035144.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.lax import Precision

from ._scgw_tiles import correlation_self_energy, polarizability
from . import _scgw_conventional as _bare


def _check_forward_memory(factors, coeff, hcore, grid, max_memory, reserved_bytes=0):
    from .._memory import DEFAULT_MAX_MEMORY_MB, array_device, array_storage_bytes, workspace_bytes

    if max_memory is None:
        max_memory = DEFAULT_MAX_MEMORY_MB
    nao, nmo = coeff.shape
    naux = factors.shape[0]
    auxiliary = min(naux, grid.auxiliary_block)
    orbital = min(nmo, grid.orbital_block)
    nsamp_f = grid.fermion.size
    nsamp_b = grid.boson.size
    rank_f = grid.fit_f_tau.shape[0]
    rank_b = grid.fit_b_iw.shape[0]
    available = workspace_bytes(
        max_memory,
        resident_bytes=reserved_bytes + array_storage_bytes(factors, coeff, hcore, *jax.tree.leaves(grid)),
        device=array_device(factors, coeff),
    )
    # Account for the full MO tensor plus immutable updates and AO/MO tiles.
    vertices = naux * nmo**2
    preparation = 2 * vertices + auxiliary * (3 * nao**2 + 2 * nao * nmo + 3 * nmo**2)
    tile = max(8 * auxiliary * nmo**2, 4 * naux * orbital * nmo)
    # F, density, Dyson/sigma state and samples, real IR coefficients,
    # the dielectric and accumulation buffers, and the largest contraction.
    matrix_state = nmo**2 * (12 + 14 * nsamp_f + 4 * rank_f)
    screening = naux**2 * (2 * nsamp_b + 2 * rank_b + 8)
    iteration = vertices + matrix_state + screening + tile
    required = 8 * max(preparation, iteration)
    if required > available:
        raise ValueError(
            f"Sparse-IR scGW estimated forward workspace exceeds max_memory "
            f"({required / 1e6:.1f} MB required, {available / 1e6:.1f} MB available)"
        )


class _IRGreen(NamedTuple):
    samples: jax.Array
    coefficients: jax.Array
    reference: jax.Array


def _transform(matrix, values):
    return jnp.tensordot(matrix, values, axes=1, precision=Precision.HIGHEST)


def _both_signs(positive):
    return jnp.concatenate((positive[::-1].conj(), positive), axis=0)


def _dyson_positive(fock, sigma, mu, grid):
    z = 1j * grid.fermion[grid.nw:] + mu
    eye = jnp.eye(fock.shape[0], dtype=sigma.dtype)
    inverse = z[:, None, None] * eye - fock - sigma[grid.nw:]
    return jnp.linalg.solve(inverse, jnp.broadcast_to(eye, inverse.shape)), z


def _symmetric(matrix):
    return .5 * (matrix + matrix.swapaxes(-1, -2))


def _dyson_green_and_density(fock, sigma, mu, grid, reference):
    positive, z = _dyson_positive(fock, sigma, mu, grid)
    g_ref = 1 / (z[:, None] - reference)
    difference = fock - jnp.diag(reference) + sigma[grid.nw:]
    # G - G_ref = G (F - F_ref + Sigma) G_ref. Form the decaying quantity
    # directly to avoid loss of significance at the highest sample indices.
    delta = jnp.matmul(positive, difference * g_ref[:, None, :], precision=Precision.HIGHEST)
    coefficients = _symmetric(_transform(grid.fit_f_iw, _both_signs(delta)).real)
    density = jnp.diag(jax.nn.sigmoid(-grid.beta * (reference - mu)))
    density -= _transform(grid.eval_f_beta, coefficients)
    return _IRGreen(_both_signs(positive), coefficients, reference), density


def _particle_number(fock, sigma, mu, grid, reference):
    positive, z = _dyson_positive(fock, sigma, mu, grid)
    g_ref = 1 / (z[:, None] - reference)
    difference = fock - jnp.diag(reference) + sigma[grid.nw:]
    trace_delta = jnp.einsum("wij,wji,wi->w", positive, difference, g_ref,
                            precision=Precision.HIGHEST)
    fit_endpoint = _transform(grid.eval_f_beta, grid.fit_f_iw)
    delta = _transform(fit_endpoint, _both_signs(trace_delta)).real
    return 2 * (jnp.sum(jax.nn.sigmoid(-grid.beta * (reference - mu))) - delta)


def _reference_time(shifted_energy, tau, beta):
    # The analytic diagonal reference is evaluated without subtracting
    # large thermal exponentials or imposing an occupation cutoff.
    return -jnp.exp(-tau[..., None] * shifted_energy - jax.nn.softplus(-beta * shifted_energy))


def _time_green(shifted_energy, coefficients, tau, vector, beta):
    return _transform(vector, coefficients) + jnp.diag(_reference_time(shifted_energy, tau, beta))


@jax.jit
def _sparse_gw_step(green, mu, b, grid):
    naux, nmo = b.shape[0], green.reference.size
    v = b if b.ndim == 2 else None
    shifted = green.reference - mu
    coeff = green.coefficients
    time_to_boson = _transform(grid.eval_b_iw, grid.fit_b_tau)
    half = grid.tau_b.size // 2
    # The symmetrized bubble agrees at tau and beta-tau. Use both fit
    # weights for a paired time and count an odd middle node just once.
    paired_weights = time_to_boson[:, :half] + time_to_boson[:, ::-1][:, :half]
    if grid.tau_b.size % 2:
        paired_weights = jnp.concatenate((paired_weights, time_to_boson[:, half:half+1]), axis=1)

    def accumulate_pi(index, pol):
        tau = grid.tau_b[index]
        left = _time_green(shifted, coeff, tau, grid.eval_f_tau_b[index], grid.beta)
        right = _time_green(shifted, coeff, grid.beta - tau,
                            grid.eval_f_beta_minus_tau_b[index], grid.beta)
        pi = _symmetric(_bare.bubble(left, right) if v is not None else
                        polarizability(left, right, b, auxiliary_block=grid.auxiliary_block))
        return pol + paired_weights[:, index, None, None] * pi

    pi_iv = jax.lax.fori_loop(
        0, paired_weights.shape[1], jax.checkpoint(accumulate_pi),
        jnp.zeros((grid.boson.size, naux, naux), dtype=b.dtype),
    )

    def accumulate_w(index, screened):
        pi = pi_iv[index]
        wc = _symmetric(_bare.screen(pi, v))
        return screened + grid.fit_b_iw[:, index, None, None] * wc

    wc_coeff = jax.lax.fori_loop(
        0, grid.boson.size, jax.checkpoint(accumulate_w),
        jnp.zeros((grid.fit_b_iw.shape[0], naux, naux), dtype=b.dtype),
    )
    wc_zero = _transform(grid.eval_b_zero, wc_coeff)
    def self_energy(g, wc):
        if v is not None:
            return _symmetric(-_bare.contract(g, wc))
        return _symmetric(correlation_self_energy(g, wc, b, orbital_block=grid.orbital_block))

    moment = self_energy(jnp.eye(nmo, dtype=b.dtype), wc_zero)

    def accumulate_sigma(index, sigma):
        gt = _time_green(shifted, coeff, grid.tau_f[index], grid.eval_f_tau[index], grid.beta)
        wt = _transform(grid.eval_b_tau_f[index], wc_coeff)
        st = self_energy(gt, wt)
        # The inverse Fourier transform of Sigma_1/(i*omega) is -Sigma_1/2.
        return sigma + grid.fit_f_tau[:, index, None, None] * (st + .5 * moment)

    sigma_rest = jax.lax.fori_loop(
        0, grid.tau_f.size, jax.checkpoint(accumulate_sigma),
        jnp.zeros_like(coeff),
    )
    sigma_iw = (_transform(grid.eval_f_iw, sigma_rest)
                + moment / (1j * grid.fermion[:, None, None]))
    # Recover the fitted full Sigma and analytic diagonal G_ref in IR
    # coefficients for the equal-time Galitskii–Migdal contraction.
    sigma_coeff = sigma_rest - .5 * jnp.sum(grid.fit_f_tau, axis=1)[:, None, None] * moment
    ref_coeff = _transform(grid.fit_f_tau, _reference_time(shifted, grid.tau_f, grid.beta))
    trace = jnp.einsum("lij,lji->l", sigma_coeff, coeff)
    trace += jnp.einsum("li,li->l", jnp.diagonal(sigma_coeff, axis1=-2, axis2=-1), ref_coeff)
    energy = -jnp.dot(grid.fermion_parity, trace)
    return dict(sigma_iw=sigma_iw, sigma_moment=moment, correlation_energy=energy)
