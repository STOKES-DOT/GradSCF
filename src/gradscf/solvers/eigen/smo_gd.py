"""Matrix-free SMO-GD for stable real or complex RPA.

The compact charge-conjugation basis implements the swapped-metric
projection of Cianchino et al., J. Chem. Phys. 165, 224107 (2026),
https://doi.org/10.1063/5.0349464.
"""

from math import isfinite, sqrt
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array
import numpy as np

from ..operators import as_operator


class SMOGDResult(NamedTuple):
    """RPA positive frequencies, column amplitudes and forward diagnostics."""

    values: Array
    x: Array
    y: Array
    residual_norms: Array
    converged: Array
    iterations: int
    matvec_count: int
    restarts: int


def _normalize_basis(vectors, images, epsilon):
    gram = np.asarray((vectors.conj().T @ images).real)
    values, rotation = np.linalg.eigh((gram + gram.T) * .5)
    threshold = 64 * epsilon * float(np.max(np.abs(values)))
    if np.any(values < -threshold):
        raise ValueError("SMO-GD requires a positive definite RPA Hessian.")
    keep = values > threshold
    transform = rotation[:, keep] / np.sqrt(values[keep])
    return vectors @ transform, images @ transform


@jax.jit
def _project_metric(vectors):
    product = vectors.real.T @ vectors.imag
    return product - product.T


@jax.jit
def _metric_extension_blocks(basis, extension):
    cross = basis.real.T @ extension.imag - basis.imag.T @ extension.real
    return cross, _project_metric(extension)


def _extend_metric(metric, basis, extension):
    # The old metric stays valid because extending the basis leaves its
    # existing columns unchanged.
    cross, block = map(np.asarray, _metric_extension_blocks(basis, extension))
    return np.block([[metric, cross], [-cross.T, block]])


def _paired_ritz(skew, nroots, epsilon):
    """Solve the real squared metric and recover a single vector per pair."""
    _, directions = np.linalg.eigh(skew.T @ skew)
    used = np.zeros((skew.shape[0], 0), dtype=skew.dtype)
    coefficients, reciprocals = [], []
    floor = 64 * epsilon * np.linalg.norm(skew)
    for candidate in directions.T[::-1]:
        # Each squared eigenvalue includes both members of one real pair.
        u = candidate - used @ (used.T @ candidate)
        u -= used @ (used.T @ u)
        norm = np.linalg.norm(u)
        if norm < 8 * sqrt(epsilon):
            continue
        u /= norm
        v = skew @ u
        reciprocal = np.linalg.norm(v)
        if reciprocal <= floor:
            break
        v /= reciprocal
        used = np.column_stack((used, u, v))
        coefficients.append((u + 1j * v) / sqrt(2.))
        reciprocals.append(reciprocal)
        if len(reciprocals) == nroots:
            return np.stack(coefficients, axis=1), np.asarray(reciprocals)
    raise ArithmeticError("SMO-GD trial space has too few positive metric pairs.")


def _nonzero_denominator(diagonal, floor):
    return jnp.where(jnp.abs(diagonal) < floor,
                     jnp.where(diagonal < 0, -floor, floor), diagonal)


@jax.jit
def _physical_ritz(basis, images, coefficients, reciprocal, atol):
    values = 1. / reciprocal
    scale = coefficients / jnp.sqrt(2 * reciprocal)[None, :]
    x, y = basis @ scale, basis.conj() @ scale
    rx, ry = images @ scale - x * values, images.conj() @ scale + y * values
    norm_rx = jnp.sum(jnp.abs(rx)**2, axis=0)
    norm_ry = jnp.sum(jnp.abs(ry)**2, axis=0)
    residuals = jnp.sqrt(norm_rx + norm_ry)
    norm_x = jnp.sum(jnp.abs(x)**2, axis=0)
    norm_y = jnp.sum(jnp.abs(y)**2, axis=0)
    metric_norm = norm_x - norm_y
    metric_tol = 64 * jnp.finfo(values.dtype).eps * jnp.maximum(1., norm_x + norm_y)
    converged = (jnp.isfinite(residuals) & (residuals <= atol)
                 & (metric_norm > 0) & (jnp.abs(metric_norm - 1.) <= metric_tol))
    return values, x, y, rx, ry, residuals, converged


@jax.jit
def _orthogonalize_correction(basis, images, trial):
    for _ in range(2):
        trial -= basis @ (images.conj().T @ trial).real
    return trial, jnp.linalg.norm(trial, axis=0)


def solve_smo_gd(a, b, *, nroots=1, atol=1e-9, maxiter=100,
                 max_subspace=None, initial_vectors=None):
    """Solve a stable canonical RPA pencil from A/B operator actions.

    A is Hermitian, B is symmetric, and H=[[A,B],[B*,A*]] is assumed
    positive definite. The metric is J=diag(I,-I). Arrays or shared
    LinearOperators are accepted. Operator callers assert the structure.
    Only the small projected matrices are diagonalized. This eager
    forward driver returns complex column amplitudes, certified with the
    original H z - omega J z residual and positive metric norm. As in
    other subspace solvers, residual convergence alone does not certify
    coverage of an invariant sector absent from a supplied guess.

    max_subspace counts columns of the compact real-linear parity space.
    Two starting columns are used per X-only guess. matvec_count counts
    compact Hessian columns, including all calls used to expand the basis.
    """
    ao, bo = as_operator(a), as_operator(b)
    if ao.shape[0] != ao.shape[1] or bo.shape != ao.shape:
        raise ValueError("SMO-GD requires square A and B with matching shapes.")
    n = ao.shape[0]
    if not isinstance(nroots, Integral) or not 1 <= nroots <= n:
        raise ValueError("Invalid number of SMO-GD roots.")
    if not isinstance(maxiter, Integral) or maxiter < 1 or not isfinite(atol) or atol <= 0:
        raise ValueError("SMO-GD requires positive maxiter and tolerance.")
    if max_subspace is not None and (
        not isinstance(max_subspace, Integral) or max_subspace < min(2*n, 2*nroots+2)
    ):
        raise ValueError("SMO-GD max_subspace must fit the root pairs and correction columns.")
    width = min(2*n, max(8*nroots, 24) if max_subspace is None else max_subspace)
    dtype = jnp.result_type(ao.dtype, bo.dtype)
    if not jnp.issubdtype(dtype, jnp.inexact):
        raise ValueError("SMO-GD requires real or complex floating-point operators.")
    complex_dtype = jnp.result_type(dtype, jnp.complex64)
    real_dtype = jnp.empty((), dtype=complex_dtype).real.dtype
    epsilon = jnp.finfo(real_dtype).eps
    real_operator = not jnp.issubdtype(dtype, jnp.complexfloating)
    diagonal = None if ao.diagonal is None else jnp.asarray(ao.diagonal, dtype=dtype).real
    if initial_vectors is None:
        if diagonal is None:
            indices = jnp.arange(nroots)
        elif bo.diagonal is None:
            indices = jnp.argsort(diagonal)[:nroots]
        else:
            coupling = jnp.abs(bo.diagonal)
            # Positive frequencies of isolated diagonal RPA blocks.
            indices = jnp.argsort((diagonal - coupling) * (diagonal + coupling))[:nroots]
        initial = (jnp.arange(n)[:, None] == indices[None, :]).astype(complex_dtype)
        if nroots < min(n, width // 2):
            # Explore sectors orthogonal to the canonical transitions.
            support = np.random.default_rng(0).standard_normal((n, 1))
            initial = jnp.concatenate((initial, jnp.asarray(support, dtype=complex_dtype)), axis=1)
    else:
        initial = jnp.asarray(initial_vectors, dtype=complex_dtype)
        if (initial.ndim != 2 or initial.shape[0] != n
                or not nroots <= initial.shape[1] <= width // 2):
            raise ValueError("SMO-GD X-only guesses must fit the requested parity space.")

    def hessian(block):
        # Q(v) = [v;v*]/sqrt(2), so H Q(v) = Q(A v + B v*).
        if not real_operator:
            return ao.apply(block) + bo.apply(block.conj())
        count = block.shape[1]
        packed = jnp.concatenate((block.real, block.imag), axis=1)
        av, bv = ao.apply(packed), bo.apply(packed)
        return av[:, :count] + bv[:, :count] + 1j * (av[:, count:] - bv[:, count:])

    trial = jnp.concatenate((initial, 1j * initial), axis=1)
    matvec_count = trial.shape[1]
    basis, images = _normalize_basis(trial, hessian(trial), epsilon)
    metric = np.asarray(_project_metric(basis))
    if diagonal is not None:
        floor = jnp.fmax(1e-8, 64 * epsilon * jnp.max(jnp.abs(diagonal)))
    restarts = 0
    for iteration in range(1, maxiter + 1):
        coefficients, reciprocal = _paired_ritz(metric, nroots, epsilon)
        values, x, y, rx, ry, residuals, converged = _physical_ritz(
            basis, images, coefficients, reciprocal, atol
        )
        active = np.flatnonzero(~np.asarray(converged))
        if active.size == 0 or iteration == maxiter:
            break

        dx, dy = -rx[:, active], -ry[:, active]
        if diagonal is not None:
            omega = values[active][None, :]
            dx /= _nonzero_denominator(diagonal[:, None] - omega, floor)
            dy /= _nonzero_denominator(diagonal[:, None] + omega, floor)
        trial = jnp.concatenate((dx+dy.conj(), -1j * (dx-dy.conj())), axis=1)
        if basis.shape[1] + trial.shape[1] > width:
            # Retain both partners and rotate cached Hessian images at restart.
            retained = sqrt(2.) * np.concatenate((coefficients.real, coefficients.imag), axis=1)
            retained_device = jnp.asarray(retained)
            basis, images = basis @ retained_device, images @ retained_device
            rotated = retained.T @ metric @ retained
            metric = (rotated - rotated.T) * .5
            restarts += 1

        trial, norms = _orthogonalize_correction(basis, images, trial)
        norms = np.asarray(norms)
        usable = np.flatnonzero(norms > 64 * epsilon * max(1., float(np.max(norms))))
        usable = usable[:width-basis.shape[1]]
        if not usable.size:
            break
        trial = trial[:, usable] / norms[usable]
        matvec_count += trial.shape[1]
        extension, h_extension = _normalize_basis(trial, hessian(trial), epsilon)
        if extension.shape[1] == 0:
            break
        metric = _extend_metric(metric, basis, extension)
        basis = jnp.concatenate((basis, extension), axis=1)
        images = jnp.concatenate((images, h_extension), axis=1)

    return SMOGDResult(values, x, y, residuals, converged, iteration, matvec_count, restarts)
