"""Fixed-frequency imaginary-time response for molecular Coulomb RI.

The Laplace-cosine representation replaces the direct positive-frequency
weights by a fitted sum of exponentials over a certified gap interval.
The CD grid, static screening and retarded residues retain their existing
conventions. This dense prototype keeps the complete occupied-virtual RI
vertices.

The time/frequency construction is motivated by the space-time GW method
and GreenX. Here the time nodes are selected and fitted for the existing
CD frequencies.

- Wilhelm et al., J. Chem. Theory Comput. 17, 1662 (2021).
  DOI:10.1021/acs.jctc.0c01282.
- Azizi et al., Phys. Rev. B 109, 245101 (2024).
  DOI:10.1103/PhysRevB.109.245101.
"""

from dataclasses import replace
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .._memory import array_device, workspace_bytes
from ..integrals.molecular.density_fitting import unpack_factors
from .integrals import screen_restricted
from .outer_response import require_valid
from .screened import screened_w_selected


class ImaginaryTimeGrid(NamedTuple):
    """Fixed fit for positive CD frequencies and positive occupied-virtual gaps."""

    frequencies: Array
    times: Array
    transform: Array
    gap_min: float
    gap_max: float
    rtol: float
    derivative_rtol: float
    sampled_kernel_error: float
    sampled_derivative_error: float


def _kernel(gaps, frequencies):
    denominator = gaps**2 + frequencies**2
    return gaps/denominator, (frequencies**2-gaps**2)/denominator**2


def fit_imaginary_time_grid(frequencies, *, gap_min, gap_max, max_points=32,
                            rtol=1e-8, derivative_rtol=1e-6):
    """Select time nodes and fit the fixed-grid Laplace-cosine transform on the host.

    Fit the kernel and its gap derivative together. Error targets measure
    relative kernel error and gap times derivative error relative to the
    kernel. An independent interval grid checks the fit before returning
    it. Actual gap errors are checked again in the numerical response.
    """
    from scipy.linalg import qr

    if not jax.config.x64_enabled:
        raise ValueError("Enable JAX float64 for the imaginary-time grid")
    raw = np.asarray(frequencies)
    if (raw.ndim != 1 or not raw.size or np.iscomplexobj(raw)
            or not np.all(np.isfinite(raw) & (raw > 0))):
        raise ValueError("Supply a nonempty grid of finite positive CD frequencies")
    omega = raw.astype(np.float64)
    if not np.isfinite(gap_min) or not np.isfinite(gap_max) or not 0 < gap_min < gap_max:
        raise ValueError("The imaginary-time fit requires 0 < gap_min < gap_max")
    if not isinstance(max_points, Integral) or isinstance(max_points, bool) or max_points < 2:
        raise ValueError("max_points must be an integer >= 2")
    if not (0 < rtol < 1 and np.isfinite(derivative_rtol) and derivative_rtol > 0):
        raise ValueError("The imaginary-time kernel and derivative tolerances must be positive")

    gaps = np.geomspace(gap_min, gap_max, max(256, 8*max_points))[:, None]
    candidates = np.r_[0., np.geomspace(.012/gap_max, 34./gap_min, max(255, 8*max_points-1))]
    basis = np.exp(-gaps*candidates)
    design = np.vstack((basis, -gaps*candidates*basis))
    _, _, pivots = qr(design, mode="economic", pivoting=True)
    values, slopes = _kernel(gaps, omega)
    rhs = np.vstack((values, gaps*slopes))
    if not np.all(np.isfinite(rhs)) or not np.all(values > 0):
        raise ValueError("The requested gap and frequency ranges cannot be represented in float64")

    check = np.geomspace(gap_min, gap_max, max(2049, 16*max_points+1))[:, None]
    ref_value, ref_slope = _kernel(check, omega)
    for count in range(min(8, max_points), max_points+1):
        columns = pivots[:count]
        times = candidates[columns]
        coefficients = np.linalg.lstsq(design[:, columns], rhs, rcond=2e-13)[0]
        basis = np.exp(-check*times)
        values, slopes = basis@coefficients, (-times*basis)@coefficients
        value_error = float(np.max(np.abs(values-ref_value)/ref_value))
        slope_error = float(np.max(check*np.abs(slopes-ref_slope)/ref_value))
        if value_error <= rtol and slope_error <= derivative_rtol:
            return ImaginaryTimeGrid(jnp.asarray(omega), jnp.asarray(times), jnp.asarray(coefficients.T),
                                     gap_min, gap_max, rtol, derivative_rtol, value_error, slope_error)
    raise ValueError("Requested imaginary-time accuracy was not reached within max_points")


def _require_valid_time_fit(valid, error, label):
    if isinstance(valid, jax.core.Tracer):
        require_valid(valid, error, label)
    elif not bool(valid):
        raise ArithmeticError(f"{label} failed validation")


def rho_response_time_moments(screen_pairs, b_ov, grid):
    """Return negative auxiliary-space response moments in packed triangle order."""
    occupied, virtual = map(jnp.asarray, screen_pairs)
    vertices = jnp.asarray(b_ov)
    if (occupied.ndim != 1 or virtual.ndim != 1 or vertices.ndim != 3
            or vertices.shape[1:] != (occupied.size, virtual.size)):
        raise ValueError("Imaginary-time RI dimensions must match occupied and virtual energies")
    if any(x.dtype != jnp.float64 for x in (occupied, virtual, vertices)):
        raise ValueError("Imaginary-time response requires real float64 inputs")
    gaps = (virtual[None, :]-occupied[:, None]).reshape(-1)
    in_range = jnp.isfinite(gaps) & (gaps >= grid.gap_min) & (gaps <= grid.gap_max)
    _require_valid_time_fit(jnp.all(in_range), jnp.max(gaps, initial=0.), "imaginary-time gap range")

    # Guard invalid traced inputs without clipping the tangent at the
    # valid endpoints. Validation does not contribute to the physical JVP.
    safe_gaps = jnp.where(in_range, gaps, grid.gap_min)
    decay = jnp.exp(-.5*grid.times[:, None]*safe_gaps)
    check_gaps = jax.lax.stop_gradient(safe_gaps)
    exponential = jax.lax.stop_gradient(decay**2)
    def error(args):
        frequency, coefficients = args
        value, slope = _kernel(check_gaps, frequency)
        approximation = coefficients @ exponential
        gradient = (-grid.times*coefficients) @ exponential
        relative = jnp.max(jnp.abs(approximation-value)/value, initial=0.)
        scaled = jnp.max(check_gaps*jnp.abs(gradient-slope)/value, initial=0.)
        return jnp.maximum(relative/grid.rtol, scaled/grid.derivative_rtol)
    errors = jax.lax.map(error, (grid.frequencies, grid.transform))
    error_bound = jnp.max(errors)
    _require_valid_time_fit(jnp.isfinite(error_bound) & (error_bound <= 1.),
                            error_bound, "imaginary-time kernel accuracy")

    flat = vertices.reshape(vertices.shape[0], gaps.size)
    rows, cols = np.tril_indices(vertices.shape[0])
    def moment(scale):
        weighted = flat*scale
        gram = jnp.dot(weighted, weighted.T, precision="highest")
        return -4.*gram[rows, cols]
    return jax.lax.map(jax.checkpoint(moment), decay)


@jax.jit
def screen_restricted_imaginary_time(preparation, screen_pairs, grid):
    """Return exact static and fitted positive-frequency projected W for CD."""
    vertices = preparation["vertices"]
    plan = preparation["plan"]
    if plan.screening_config is not None:
        raise NotImplementedError("Imaginary-time response requires direct auxiliary-space screening")
    b_ov = vertices["b_ov"]
    zeros = jnp.zeros(1, dtype=grid.frequencies.dtype)
    if not vertices["b_mp"].size:
        return screen_restricted(preparation, screen_pairs, jnp.concatenate((zeros, grid.frequencies)))

    q, no, nv = b_ov.shape
    item = b_ov.dtype.itemsize
    # Charge the bank and a possible assembly copy, the runtime decay
    # validation and one dense transient of the lower-triangle projection.
    bank = grid.times.size*q*(q+1)//2
    extra = item*(2*bank+3*q*q+3*grid.times.size*no*nv)
    available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes+extra,
                                device=array_device(b_ov))
    imaginary_working = (plan.working_bytes if plan.imaginary_working_bytes is None
                         else plan.imaginary_working_bytes)
    per_frequency = max(1, imaginary_working//plan.frequency_batch)
    batch = min(plan.frequency_batch, available//per_frequency)
    if batch < 1:
        raise ValueError("Imaginary-time response exceeds the GW memory budget")
    bounded = replace(plan, frequency_batch=batch)

    static = screen_restricted(preparation, screen_pairs, zeros)
    moments = rho_response_time_moments(screen_pairs, b_ov, grid)

    def response(index):
        packed = jnp.dot(grid.transform[index], moments, precision="highest")
        return unpack_factors(packed[None], q)[0]

    dynamic = screened_w_selected(vertices["b_mp"], response,
                                   jnp.arange(grid.frequencies.size), bounded)
    return jnp.concatenate((static, dynamic), axis=0)
