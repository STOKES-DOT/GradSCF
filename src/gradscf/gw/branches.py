"""Shared pole ranking and host-only eta=0 seeds from Hermitian or secular solves.

This numerical branch selection is not a differentiable observable. It does
not replace the finite-eta CD equation or certify its global maximum-Z root.
"""
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gradscf._memory import DEFAULT_MAX_MEMORY_MB, workspace_bytes
from gradscf.solvers import EigenResponseConfig, EigenSolverConfig, solve_hermitian
from ._subspace import cluster_labels, complete_subspaces, solve_subspace_qp


def _pole_bath(energy, omega, sign):
    """Bath diagonal ordered by mode, then by Green orbital."""
    return (energy + omega[:, None] * sign).reshape(-1)


def _group_sum(values, groups):
    """Sum a sorted pole measure into fixed-size storage, allowing empty slots."""
    return jax.ops.segment_sum(values, groups, num_segments=values.size, indices_are_sorted=True)


def _leading_groups(values, weights, groups, totals, nbranches, *, weighted=True):
    """Rank whole projectors. RO reports bright centroids, host seeds all levels."""
    ranked, indices = jax.lax.top_k(totals, nbranches)
    sizes = _group_sum(jnp.ones(values.shape, dtype=int), groups)[indices]
    moments = _group_sum(values * weights if weighted else values, groups)[indices]
    mass = ranked if weighted else sizes
    present = mass > 0
    energies = moments / jnp.where(present, mass, 1.)
    return (jnp.where(present, energies, jnp.nan), ranked,
            jnp.where(present, sizes, 0), ranked[0] - ranked[1])


@jax.jit
def _dense_candidates(values, vectors, errors, gap_tol):
    """Reduce the stopped spectrum before copying diagnostics to the host."""
    order = jnp.argsort(values)
    values, errors, weights = values[order], errors[order], vectors[0, order]**2
    groups = cluster_labels(values, gap_tol + errors[:-1] + errors[1:])
    ranked = _leading_groups(values, weights, groups, _group_sum(weights, groups),
                             min(4, values.size), weighted=False)
    finite = jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(vectors)) & jnp.all(jnp.isfinite(errors))
    return (*ranked, jnp.max(errors), finite)


class PoleCandidates(NamedTuple):
    """Four leading groups per requested orbital, in descending weight order.

    Energies are group centroids in Hartree; weights are complete central
    projector weights, not individual vectors inside a degenerate group.
    Padding has energy NaN, weight zero and size zero.
    """
    energies: np.ndarray
    weights: np.ndarray
    sizes: np.ndarray


class PoleSeedResult(NamedTuple):
    """Arrays follow ``orbs``; invalid seeds are NaN and must not be used.

    ``weight_gap`` is dimensionless; ``pole_gap`` and ``residual_norms`` are
    in Hartree. Residuals are the maximum over the complete shared-solver
    spectrum for each orbital. Diagnostics remain available for invalid seeds.
    """
    orbs: tuple[int, ...]
    seeds: np.ndarray
    weights: np.ndarray
    candidates: PoleCandidates
    weight_gap: np.ndarray
    pole_gap: np.ndarray
    residual_norms: np.ndarray
    valid: np.ndarray


def _real_array(name, value):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array.astype(np.float64, copy=False)


def _pole_inputs(base_energy, mo_energy, nocc, poles, couplings, orbs,
                 limit, gap_tol, *, secular=False, **thresholds):
    arguments = (base_energy, mo_energy, nocc, poles, couplings, orbs,
                 limit, gap_tol, thresholds)
    if any(isinstance(value, jax.core.Tracer) for value in jax.tree.leaves(arguments)):
        raise TypeError("pole_seeds is host-only; construct numerical seeds outside JIT and AD")
    if not jax.config.x64_enabled:
        raise ValueError("pole_seeds requires JAX float64 enabled")
    if secular:
        # Charge the supplied expansion and linear scratch before host transfer.
        n = np.size(mo_energy)
        words = 2*np.size(couplings) + 48*n*np.size(poles) + 12*n
        if 8*words > workspace_bytes(limit, device="cpu"):
            raise ValueError("Secular seeds exceed max_memory")
    base = _real_array("base_energy", base_energy)
    energy = _real_array("mo_energy", mo_energy)
    omega = _real_array("poles", poles)
    coupling = np.asarray(couplings)
    if base.ndim != 1 or base.size < 2:
        raise ValueError("base_energy must have shape (nmo,) with nmo >= 2")
    if energy.shape != base.shape:
        raise ValueError("mo_energy must have the same (nmo,) shape as base_energy")
    nmo = base.size
    if not isinstance(nocc, Integral) or isinstance(nocc, bool) or not 0 < nocc < nmo:
        raise ValueError("nocc must be an integer with nonempty occupied and virtual spaces")
    if omega.ndim != 1 or not omega.size or np.any(omega <= 0):
        raise ValueError("poles must be a nonempty vector of positive frequencies")
    if coupling.shape != (omega.size, nmo, nmo):
        raise ValueError("couplings must have shape (npole,nmo,nmo)")
    # Validate one panel at a time without a second (npole,nmo,nmo) tensor.
    scale, asymmetry = 1., 0.
    for p in range(nmo):
        left = _real_array("couplings", coupling[:, :, p])
        right = _real_array("couplings", coupling[:, p, :])
        scale = max(scale, float(np.max(abs(left))))
        asymmetry = max(asymmetry, float(np.max(abs(left-right))))
    if asymmetry > 64*np.finfo(np.float64).eps*scale:
        raise ValueError("couplings must be symmetric in their real MO-pair indices")
    for name, value in dict(gap_tol=gap_tol, **thresholds).items():
        if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    from .g0w0 import _requested_orbitals
    try:
        selected = _requested_orbitals(orbs, nmo)
    except TypeError as error:
        raise ValueError("orbs must contain distinct in-range integer indices") from error
    return base, energy, omega, coupling, selected


def pole_seeds(base_energy, mo_energy, nocc, poles, couplings, *, orbs=None,
               max_dense=2048, gap_tol=1e-10, weight_tol=1e-8):
    """Select isolated largest-weight groups of a real restricted eta=0 model.

    ``base_energy`` already includes the static correction, epsilon_p+delta_v.
    ``mo_energy`` contains the G pole energies, with the first ``nocc`` occupied.
    Positive ``poles`` and symmetric real ``couplings`` of shape (npole,nmo,nmo)
    use the convention returned by :func:`gradscf.gw.poles.rpa_pole_expansion`.
    No extra exchange or spin factor is added here.

    For orbital p, the arrowhead diagonal is (base_p, epsilon_m+s_m*Omega_nu),
    with s=-1 occupied/+1 virtual, and vertices C_nu,mp/sqrt(2*Omega_nu).
    The squared central projection is its eta=0 spectral weight. Adjacent
    eigenvalues within ``gap_tol`` plus their measured residuals form a group;
    its complete projector weight is summed before ranking. The selected
    group must be a singleton, separated from every bath pole and from the
    next group in weight by ``weight_tol``. Otherwise ``valid`` is false.

    Eager host orchestration only: JIT/AD tracers are rejected and JAX float64
    must be enabled. The dense dimension 1+npole*nmo is checked before assembly.
    The shared dense primal uses a 1e-10 Eh residual gate; only its stopped
    raw diagnostics are used. All outputs follow requested ``orbs`` (all by
    default). Use accepted seeds in the existing nonlinear QP driver; finite
    eta, geometry continuation, open shells and periodic systems need their
    own validation. Individual canonical MO branches are assumed defined.
    """
    base, energy, omega, coupling, selected = _pole_inputs(
        base_energy, mo_energy, nocc, poles, couplings, orbs, max_dense, gap_tol, weight_tol=weight_tol)
    nmo = base.size
    coupling = coupling.astype(np.float64, copy=False)
    if not isinstance(max_dense, Integral) or isinstance(max_dense, bool) or max_dense < 1:
        raise ValueError("max_dense must be a positive integer")
    dimension = 1+omega.size*nmo
    if dimension > max_dense:
        raise ValueError(f"Pole arrowhead dimension {dimension} exceeds max_dense={max_dense}")

    count = len(selected)
    seeds, weights = np.full(count, np.nan), np.full(count, np.nan)
    weight_gap, pole_gap, residuals = (np.full(count, np.nan) for _ in range(3))
    candidates = PoleCandidates(np.full((count, 4), np.nan), np.zeros((count, 4)),
                                np.zeros((count, 4), dtype=int))
    valid = np.zeros(count, dtype=bool)
    sign = np.where(np.arange(nmo) < nocc, -1., 1.)
    bath = _pole_bath(energy, omega, sign)
    scale = np.sqrt(2*omega)[:, None]
    config = EigenSolverConfig(method="dense", nroots=dimension, max_dense=int(max_dense), atol=1e-10)
    response = EigenResponseConfig(target="subspace")
    for row, p in enumerate(selected):
        matrix = np.diag(np.r_[base[p], bath])
        matrix[0, 1:] = matrix[1:, 0] = (coupling[:, :, p]/scale).ravel()
        solved = solve_hermitian(jax.lax.stop_gradient(jnp.asarray(matrix)), config=config, response=response)
        levels, masses, sizes, margin, residuals[row], finite = jax.device_get(_dense_candidates(
            solved.raw_values, solved.raw_vectors, solved.raw_residual_norms, gap_tol))
        if not finite:
            continue
        for target, data in zip(candidates, (levels, masses, sizes)):
            target[row, :levels.size] = data
        value, weights[row], size = levels[0], masses[0], sizes[0]
        weight_gap[row] = margin
        pole_gap[row] = np.min(abs(value-bath))
        valid[row] = (np.all(np.asarray(solved.converged)) and np.all(np.asarray(solved.raw_present))
                      and size == 1 and weight_gap[row] > weight_tol
                      and pole_gap[row] > gap_tol+residuals[row])
        if valid[row]:
            seeds[row] = value
    return PoleSeedResult(selected, seeds, weights, candidates, weight_gap, pole_gap, residuals, valid)


class DominantPoleSeedResult(NamedTuple):
    """Host seeds in requested orbital order, with NaN for rejected roots.

    weight_gap is a conservative lower estimate against all competing groups.
    residual_norms and pole_gap (Ha) refer to the selected root alone.
    intervals_solved counts intervals examined, including any too close
    to a pole to resolve on a float64 grid.
    """
    orbs: tuple[int, ...]
    seeds: np.ndarray
    weights: np.ndarray
    weight_gap: np.ndarray
    pole_gap: np.ndarray
    residual_norms: np.ndarray
    valid: np.ndarray
    intervals_solved: np.ndarray


def dominant_pole_seeds(base_energy, mo_energy, nocc, poles, couplings, *, orbs=None,
                        gap_tol=1e-10, weight_tol=1e-8, max_memory=DEFAULT_MAX_MEMORY_MB):
    """Find isolated dominant eta=0 roots from explicit real RPA pole data.

    Same vertex convention as pole_seeds. Only an isolated winner is sought.
    Working storage is linear in the bath length per orbital, in addition to
    the supplied pole expansion. The worst case still visits every interval.
    Dense RPA data preparation is outside this helper. The memory estimate
    includes input conversion, validation and scalar-solver scratch.
    Use the returned valid seeds to initialize a fresh finite-eta CD solve.
    As for pole_seeds, JAX float64 is required and tracers are rejected.
    """
    from ._secular import dominant_root

    base, energy, omega, coupling, selected = _pole_inputs(
        base_energy, mo_energy, nocc, poles, couplings, orbs,
        max_memory, gap_tol, weight_tol=weight_tol, secular=True)
    signs = np.where(np.arange(base.size) < nocc, -1., 1.)
    bath = _pole_bath(energy, omega, signs)
    if not np.isfinite(bath).all():
        raise ValueError("Nonfinite bath energies")
    distinct, index = np.unique(bath, return_inverse=True)
    scale = np.sqrt(2.) * np.sqrt(omega)[:, None]
    results = []
    for p in selected:
        vertices = coupling[:, :, p].astype(np.float64, copy=False) / scale
        results.append(dominant_root(base[p], distinct, index, vertices.ravel(),
                                     gap_tol, weight_tol))
    return DominantPoleSeedResult(selected, *map(np.asarray, zip(*results)))


def subspace_qp(static, mo_energy, nocc, poles, couplings, *, orbs, eta=1.e-3,
                gap_tol=1.e-6, initial_guess=None, max_memory=DEFAULT_MAX_MEMORY_MB):
    """Fixed-G/W molecular Dyson block for explicit real dRPA pole data.

    Supply the full symmetric MO matrix diag(e) + exchange - V_mf, sorted
    reference energies e, and the signed couplings of rpa_pole_expansion.
    Request a complete occupied or virtual cluster in ascending MO order.
    For a collinear calculation supply one spin frame and its couplings
    to the joint charge modes. Energies and widths are in Hartree.

    The extra projected_weight field is the normalized central spectral
    mass in a Lorentzian window of half-width 2*eta about each root.
    Overlapping windows must not be added. The weight field retains the
    local inverse Dyson slope. This diagnostic is host-only.
    Inspect converged and projected_residual before using roots as trial
    energies. Columns of vectors belong to different frequencies. Do not
    substitute them for the orthonormal reference or differentiate the
    numerical search. The molecular evGW driver owns the live response.
    """
    from .qp import _qp_config
    from .spectral import projected_weight

    if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves((static, initial_guess))):
        raise TypeError("subspace_qp is a numerical seed outside JIT and AD")
    h = _real_array("static", static)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.allclose(h, h.T, atol=1.e-12, rtol=0.):
        raise ValueError("static must be a symmetric MO matrix")
    _, e, omega, c, selected = _pole_inputs(
        np.diag(h), mo_energy, nocc, poles, couplings, orbs, max_memory, gap_tol, eta=eta)
    if np.any(np.diff(e) < 0.) or e[nocc] <= e[nocc-1]:
        raise ValueError("Require sorted energies with a positive occupation gap")
    groups, = complete_subspaces(e[None], selected, gap_tol)
    if groups != (selected,) or selected[0] < nocc <= selected[-1]:
        raise ValueError("Select one complete occupied or virtual cluster in ascending order")
    k = len(selected)
    if initial_guess is not None:
        initial_guess = _real_array("initial_guess", initial_guess)
        if initial_guess.shape != (k,):
            raise ValueError("initial_guess must match the selected cluster")
    words = 2*c.size + (16*k+32)*e.size*omega.size + 32*k*k
    if 8*words > workspace_bytes(max_memory, device="cpu"):
        raise ValueError("Projected Dyson workspace exceeds max_memory")
    with jax.default_device(jax.devices("cpu")[0]):
        sign = np.where(np.arange(e.size) < nocc, -1., 1.)
        bath = jnp.asarray(_pole_bath(e, omega, sign))
        ordered = bath-1j*eta*jnp.tile(jnp.asarray(sign), omega.size)
        vertex = jnp.asarray((c[:, :, selected]/np.sqrt(2*omega[:, None, None])).reshape(-1, k))

        def correlation(w):
            return vertex.T @ (vertex/(w-ordered)[:, None])

        block = jnp.asarray(h[np.ix_(selected, selected)])
        energy = jnp.asarray(e[list(selected)])
        result = solve_subspace_qp(energy, block-jnp.diag(energy), jnp.zeros_like(block),
            correlation, config=_qp_config(1.e-10, 100), occupied=selected[0] < nocc,
            initial_guess=None if initial_guess is None else jnp.asarray(initial_guess))
        # A positive spectral measure needs a common retarded argument for
        # every bath level. The time-ordered signs only enter the root solve.
        result["projected_weight"] = jax.lax.map(
            lambda w: projected_weight(block, bath, vertex, w, 2*eta), result["roots"])
        return result


__all__ = ["PoleCandidates", "PoleSeedResult", "pole_seeds", "subspace_qp",
           "DominantPoleSeedResult", "dominant_pole_seeds"]
