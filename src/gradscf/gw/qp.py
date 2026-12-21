"""Quasiparticle equation solver with implicit differentiation.

The quasiparticle energy e_p^QP is a nonlinear (Dyson) solution of

    f(w) = w - e_p^mf - [ Re Sigma_p(w) + v^x_pp - v^mf_pp ] = 0

The molecular default ranks finite-width graphical crossings, then
uses a bounded Newton solve of the physical CD equation. The secular
path uses zero-width anchors. Plain callable equations without a pole
representation use Newton with a line search.

Two differentiation modes are provided:

- ``implicit`` (default): the roots are differentiated through the
  implicit function theorem,

      d e_p^QP / d theta = -(df_p/dtheta) / (df_p/dw)

  where df_p/dw = 1 - d(Re Sigma_p)/dw is the inverse quasiparticle
  renormalization factor 1/Z. A custom JVP differentiates the residual at the
  converged roots; its transpose supplies the VJP. The forward trajectory is
  not differentiated.

- ``explicit``: differentiates through the chosen forward iterations via a
  static-length ``lax.scan`` (useful for cross-checking the implicit rule
  on small systems). ``unrolled`` remains a legacy alias.

The pole-selection mask in the self-energy is piecewise constant.
A branch change can invalidate a frequency derivative even when an
iteration reaches a small residual. Inspect the per-orbital status.

The implicit backward rule rejects unconverged roots and singular/nonfinite
df/dw (Z diverging near satellite structures), including under JIT. JAX
wraps runtime callback errors in its backend exception when compiled.

References
----------
- L. Hedin, Phys. Rev. 139, A796 (1965). DOI:10.1103/PhysRev.139.A796
- M. S. Hybertsen and S. G. Louie, "Electron correlation in semiconductors
  and insulators: Band gaps and quasiparticle energies", Phys. Rev. B 34,
  5390 (1986). DOI:10.1103/PhysRevB.34.5390 (Dyson equation for QP states)
- Implicit differentiation convention follows the project-wide
  ``SCFDifferentiationConfig`` pattern in ``gradscf.scf.autodiff``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .._memory import DEFAULT_MAX_MEMORY_MB
from ._qp_anchor import QPAnchor, secular_anchor
from ._graphical import GraphicalRoots, grid_options, upward_crossings
from .self_energy import _batched_molecular_cd, sigma_cd
from ..solvers.nonlinear import ScalarRootConfig, solve_scalar_roots

_DFDW_MIN = 1e-10
_TOL = 1e-6
_MAXITER = 100
_STEP_CAP = 0.05
# Memory threshold (bytes) above which the orbital batch is evaluated with
# a sequential lax.map instead of vmap (see gradscf.gw.self_energy).
_BATCH_MEM_LIMIT = 1 << 31


def _projected_molecular_residue(shared):
    # An outer vmap turns per-pole cond into select and evaluates inactive
    # solves. Keep the direct molecular path sequential over external QPs;
    # the bounded resolvent and periodic contractions retain their batching.
    plan = shared.get("execution_plan")
    return (shared.get("resolvent_data") is None and shared.get("q0") is None
            and not shared.get("conjugate", False)
            and (plan is None or plan.projected_residue))


@dataclass(frozen=True)
class SecularPath:
    """Track an isolated molecular anchor through a quadratic eta schedule.

    Only the converged root at the requested eta enters the implicit rule.
    Local isolation tests do not guarantee a globally dominant finite-width
    peak. Compare resolutions when a competing pole is close.
    With adaptive=True, try the target width first and retry only failed
    lanes with valid zero-width anchors. The stopped anchor.retried mask
    records those attempts, including retries that fail.
    """
    steps: int = 8
    adaptive: bool = False

    def __post_init__(self):
        if isinstance(self.steps, bool) or not isinstance(self.steps, Integral) or self.steps < 2:
            raise ValueError("SecularPath steps must be an integer >= 2")
        if not isinstance(self.adaptive, bool):
            raise TypeError("SecularPath adaptive must be a bool")


@dataclass(frozen=True)
class QPScan:
    """Optional targeted search for extra positive-slope Dyson roots.

    Probe a uniform grid within ``half_width`` Ha of the continuation target
    or on-shell estimate for lanes with multiple roots, no accepted root or
    a best Z below the threshold. Refine at most ``max_brackets`` upward
    crossings per lane. Overflow invalidates a weight-based selection.
    A finite grid cannot certify that every spectral peak has been found.

    With ``adaptive=True``, try only the primary seed on regular, high-weight
    lanes. Use ``points=None`` to keep the fallback seeds without a grid.
    Adaptive search requires largest_weight and can miss competing roots.

    For graphical search, set only the grid width, point count and number
    retained. All requested lanes use the mean-field center and weight ranking.
    """

    half_width: float = 0.12
    points: int | None = 65
    max_brackets: int = 8
    weight_threshold: float = 0.5
    adaptive: bool = False

    def __post_init__(self):
        if not isfinite(self.half_width) or self.half_width <= 0:
            raise ValueError("half_width must be positive and finite")
        if not isfinite(self.weight_threshold) or self.weight_threshold < 0:
            raise ValueError("weight_threshold must be nonnegative and finite")
        if not isinstance(self.adaptive, bool):
            raise TypeError("adaptive must be a bool")
        if self.points is None:
            if not self.adaptive:
                raise ValueError("points=None requires adaptive=True")
        elif not isinstance(self.points, Integral) or self.points < 2:
            raise ValueError("points must be an integer >= 2")
        if (isinstance(self.max_brackets, bool) or not isinstance(self.max_brackets, Integral)
                or self.max_brackets < 1 or (self.points is not None and self.max_brackets >= self.points)):
            raise ValueError("max_brackets must be a positive integer smaller than points")


def validate_qp_selection(policy, root_scan):
    if policy not in ("nearest_on_shell", "largest_weight"):
        raise ValueError("qp_policy must be 'nearest_on_shell' or 'largest_weight'")
    if root_scan is not None and not isinstance(root_scan, QPScan):
        raise TypeError("qp_scan must be a QPScan or None")
    if root_scan is not None and root_scan.adaptive and policy != "largest_weight":
        raise ValueError("Adaptive QP search requires qp_policy='largest_weight'")


class QPCandidates(NamedTuple):
    """Stopped diagnostics per orbital, with a final trial axis on the first four fields.

    Secular and graphical solves record one corrected root. For other methods
    the six original seeds precede optional scan slots. Skipped trials have
    NaN energies, residuals and weights with valid=False. Only one representative
    of each accepted root has valid=True. selected_index is -1 for a failed or
    ambiguous selection. truncated records overflow of the scan bracket budget.
    """

    energies: Array
    residuals: Array
    weights: Array
    valid: Array
    selected_index: Array
    ambiguous: Array
    scanned: Array
    truncated: Array

    def tracks(self, previous: QPCandidates, *, max_shift: float) -> Array:
        """Check local branch continuity for matched orbitals, e.g. before FD.

        Require a mutual unique nearest energy match within max_shift (Ha).
        This is a diagnostic for a small displacement, not orbital matching
        or evidence of continuity at every point between the two samples.
        """
        if not isfinite(max_shift) or max_shift <= 0:
            raise ValueError("max_shift must be positive and finite")
        if self.selected_index.shape != previous.selected_index.shape:
            raise ValueError("Branch tracking requires matching orbital shapes")

        def matches(source, dest):
            index = source.selected_index[..., None]
            center = jnp.take_along_axis(source.energies, jnp.maximum(index, 0), axis=-1)
            distance = jnp.where(dest.valid, jnp.abs(dest.energies - center), jnp.inf)
            closest = jnp.min(distance, axis=-1)
            return ((source.selected_index >= 0) & (closest <= max_shift)
                    & (jnp.argmin(distance, axis=-1) == dest.selected_index)
                    & ((distance == closest[..., None]).sum(axis=-1) == 1))

        return matches(self, previous) & matches(previous, self)


class QPRootResult(NamedTuple):
    """Selected fixed-G/W roots and stopped numerical selection diagnostics.

    ``candidate_count`` counts distinct positive-slope roots found from the
    tested seeds and scan brackets. ``branch_valid`` certifies an unambiguous
    selection among those candidates, not a global main spectral peak.
    The finite-eta frequency derivative supplies a formal local Z.
    ``drpa_retried`` marks projected winners that needed a full-grid CD retry.
    """
    roots: Array
    residual: Array
    converged: Array
    weight: Array
    on_shell: Array | None
    linearized: Array | None
    candidate_count: Array
    branch_valid: Array
    candidates: QPCandidates | None = None
    anchor: QPAnchor | GraphicalRoots | None = None
    cd_point: tuple[Array, Array] | None = None
    drpa_retried: Array | None = None


def _distinct(roots, valid, tolerance):
    """One representative per root and orbital, in numerical seed order."""
    index = jnp.arange(roots.shape[0])
    earlier = index[:, None] > index[None, :]
    same = jnp.abs(roots[:, None] - roots[None, :]) <= tolerance
    return valid & ~jnp.any(same & earlier[:, :, None] & valid[None], axis=1)


def _scan_brackets(function, masked_function, center, enabled, options):
    """Identify upward crossings. An interval supplies seeds, never a certificate."""
    grid = center + jnp.linspace(-options.half_width, options.half_width,
                                 options.points, dtype=center.dtype)[:, None]

    def evaluate(w):
        if masked_function is None:
            return function(w)
        return masked_function(w, enabled)

    values = jax.lax.cond(jnp.any(enabled), lambda: jax.lax.map(evaluate, grid),
                          lambda: jnp.zeros_like(grid))
    lo, hi = values[:-1], values[1:]
    last = jnp.arange(lo.shape[0])[:, None] == lo.shape[0]-1
    crossing = enabled & upward_crossings(lo, hi, last)
    # The grid is uniform. Smaller positive grid slopes suggest larger weights.
    score, index = jax.lax.top_k(jnp.where(crossing, lo-hi, -jnp.inf).T,
                                 options.max_brackets)
    lower = jnp.take_along_axis(grid, index.T, axis=0)
    upper = jnp.take_along_axis(grid, index.T+1, axis=0)
    return (lower, upper, jnp.isfinite(score.T)), crossing.sum(0) > options.max_brackets


def solve_quasiparticle_roots(function, reference, *, initial_guess=None,
                             target=None, config=None, scan=False, masked_function=None,
                             policy="nearest_on_shell", root_scan=None):
    """Select a positive-slope root of each independent, fixed-G/W equation.

    The numerical method refines up to six seeds. An optional QPScan supplies
    additional brackets on ambiguous or weak lanes. Rank accepted roots by
    distance to on-shell (default) or by largest local Z. A supplied target
    always takes precedence for continuation. No finite search certifies a
    global maximum. Distinct ties fail the branch check.

    `scan=True` differentiates the finite iteration trajectory. For implicit
    JVP/VJP on an isolated physical branch use solve_qp_batch.
    """
    validate_qp_selection(policy, root_scan)
    cfg = ScalarRootConfig() if config is None else config
    reference = jnp.asarray(reference)
    if not jnp.issubdtype(reference.dtype, jnp.floating):
        raise ValueError("QP reference must have a real floating dtype")
    initial = reference if initial_guess is None else jnp.asarray(initial_guess)
    if (reference.ndim != 1 or initial.shape != reference.shape
            or jnp.iscomplexobj(initial)):
        raise ValueError('QP references and seeds must have equal real vector shapes')
    f0, slope0 = jax.jvp(function, (reference,), (jnp.ones_like(reference),))
    on_shell = reference-f0
    usable = jnp.isfinite(slope0) & (jnp.abs(slope0) >= cfg.slope_floor)
    linearized = reference-f0/jnp.where(usable, slope0, 1.)
    linearized = jnp.where(usable & jnp.isfinite(linearized), linearized, reference)
    on_shell_seed = jnp.where(jnp.isfinite(on_shell), on_shell, reference)
    preference = on_shell_seed if target is None else jnp.asarray(target)
    if preference.shape != reference.shape or jnp.iscomplexobj(preference):
        raise ValueError('QP continuation target must match the real reference vector')
    preference = preference.astype(on_shell_seed.dtype)
    seeds = jnp.stack((initial, reference, on_shell_seed, linearized,
                       reference-cfg.step_cap, reference+cfg.step_cap))
    tolerance = max(cfg.ftol, cfg.xtol)

    # The second seed must agree in the candidate search and its AD replay.
    seconds = seeds + 1e-4

    def refine(seed, second, enabled=None, *, replay=False):
        equation, masked = function, masked_function
        if enabled is not None:
            def equation(w):
                r = function(w) if masked_function is None else masked_function(w, enabled)
                return jnp.where(enabled, r, 0.)
            if masked_function is not None:
                masked = lambda w, active: masked_function(w, active & enabled)
        solved = solve_scalar_roots(equation, seed, x1=second, config=cfg, scan=replay,
                                    masked_function=masked)
        residual, slope = jax.jvp(equation, (solved.roots,), (jnp.ones_like(seed),))
        valid = (solved.converged & jnp.isfinite(solved.roots) & jnp.isfinite(residual)
                 & (jnp.abs(residual) < cfg.ftol) & jnp.isfinite(slope)
                 & (slope >= cfg.slope_floor))
        return solved.roots, residual, slope, valid

    def masked_trial(args, *, bracket=False):
        left, right, enabled = args
        # Avoid evaluating skipped seeds on poles even for unmasked functions.
        def run():
            root, residual, slope, valid = refine(jnp.where(enabled, left, reference),
                                                  jnp.where(enabled, right, reference), enabled)
            if bracket:
                valid &= (root >= left-tolerance) & (root <= right+tolerance)
            values = (jnp.where(enabled, x, jnp.nan) for x in (root, residual, slope))
            return (*values, valid & enabled)

        empty = jnp.full_like(reference, jnp.nan)
        return jax.lax.cond(jnp.any(enabled), run, lambda: (empty, empty, empty, enabled))

    if root_scan is not None and root_scan.adaptive and target is None:
        # A local Z above half is suggestive of a dominant pole, but finite
        # broadening precludes a global guarantee. Retain the full search near
        # a tie, a singular reference, or a poor linearized prediction.
        threshold = max(.5, root_scan.weight_threshold) + 1e-6

        def try_seed(enabled, index):
            trial = masked_trial((seeds[index], seconds[index], enabled))
            root, _, slope, valid = trial
            strong = (valid & jnp.isfinite(on_shell) & (slope >= 1.) & (threshold * slope < 1.)
                      & (slope0 >= 1.) & (threshold * slope0 < 1.)
                      & (jnp.abs(root - linearized) <= cfg.step_cap))
            return jnp.where(index == 0, ~strong, enabled), trial

        _, trials = jax.lax.scan(try_seed, jnp.ones_like(reference, dtype=bool),
                                 jnp.arange(len(seeds)))
    else:
        trials = jax.lax.map(lambda pair: refine(*pair), (seeds, seconds))
    scanned = truncated = jnp.zeros_like(reference, dtype=bool)
    use_grid = root_scan is not None and root_scan.points is not None
    if use_grid:
        roots, _, slopes, valid = trials
        single = _distinct(roots, valid, tolerance).sum(0) == 1
        strong = jnp.any(valid & (root_scan.weight_threshold * slopes <= 1.), axis=0)
        scanned = ~single | ~strong
        brackets, truncated = _scan_brackets(function, masked_function, preference,
                                              scanned, root_scan)

        extra = jax.lax.map(partial(masked_trial, bracket=True), brackets)
        trials = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), trials, extra)

    if scan:
        # Selection is discrete. Backpropagating even a zero cotangent
        # through a discarded pole can otherwise produce NaN (0 * inf).
        trials = jax.tree.map(jax.lax.stop_gradient, trials)
    roots, residuals, slopes, valid = trials
    found = jnp.any(valid, axis=0)
    finite = jnp.isfinite(slopes) & (jnp.abs(slopes) >= cfg.slope_floor)
    weights = jnp.where(finite, 1/jnp.where(finite, slopes, 1.), jnp.nan)
    by_weight = policy == "largest_weight" and target is None
    scores = -weights if by_weight else jnp.abs(roots-preference)
    scores = jnp.where(valid, scores, jnp.inf)
    best = jnp.argmin(scores, axis=0)
    # Preserve a useful failed iterate when no candidate is acceptable.
    primary = residuals[:len(seeds)]
    fallback = jnp.argmin(jnp.where(jnp.isfinite(primary), jnp.abs(primary), jnp.inf), axis=0)
    best = jnp.where(found, best, fallback)
    columns = jnp.arange(reference.size)
    score = jnp.where(found, scores[best, columns], 0.)
    # Weight differences are dimensionless, unlike distances in Hartree.
    tie_tol = 1e-6 * jnp.maximum(1., jnp.abs(score)) if by_weight else cfg.xtol
    selected = roots[best, columns]
    duplicate = jnp.abs(roots - selected) <= tolerance
    tied = jnp.any(valid & ~duplicate & (jnp.abs(scores-score) <= tie_tol), axis=0)
    # Preserve the exact winning iterate even when a previous seed found
    # the same root to within tolerance.
    unique = _distinct(roots, valid & ~duplicate, tolerance).at[best, columns].set(found)
    count = jnp.sum(unique, axis=0, dtype=jnp.int32)
    branch = found & ~tied & jnp.isfinite(preference)
    # A pole at the reference makes on-shell ranking undefined. Implicit
    # weight/continuation selection depends only on the regular final root.
    # Explicit AD also needs a differentiable seed trajectory.
    if scan or (target is None and not by_weight):
        branch &= jnp.isfinite(on_shell)
    if by_weight:
        branch &= ~truncated
    selected_residual = residuals[best, columns]
    selected_weight = weights[best, columns]
    if scan:
        # Replay only the winning finite trajectory for explicit JVPs/VJPs.
        # The scalar equations are independent, so each lane can choose
        # its own seed or pair of grid endpoints.
        first = jnp.concatenate((seeds, brackets[0])) if use_grid else seeds
        second = jnp.concatenate((seconds, brackets[1])) if use_grid else seconds
        start, end = first[best, columns], second[best, columns]
        replayed, selected_residual, slope, ok = refine(start, end, replay=True)
        branch &= ok & (jnp.abs(replayed - selected) <= tolerance)
        selected = replayed
        if use_grid:
            # A grid point can hit a root exactly. Newton can then stop
            # before the tangent has converged. Polish the accepted grid
            # root by one differentiable Newton step, keeping both guards.
            step = selected_residual / jnp.where(ok, slope, 1.)
            polish = branch & (best >= len(seeds)) & (jnp.abs(step) < cfg.xtol)
            candidate = replayed - step
            polish &= (candidate >= start-tolerance) & (candidate <= end+tolerance)
            selected = jnp.where(polish, candidate, replayed)
            selected_residual, slope = jax.jvp(function, (selected,), (jnp.ones_like(selected),))
            ok &= ((jnp.abs(selected_residual) < cfg.ftol) & jnp.isfinite(slope)
                   & (slope >= cfg.slope_floor))
            branch &= ok
        selected_weight = jnp.where(ok, 1/jnp.where(ok, slope, 1.), jnp.nan)
        roots = roots.at[best, columns].set(selected)
        residuals = residuals.at[best, columns].set(selected_residual)
        weights = weights.at[best, columns].set(selected_weight)

    candidates = QPCandidates(roots.T, residuals.T, weights.T, unique.T,
                              jnp.where(branch, best, -1), tied, scanned, truncated)
    return QPRootResult(selected, selected_residual, branch,
                        selected_weight, on_shell, linearized, count, branch,
                        jax.tree.map(jax.lax.stop_gradient, candidates))


def qp_residual(omega: Array, e_mf: Array, delta_v: Array, ctx: dict) -> Array:
    """Dyson residual f(w) = w - e_mf - Re Sigma_p(w) - delta_v (real)."""
    sigma = sigma_cd(omega, ctx)
    return omega - e_mf - (jnp.real(sigma) + delta_v)


def sigma_cd_batch(omega: Array, shared: dict, stacked: dict, *, active=None) -> Array:
    """Independent QP lanes with representation-specific, live PyTree vertices."""
    if "wac" in stacked:
        from ._wac import sigma
        frame = stacked["wac"]
        stacked = {key: value for key, value in stacked.items() if key != "wac"}
        if not shared["wac"].verify:
            return sigma(omega, shared, stacked, frame, active)
    stacked = {"p_index": jnp.arange(omega.size), **stacked}
    plan = shared.get("execution_plan")
    if "ri_panel" in shared or "shifted" in shared or (plan is not None and plan.retarded_batch_size
                               and "wmn_static" in stacked and _projected_molecular_residue(shared)):
        return _batched_molecular_cd(omega, shared, stacked, active)
    def evaluate(w, local):
        ctx = {**shared, **local}
        p = local.get("p_index")
        if p is not None and "del_w_static" in shared:
            ctx["del_w_static"] = shared["del_w_static"][p]
        if "del_w" in local and "q0" in shared:
            ctx["q0"] = {**shared["q0"], "p_index": p}
        return sigma_cd(w, ctx)
    naux = stacked["b_pm"].shape[1] if "b_pm" in stacked else 0
    sequential = ("transition" in shared or _projected_molecular_residue(shared)
                  or omega.size*naux*naux*32 > _BATCH_MEM_LIMIT)
    if active is not None:
        # A scalar conditional in a sequential map actually skips the
        # retarded solves. An outer vmap can execute both branches.
        def evaluate_active(args):
            w, local, enabled = args
            return jax.lax.cond(enabled, lambda: evaluate(w, local),
                                lambda: jnp.zeros((), dtype=jnp.complex128))
        return jax.lax.map(evaluate_active, (omega, stacked, active))
    if sequential:
        return jax.lax.map(lambda args: evaluate(*args), (omega, stacked))
    return jax.vmap(evaluate)(omega, stacked)


def qp_residual_batch(omega, e_mf, delta_v, shared, stacked, *, active=None):
    """The same Dyson residual for factor and conventional Coulomb products."""
    return omega-e_mf-delta_v-jnp.real(sigma_cd_batch(omega, shared, stacked, active=active))


def _df_dw_batch(root, e_mf, delta_v, shared, stacked):
    """Each QP lane depends only on its own frequency; this JVP is diagonal."""
    return jax.jvp(lambda w: qp_residual_batch(w, e_mf, delta_v, shared, stacked),
                   (root,), (jnp.ones_like(root),))[1]


@jax.custom_jvp
def _checked_trajectory(root, valid):
    """Keep failed forward diagnostics but reject AD of a scratch trajectory."""
    return root


@_checked_trajectory.defjvp
def _checked_trajectory_jvp(primals, tangents):
    root, valid = primals
    jax.lax.cond(jnp.all(valid), lambda: None, lambda: jax.debug.callback(
        _raise_invalid_implicit_gradient, valid, jnp.ones_like(root)))
    return root, tangents[0]


def _cd_point(w, shared, stacked, active=None):
    """Evaluate complex self-energy and real Dyson slope in one pass."""
    def sigma(x):
        return sigma_cd_batch(x, shared, stacked, active=active)
    value, derivative = jax.jvp(sigma, (w,), (jnp.ones_like(w),))
    return value.astype(jnp.complex128), 1.-jnp.real(derivative)


def _correct_cd(anchor, e_mf, delta_v, shared, stacked, cfg, *, scan=False):
    """Follow an isolated pole-model winner into the requested CD model."""
    reference = e_mf
    masked = reference.size > 1 and _projected_molecular_residue(shared)
    # Invalid anchors use finite scratch values only. They can never pass.
    start = jnp.where(anchor.valid, anchor.energy, reference)
    radius = anchor.radius if isinstance(anchor, GraphicalRoots) else anchor.pole_gap
    # Evaluate F and F' together. A lane drops out as soon as it passes
    # both tolerances or would leave the isolated branch. Keep the final
    # evaluated values so the solver never repeats a CD solve to accept x.
    def advance(state):
        k, x, sigma, slope, active, converged, small_step = state
        value, df = _cd_point(x, shared, stacked, active if masked else None)
        fx = x-e_mf-delta_v-value.real
        sigma = jnp.where(active, value, sigma)
        slope = jnp.where(active, df, slope)
        usable = active & jnp.isfinite(fx) & jnp.isfinite(df) & (df >= cfg.slope_floor)
        step = fx/jnp.where(usable, df, 1.)
        # An implicit root with a WAC proposal may already pass both
        # physical tests. An unrolled derivative still needs a live step.
        small = small_step
        if not scan and "wac" in stacked and shared["wac"].verify:
            small |= jnp.abs(step) < cfg.xtol
        done = usable & small & (jnp.abs(fx) < cfg.ftol)
        trial = x-jnp.clip(step, -cfg.step_cap, cfg.step_cap)
        move = usable & ~done & (jnp.abs(trial-start) < radius) & (k < cfg.maxiter)
        return (k+1, jnp.where(move, trial, x), sigma, slope, move,
                converged | done, jnp.abs(step) < cfg.xtol)

    missing = jnp.full_like(start, jnp.nan)
    flags = jnp.zeros_like(anchor.valid)
    trial = start
    if "wac" in stacked and shared["wac"].verify:
        from ._wac import propose
        trial = propose(start, e_mf+delta_v, shared, stacked, stacked["wac"],
                        shared["wac"].steps, jnp.minimum(.5*radius, .1*shared["eta"]))
    state = (0, trial, missing.astype(jnp.complex128), missing,
             anchor.valid & (radius > 0.), flags, flags)
    if scan:
        def body(state, _):
            return jax.lax.cond(jnp.any(state[4]), advance, lambda s: s, state), None
        state, _ = jax.lax.scan(body, state, None, length=cfg.maxiter+1)
    else:
        state = jax.lax.while_loop(lambda st: jnp.any(st[4]), advance, state)
    _, root, sigma, slope, _, valid, _ = state
    residual = root-e_mf-delta_v-sigma.real
    if scan:
        root = _checked_trajectory(root, valid)
    weight = jnp.where(valid, 1/jnp.where(valid, slope, 1.), jnp.nan)
    scanned = jnp.full_like(valid, isinstance(anchor, GraphicalRoots))
    candidates = QPCandidates(root[:, None], residual[:, None], weight[:, None],
                              valid[:, None], jnp.where(valid, 0, -1),
                              ~anchor.valid | ~valid, scanned, jnp.zeros_like(valid))
    # On-shell and linearized observables are evaluated once by the
    # public driver, outside any retry or continuation loop.
    return QPRootResult(root, residual, valid, weight, None, None,
                        valid.astype(jnp.int32), valid,
                        jax.tree.map(jax.lax.stop_gradient, candidates), anchor, (sigma, slope))


def _eta_seed(anchor, e_mf, delta_v, shared, stacked, steps, cfg):
    """Reuse imaginary screening for all pre-final broadening steps."""
    if shared.get("resolvent_data") is not None or "wmn_static" not in stacked:
        raise ValueError("SecularPath requires direct CD with static subtraction")
    # The stopped branch finder is not part of the implicit response. Keep
    # the final physical residual and its explicit eta dependence live.
    frozen = {k: v for k, v in shared.items() if k != "conjugate"}
    e_mf, delta_v, frozen, stacked = jax.tree.map(
        jax.lax.stop_gradient, (e_mf, delta_v, frozen, stacked))

    def advance(k, seed):
        width = frozen["eta"]*(k/steps)**2
        context = dict(frozen, eta=width, conjugate=False)
        result = _correct_cd(seed, e_mf, delta_v, context, stacked, cfg)
        # At zero width require the original pole gap. Later steps use a
        # local displacement budget in the complex frequency plane. Never
        # reset an invalid lane, even when another root subsequently solves.
        radius = jnp.minimum(_STEP_CAP, jnp.hypot(anchor.pole_gap, width))
        return seed._replace(energy=result.roots, valid=result.converged, pole_gap=radius)

    return jax.lax.fori_loop(1, int(steps), advance, anchor)


def _retry_anchors(anchor, e_mf, delta_v, shared, stacked, path, cfg, *, scan=False, root_scan=None):
    """Retry failed external rows. G/W energies, poles and channels stay whole."""
    if scan:
        # The retry loop selects numerical seeds only. Replay the accepted
        # final trajectories with live inputs for explicit differentiation.
        live = e_mf, delta_v, shared, stacked
        frozen = {k: v for k, v in shared.items() if k != "conjugate"}
        e_mf, delta_v, shared, stacked = jax.tree.map(
            jax.lax.stop_gradient, (e_mf, delta_v, frozen, stacked))
        shared["conjugate"] = False
    direct = _correct_cd(anchor, e_mf, delta_v, shared, stacked, cfg)
    retried = anchor.valid & ~direct.converged
    failed = None
    if "checked_peak" in shared:
        retried &= ~shared["checked_peak"]
    elif "rescue_peak" in shared:
        # Rank agreement tests only the seed. If the CD trajectory
        # leaves its interval, replace this row with the full grid before
        # trying other crossings. Never try an unchecked reduced satellite.
        failed = retried & shared["rescue_peak"]

        def rescan(previous):
            return secular_anchor(e_mf+delta_v, shared, stacked, centers=e_mf,
                                  graph=grid_options(root_scan), rescan=(previous, failed))

        anchor = jax.lax.cond(jnp.any(failed), rescan, lambda old: old, anchor)
        direct = direct._replace(anchor=anchor)
    indices = jnp.nonzero(retried, size=e_mf.size)[0]

    def retry(k, result):
        index = indices[k]
        a, e, dv, rows = jax.tree.map(
            lambda x: jax.lax.dynamic_slice_in_dim(x, index, 1),
            (anchor, e_mf, delta_v, stacked))
        if isinstance(a, GraphicalRoots):
            # A nominal-width crossing may disappear in the CD equation.
            # Retry only this failed orbital in descending weight order.
            def next_root(rank, current):
                trial = a._replace(selected_index=jnp.full_like(a.selected_index, rank))
                enabled = (~current.converged[0]) & trial.valid[0] & (trial.radius[0] > 0.)
                return jax.lax.cond(enabled, lambda: _correct_cd(trial, e, dv, shared, rows, cfg),
                                    lambda: current)
            first = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, index, 1), direct)
            start = jnp.where(failed[index], 0, 1) if failed is not None else 1
            corrected = jax.lax.fori_loop(start, a.weights.shape[-1], next_root, first)
            update = corrected.anchor if scan else corrected
        else:
            seed = _eta_seed(a, e, dv, shared, rows, path.steps, cfg)
            update = seed if scan else _correct_cd(seed, e, dv, shared, rows, cfg)
        return jax.tree.map(lambda x, y: jax.lax.dynamic_update_slice_in_dim(x, y, index, 0),
                            result, update)

    result = jax.lax.fori_loop(0, retried.sum(), retry, anchor if scan else direct)
    if scan:
        result = _correct_cd(result, *live, cfg, scan=True)
    return result, retried


def _qp_config(tol, maxiter):
    return ScalarRootConfig(ftol=tol, xtol=tol, maxiter=maxiter,
                            step_cap=_STEP_CAP, slope_floor=_DFDW_MIN)


def _qp_forward(f, x0, *, tol, maxiter, method, scan=False, reference=None,
                target=None, return_info=False, masked_function=None,
                policy="nearest_on_shell", root_scan=None):
    if method != "newton":
        raise ValueError("A local QP solve requires newton")
    cfg = _qp_config(tol, maxiter)
    out = solve_quasiparticle_roots(f, x0 if reference is None else reference,
                                  initial_guess=x0, target=target, config=cfg, scan=scan,
                                  masked_function=masked_function, policy=policy,
                                  root_scan=root_scan)
    return out if return_info else (out.roots, out.converged)


def _masked_qp_residual(e_mf, delta_v, shared, stacked):
    if e_mf.size > 1 and _projected_molecular_residue(shared):
        return lambda w, active: qp_residual_batch(w, e_mf, delta_v, shared, stacked, active=active)
    return None


@partial(jax.custom_jvp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11))
def _qp_solve_implicit(
    x0: Array | QPAnchor | GraphicalRoots, e_mf: Array, delta_v: Array, shared: dict, stacked: dict,
    conjugate: bool, tol: float, maxiter: int, method: str, continuation: bool,
    policy: str, root_scan: QPScan | None,
) -> tuple[Array, Array, tuple[QPCandidates, GraphicalRoots | None], tuple[Array, Array] | None]:
    context = {**shared, "conjugate": conjugate}
    if method == "secular":
        out = _correct_cd(x0, e_mf, delta_v, context, stacked, _qp_config(tol, maxiter))
    elif method == "graphical" or isinstance(method, SecularPath):
        out, retried = _retry_anchors(x0, e_mf, delta_v, context, stacked, method,
                                     _qp_config(tol, maxiter), root_scan=root_scan)
    else:
        f = lambda w: qp_residual_batch(w, e_mf, delta_v, context, stacked)
        out = _qp_forward(f, x0, tol=tol, maxiter=maxiter, method=method,
                          reference=e_mf, target=x0 if continuation else None, return_info=True,
                          policy=policy, root_scan=root_scan,
                          masked_function=_masked_qp_residual(e_mf, delta_v, context, stacked))
    # Encode auxiliary status as a real output inside the custom rule. Boolean
    # custom outputs can acquire active float0 tangents on some JAX versions.
    fields = (out.converged, out.candidate_count, out.branch_valid)
    refreshed = None
    if method == "graphical":
        fields += (jnp.where(out.converged, out.anchor.selected_index, -1),)
        if "rescue_peak" in shared:
            fields += (retried & shared["rescue_peak"],)
            refreshed = out.anchor
    elif isinstance(method, SecularPath):
        fields += (retried,)
    status = jnp.stack(fields).astype(out.roots.dtype)
    candidates = jax.tree.map(lambda a: a.astype(out.roots.dtype), (out.candidates, refreshed))
    return out.roots, status, candidates, out.cd_point


def _raise_invalid_implicit_gradient(done, df_dw):
    slopes = np.asarray(df_dw)
    failed = not np.all(np.asarray(done))
    if failed and np.any(~np.isfinite(slopes)):
        raise ArithmeticError("QP not converged or branch ambiguous. Frequency slope is nonfinite.")
    if np.any(~np.isfinite(slopes) | (np.abs(slopes) < _DFDW_MIN)):
        raise ArithmeticError(
            "QP implicit differentiation is singular or nonfinite: "
            f"requires finite |df/dw| >= {_DFDW_MIN} (finite Z factors)."
        )
    if np.any(slopes < 0):
        raise ArithmeticError('QP implicit differentiation requires a positive quasiparticle slope.')
    if failed:
        raise ArithmeticError("QP implicit differentiation requires converged roots; QP not converged or branch ambiguous.")


@_qp_solve_implicit.defjvp
def _qp_solve_implicit_jvp(conjugate, tol, maxiter, method, continuation, policy, root_scan,
                           primals, tangents):
    x0, e_mf, delta_v, shared, stacked = primals
    _, de_mf, ddelta_v, dshared, dstacked = tangents
    root, status, candidates, point = _qp_solve_implicit(
        *primals, conjugate, tol, maxiter, method, continuation, policy, root_scan)
    done = status[0] > .5
    context = {**shared, "conjugate": conjugate}
    # df_p/dw at the converged roots (inverse Z factors), one per orbital.
    df_dw = point[1] if point is not None else _df_dw_batch(root, e_mf, delta_v, context, stacked)
    if isinstance(df_dw, jax.core.Tracer) or isinstance(done, jax.core.Tracer):
        valid = jnp.all(done & jnp.isfinite(df_dw) & (df_dw >= _DFDW_MIN))
        jax.lax.cond(
            valid,
            lambda: None,
            lambda: jax.debug.callback(_raise_invalid_implicit_gradient, done, df_dw),
        )
    else:
        _raise_invalid_implicit_gradient(done, df_dw)
    # Solve the differentiated Dyson equation with the frequency held
    # fixed in the parameter derivative. The anchor has no tangent.
    if point is None:
        _, d_sigma = jax.jvp(
            lambda sh, st: sigma_cd_batch(root, {**sh, "conjugate": conjugate}, st),
            (shared, stacked), (dshared, dstacked))
        dpoint = None
    else:
        # Linearize the accepted molecular CD point once. The fixed-root
        # partial and the total response share the same screening residuals.
        # Only the second push uses the motion of the QP pole, including
        # the frequency curvature needed by Z and higher derivatives.
        _, push = jax.linearize(_cd_point, root, shared, stacked)
        d_sigma = push(jnp.zeros_like(root), dshared, dstacked)[0]
    droot = (de_mf + ddelta_v + jnp.real(d_sigma))/df_dw
    if point is not None:
        dpoint = push(droot, dshared, dstacked)
    return (root, status, candidates, point), (
        droot, jnp.zeros_like(status), jax.tree.map(jnp.zeros_like, candidates), dpoint)


def resolve_qp_method(method, initial_guess=None):
    """An explicit initial spectrum requests local branch continuation."""
    if method is None:
        return "graphical" if initial_guess is None else "newton"
    if not isinstance(method, SecularPath) and method not in ("graphical", "secular", "newton"):
        raise ValueError("qp_solver must be graphical, newton, secular or a SecularPath")
    return method


def solve_qp_batch(
    e_mf: Array,
    delta_v: Array,
    shared: dict,
    stacked: dict,
    *,
    occupied: Array,
    tol: float = _TOL,
    maxiter: int = _MAXITER,
    diff_mode: str = "implicit",
    method: str | SecularPath | None = None,
    initial_guess: Array | None = None,
    prediction: Array | None = None,
    return_diagnostics: bool = False,
    policy: str = "nearest_on_shell",
    root_scan: QPScan | None = None,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
) -> tuple[Array, Array] | tuple[Array, Array, QPRootResult]:
    """Solve the quasiparticle equation for a batch of orbitals.

    Parameters
    ----------
    e_mf, delta_v:
        ``(norb,)`` mean-field energies and ``v^x - v^mf`` corrections.
    shared, stacked:
        Self-energy contexts, see :func:`qp_residual_batch`.
    occupied:
        ``(norb,)`` boolean; selects the initial-guess offset sign
        (-1e-2 occupied, +1e-2 virtual, following PySCF ``gw_cd``).
    initial_guess:
        Optional real ``(norb,)`` QP seeds, overriding the mean-field offset.
        Useful for following a previously identified isolated root. Implicit
        response ignores the seed tangent; root selection itself is discrete.
    method:
        Static forward algorithm: "graphical" (default), "newton" (also
        used for an explicit initial guess), "secular" (dominant
        zero-width pole) or SecularPath (staged or adaptive broadening).
        Each pole estimate gets a local CD correction. All use the same implicit
        backward and step/residual convergence checks. Safeguards do not
        establish pole-free brackets or guarantee a particular satellite root.
    policy, root_scan:
        Rank valid roots by proximity or weight and optionally scan suspect
        orbitals. An explicit initial_guess is a continuation target and
        overrides weight ranking. See solve_quasiparticle_roots.
    tol, maxiter:
        Absolute step and residual tolerance (Ha), and iteration cap.
        These and ``shared['conjugate']`` are static configuration under JIT.
    diff_mode:
        ``"implicit"`` (JVP/VJP via the implicit function theorem) or
        ``"explicit"`` (AD through a static scan of the chosen method).
        The historical ``"unrolled"`` spelling remains accepted.

    Returns
    -------
    (qp_energies, converged_mask), both shape ``(norb,)``. The actual mask
    is preserved under JAX transformations. Unconverged forward calls
    return the best-residual iterate; implicit backward calls reject it.
    """
    validate_qp_selection(policy, root_scan)
    if diff_mode not in ("implicit", "explicit", "unrolled"):
        raise ValueError(f"diff_mode must be 'implicit' or 'explicit', got {diff_mode!r}")
    e_mf = jnp.asarray(e_mf, dtype=jnp.float64)
    delta_v = jnp.asarray(delta_v, dtype=jnp.float64)
    occupied = jnp.asarray(occupied, dtype=bool)
    method = resolve_qp_method(method, initial_guess)
    anchor = None
    drpa_retried = None
    if method == "graphical":
        if initial_guess is not None:
            raise ValueError("graphical selects its own anchor and cannot use qp_initial")
        anchor = shared.get("checked_grid")
        if anchor is None:
            anchor = secular_anchor(e_mf+delta_v, shared, stacked, max_memory=max_memory,
                                     graph=grid_options(root_scan), centers=e_mf)
        x0 = anchor
        if "rescue_peak" not in shared:
            root_scan = None
    elif method == "secular" or isinstance(method, SecularPath):
        if initial_guess is not None or root_scan is not None:
            raise ValueError("secular selects its own anchor and cannot use qp_initial or qp_scan")
        anchor = x0 = secular_anchor(e_mf+delta_v, shared, stacked, max_memory=max_memory)
        if isinstance(method, SecularPath) and not method.adaptive:
            x0 = _eta_seed(anchor, e_mf, delta_v, shared, stacked, method.steps,
                           _qp_config(tol, maxiter))
            method = "secular"
    elif initial_guess is None:
        x0 = e_mf + jnp.where(occupied, -1e-2, 1e-2)
    else:
        x0 = jnp.asarray(initial_guess)
        if x0.shape != e_mf.shape or jnp.iscomplexobj(x0):
            raise ValueError("initial_guess must be a real vector matching the requested QP states")
        x0 = x0.astype(e_mf.dtype)
    if prediction is not None:
        if method != "newton" or initial_guess is not None or prediction.shape != e_mf.shape:
            raise ValueError("A numerical prediction requires a matching cold Newton batch")
        x0 = jax.lax.stop_gradient(prediction)
    if (method == "newton" and initial_guess is None and "wac" in stacked
            and shared["wac"].verify):
        from ._wac import propose
        x0 = propose(x0, e_mf+delta_v, shared, stacked, stacked["wac"],
                     shared["wac"].steps, jnp.minimum(_STEP_CAP, .1*shared["eta"]))
    f = lambda w: qp_residual_batch(w, e_mf, delta_v, shared, stacked)

    if diff_mode == "implicit":
        # Keep configuration out of the differentiable pytree. Always use
        # the same custom rule, including when only context leaves vary.
        dynamic_shared = {key: value for key, value in shared.items() if key != "conjugate"}
        root, status, (aux, refreshed), point = _qp_solve_implicit(
            x0, e_mf, delta_v, dynamic_shared, stacked,
            shared.get("conjugate", False), float(tol), int(maxiter), method, initial_guess is not None,
            policy, root_scan,
        )
        candidates = aux._replace(valid=aux.valid > .5, selected_index=aux.selected_index.astype(jnp.int32),
                                  ambiguous=aux.ambiguous > .5, scanned=aux.scanned > .5,
                                  truncated=aux.truncated > .5)
        done = status[0] > 0.5
        count, branch = status[1].astype(jnp.int32), status[2] > .5
        if method == "graphical":
            if refreshed is not None:
                anchor = jax.tree.map(lambda x, y: x.astype(y.dtype), refreshed, anchor)
                drpa_retried = status[4] > .5
            anchor = anchor._replace(selected_index=status[3].astype(jnp.int32))
        elif isinstance(method, SecularPath):
            anchor = anchor._replace(retried=status[3] > .5)
    else:
        if method == "secular":
            info = _correct_cd(x0, e_mf, delta_v, shared, stacked,
                               _qp_config(tol, maxiter), scan=True)
        elif method == "graphical" or isinstance(method, SecularPath):
            info, retried = _retry_anchors(anchor, e_mf, delta_v, shared, stacked, method,
                                          _qp_config(tol, maxiter), scan=True, root_scan=root_scan)
            if method == "graphical":
                if "rescue_peak" in shared:
                    drpa_retried = retried & shared["rescue_peak"]
                anchor = info.anchor._replace(selected_index=jnp.where(
                    info.converged, info.anchor.selected_index, -1))
            else:
                anchor = anchor._replace(retried=retried)
        else:
            info = _qp_forward(f, x0, tol=float(tol), maxiter=int(maxiter), method=method,
                scan=True, reference=e_mf, target=x0 if initial_guess is not None else None, return_info=True,
                policy=policy, root_scan=root_scan,
                masked_function=_masked_qp_residual(e_mf, delta_v, shared, stacked))
        candidates, point = info.candidates, info.cd_point
        root, done, count, branch = info.roots, info.converged, info.candidate_count, info.branch_valid

    # Status is an observable, not a differentiable output of the custom
    # root rule. In particular, boolean reductions must not enter its AD chain.
    done = jax.lax.stop_gradient(done)
    if not return_diagnostics:
        return root, done
    f0, slope0 = jax.jvp(f, (e_mf,), (jnp.ones_like(e_mf),))
    if point is None:
        residual, slope = jax.jvp(f, (root,), (jnp.ones_like(root),))
    else:
        sigma, slope = point
        residual = root-e_mf-delta_v-sigma.real
    if anchor is not None:
        slope = jnp.where(done, slope, jnp.nan)
    diagnostics = QPRootResult(root, residual, done,
        jnp.where(jnp.abs(slope) >= _DFDW_MIN, 1/jnp.where(slope != 0, slope, 1.), jnp.nan),
        e_mf-f0, jnp.where(jnp.abs(slope0) >= _DFDW_MIN,
                          e_mf-f0/jnp.where(slope0 != 0, slope0, 1.), jnp.nan),
        jax.lax.stop_gradient(count), jax.lax.stop_gradient(branch), candidates,
        anchor, point, drpa_retried)
    return root, done, diagnostics


def solve_qp_orbital(
    e_mf: float,
    delta_v: float,
    ctx: dict,
    *,
    occupied: bool,
    tol: float = 1e-6,
    maxiter: int = 100,
    diff_mode: str = "implicit",
    method: str | SecularPath | None = None,
    policy: str = "nearest_on_shell",
    root_scan: QPScan | None = None,
) -> tuple[float, bool]:
    """Single-orbital convenience wrapper around :func:`solve_qp_batch`."""
    shared = {
        "mo_energy": ctx["mo_energy"],
        "channels": ctx["channels"],
        "ef": ctx["ef"],
        "eta": ctx["eta"],
        "freqs": ctx["freqs"],
        "wts": ctx["wts"],
        "conjugate": ctx.get("conjugate", False),
    }
    if "occupation_sign" in ctx:
        shared["occupation_sign"] = ctx["occupation_sign"]
    if "q0" in ctx:
        shared["q0"] = ctx["q0"]
    if "del_w_static" in ctx:
        shared["del_w_static"] = jnp.broadcast_to(ctx["del_w_static"], ctx["mo_energy"].shape)
    stacked = {
        "wmn_p": ctx["wmn_p"][None],
        "b_pm": ctx["b_pm"][None],
        "b_mp": ctx["b_mp"][None],
    }
    if "wmn_static" in ctx:
        stacked["wmn_static"] = ctx["wmn_static"][None]
    if "del_w" in ctx:
        stacked["del_w"] = ctx["del_w"][None]
        stacked["p_index"] = jnp.asarray([ctx["p_index"]])
    root, done = solve_qp_batch(
        jnp.asarray([e_mf]),
        jnp.asarray([delta_v]),
        shared,
        stacked,
        occupied=jnp.asarray([occupied]),
        tol=tol,
        maxiter=maxiter,
        diff_mode=diff_mode,
        method=method,
        policy=policy,
        root_scan=root_scan,
    )
    if isinstance(root, jax.core.Tracer):
        return root[0], done[0]
    return float(root[0]), bool(done[0])


__all__ = ["QPScan", "SecularPath", "QPCandidates", "QPRootResult", "solve_quasiparticle_roots", "qp_residual",
           "qp_residual_batch", "sigma_cd_batch", "solve_qp_batch", "solve_qp_orbital"]
