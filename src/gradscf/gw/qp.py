"""Quasiparticle equation solver with implicit differentiation.

The quasiparticle energy e_p^QP is a nonlinear (Dyson) solution of

    f(w) = w - e_p^mf - [ Re Sigma_p(w) + v^x_pp - v^mf_pp ] = 0

solved by a shared independent-scalar iteration (default secant, as used by
PySCF ``gw_cd``).  All requested orbitals are solved **simultaneously** in
one vectorized ``lax.while_loop`` (one compiled XLA program instead of
hundreds of eager dispatches -- this matters for CPU-bound hosts).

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

The pole-selection mask in the self-energy is piecewise constant, so in
pole-dense regions the secant iteration can oscillate without meeting the
step tolerance; the solver tracks the best (min |f|) iterate and reports
per-orbital convergence flags explicitly -- never a silent fallback.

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

from .self_energy import sigma_cd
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
class QPScan:
    """Optional targeted search for extra positive-slope Dyson roots.

    Probe a uniform grid within ``half_width`` Ha of the continuation target
    or on-shell estimate for lanes with multiple roots, no accepted root or
    a best Z below the threshold. Refine at most ``max_brackets`` upward
    crossings per lane. Overflow invalidates a weight-based selection.
    A finite grid cannot certify that every spectral peak has been found.
    """

    half_width: float = 0.12
    points: int = 65
    max_brackets: int = 8
    weight_threshold: float = 0.5

    def __post_init__(self):
        if not isfinite(self.half_width) or self.half_width <= 0:
            raise ValueError("half_width must be positive and finite")
        if not isfinite(self.weight_threshold) or self.weight_threshold < 0:
            raise ValueError("weight_threshold must be nonnegative and finite")
        if not isinstance(self.points, Integral) or self.points < 2:
            raise ValueError("points must be an integer >= 2")
        if (isinstance(self.max_brackets, bool) or not isinstance(self.max_brackets, Integral)
                or not 0 < self.max_brackets < self.points):
            raise ValueError("max_brackets must be a positive integer smaller than points")


def validate_qp_selection(policy, root_scan):
    if policy not in ("nearest_on_shell", "largest_weight"):
        raise ValueError("qp_policy must be 'nearest_on_shell' or 'largest_weight'")
    if root_scan is not None and not isinstance(root_scan, QPScan):
        raise TypeError("qp_scan must be a QPScan or None")


class QPCandidates(NamedTuple):
    """Stopped diagnostics per orbital, with a final trial axis on the first four fields.

    The six original seeds precede optional scan slots. Only one representative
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
    """
    roots: Array
    residual: Array
    converged: Array
    weight: Array
    on_shell: Array
    linearized: Array
    candidate_count: Array
    branch_valid: Array
    candidates: QPCandidates | None = None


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
    crossing = enabled & jnp.isfinite(lo) & jnp.isfinite(hi) & (lo <= 0) & (hi > 0)
    # Assign an exact interior hit to its right interval. Include the last endpoint.
    crossing = crossing.at[-1].set(crossing[-1] | (
        enabled & jnp.isfinite(lo[-1]) & (lo[-1] < 0) & (hi[-1] == 0)))
    # The grid is uniform. Smaller positive secant slopes suggest larger weights.
    score, index = jax.lax.top_k(jnp.where(crossing, lo-hi, -jnp.inf).T,
                                 options.max_brackets)
    lower = jnp.take_along_axis(grid, index.T, axis=0)
    upper = jnp.take_along_axis(grid, index.T+1, axis=0)
    return (lower, upper, jnp.isfinite(score.T)), crossing.sum(0) > options.max_brackets


def solve_quasiparticle_roots(function, reference, *, initial_guess=None,
                             target=None, config=None, scan=False, masked_function=None,
                             policy="nearest_on_shell", root_scan=None):
    """Select a positive-slope root of each independent, fixed-G/W equation.

    The numerical method refines six seeds. An optional QPScan supplies
    additional brackets on ambiguous or weak lanes. Rank accepted roots by
    distance to on-shell (default) or by largest local Z. A supplied target
    always takes precedence for continuation. No finite search certifies a
    global maximum. Distinct ties fail the branch check.

    `scan=True` differentiates the finite iteration trajectory. For implicit
    JVP/VJP on an isolated physical branch use solve_qp_batch.
    """
    validate_qp_selection(policy, root_scan)
    cfg = ScalarRootConfig(method='hybrid') if config is None else config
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
        if enabled is not None:
            valid &= (enabled & (solved.roots >= seed-tolerance)
                      & (solved.roots <= second+tolerance))
        return solved.roots, residual, slope, valid

    trials = jax.lax.map(lambda pair: refine(*pair), (seeds, seconds))
    scanned = truncated = jnp.zeros_like(reference, dtype=bool)
    if root_scan is not None:
        roots, _, slopes, valid = trials
        single = _distinct(roots, valid, tolerance).sum(0) == 1
        strong = jnp.any(valid & (root_scan.weight_threshold * slopes <= 1.), axis=0)
        scanned = ~single | ~strong
        brackets, truncated = _scan_brackets(function, masked_function, preference,
                                              scanned, root_scan)

        def scan_trial(args):
            left, right, enabled = args
            # Keep unused slots off poles even for callbacks without lane masking.
            run = lambda: refine(jnp.where(enabled, left, reference),
                                 jnp.where(enabled, right, reference), enabled)
            empty = lambda: (reference, jnp.zeros_like(reference),
                             jnp.zeros_like(reference), enabled)
            return jax.lax.cond(jnp.any(enabled), run, empty)

        extra = jax.lax.map(scan_trial, brackets)
        # An unused slot is not a zero-residual solution at the reference.
        extra = (*[jnp.where(brackets[2], x, jnp.nan) for x in extra[:3]], extra[3])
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
        first = seeds if root_scan is None else jnp.concatenate((seeds, brackets[0]))
        second = seconds if root_scan is None else jnp.concatenate((seconds, brackets[1]))
        start, end = first[best, columns], second[best, columns]
        replayed, selected_residual, slope, ok = refine(start, end, replay=True)
        branch &= ok & (jnp.abs(replayed - selected) <= tolerance)
        selected = replayed
        if root_scan is not None:
            # A grid point can hit a root exactly. Secant can then stop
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
    stacked = {"p_index": jnp.arange(omega.size), **stacked}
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


def _qp_forward(f, x0, *, tol, maxiter, method, scan=False, reference=None,
                target=None, return_info=False, masked_function=None,
                policy="nearest_on_shell", root_scan=None):
    cfg = ScalarRootConfig(method=method, ftol=tol, xtol=tol, maxiter=maxiter,
                           step_cap=_STEP_CAP, slope_floor=_DFDW_MIN)
    out = solve_quasiparticle_roots(f, x0 if reference is None else reference,
                                  initial_guess=x0, target=target, config=cfg, scan=scan,
                                  masked_function=masked_function, policy=policy,
                                  root_scan=root_scan)
    return out if return_info else (out.roots, out.converged)


def _masked_qp_residual(e_mf, delta_v, shared, stacked, method):
    if (method == "secant" and e_mf.size > 1 and "transition" not in shared
            and _projected_molecular_residue(shared)):
        return lambda w, active: qp_residual_batch(w, e_mf, delta_v, shared, stacked, active=active)
    return None


@partial(jax.custom_jvp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11))
def _qp_solve_implicit(
    x0: Array, e_mf: Array, delta_v: Array, shared: dict, stacked: dict,
    conjugate: bool, tol: float, maxiter: int, method: str, continuation: bool,
    policy: str, root_scan: QPScan | None,
) -> tuple[Array, Array, QPCandidates]:
    context = {**shared, "conjugate": conjugate}
    f = lambda w: qp_residual_batch(w, e_mf, delta_v, context, stacked)
    out = _qp_forward(f, x0, tol=tol, maxiter=maxiter, method=method,
                      reference=e_mf, target=x0 if continuation else None, return_info=True,
                      policy=policy, root_scan=root_scan,
                      masked_function=_masked_qp_residual(e_mf, delta_v, context, stacked, method))
    # Encode auxiliary status as a real output inside the custom rule. Boolean
    # custom outputs can acquire active float0 tangents on some JAX versions.
    status = jnp.stack((out.converged, out.candidate_count, out.branch_valid)).astype(out.roots.dtype)
    candidates = jax.tree.map(lambda a: a.astype(out.roots.dtype), out.candidates)
    return out.roots, status, candidates


def _raise_invalid_implicit_gradient(done, df_dw):
    slopes = np.asarray(df_dw)
    if np.any(~np.isfinite(slopes) | (np.abs(slopes) < _DFDW_MIN)):
        raise ArithmeticError(
            "QP implicit differentiation is singular or nonfinite: "
            f"requires finite |df/dw| >= {_DFDW_MIN} (finite Z factors)."
        )
    if np.any(slopes < 0):
        raise ArithmeticError('QP implicit differentiation requires a positive quasiparticle slope.')
    if not np.all(np.asarray(done)):
        raise ArithmeticError("QP implicit differentiation requires converged roots; QP not converged or branch ambiguous.")


@_qp_solve_implicit.defjvp
def _qp_solve_implicit_jvp(conjugate, tol, maxiter, method, continuation, policy, root_scan,
                           primals, tangents):
    x0, e_mf, delta_v, shared, stacked = primals
    _, de_mf, ddelta_v, dshared, dstacked = tangents
    root, status, candidates = _qp_solve_implicit(
        *primals, conjugate, tol, maxiter, method, continuation, policy, root_scan)
    done = status[0] > .5
    context = {**shared, "conjugate": conjugate}
    # df_p/dw at the converged roots (inverse Z factors), one per orbital.
    df_dw = _df_dw_batch(root, e_mf, delta_v, context, stacked)
    if isinstance(df_dw, jax.core.Tracer) or isinstance(done, jax.core.Tracer):
        valid = jnp.all(done & jnp.isfinite(df_dw) & (df_dw >= _DFDW_MIN))
        jax.lax.cond(
            valid,
            lambda: None,
            lambda: jax.debug.callback(_raise_invalid_implicit_gradient, done, df_dw),
        )
    else:
        _raise_invalid_implicit_gradient(done, df_dw)
    # Hold the root fixed in this partial differential. Its live dependence
    # remains available when the rule is itself differentiated. The seed is
    # only a numerical choice; its tangent does not enter the physical root.
    _, partial_response = jax.jvp(
        lambda em, dv, sh, st: qp_residual_batch(
            root, em, dv, {**sh, "conjugate": conjugate}, st
        ),
        (e_mf, delta_v, shared, stacked),
        (de_mf, ddelta_v, dshared, dstacked),
    )
    return (root, status, candidates), (-partial_response/df_dw, jnp.zeros_like(status),
                                        jax.tree.map(jnp.zeros_like, candidates))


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
    method: str = "secant",
    initial_guess: Array | None = None,
    return_diagnostics: bool = False,
    policy: str = "nearest_on_shell",
    root_scan: QPScan | None = None,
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
        Static forward algorithm: "secant" (default), "newton" (AD JVP slopes),
        or "hybrid" (periodic/stalled AD refresh). All use the same implicit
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
    if initial_guess is None:
        x0 = e_mf + jnp.where(occupied, -1e-2, 1e-2)
    else:
        x0 = jnp.asarray(initial_guess)
        if x0.shape != e_mf.shape or jnp.iscomplexobj(x0):
            raise ValueError("initial_guess must be a real vector matching the requested QP states")
        x0 = x0.astype(e_mf.dtype)
    f = lambda w: qp_residual_batch(w, e_mf, delta_v, shared, stacked)

    if diff_mode == "implicit":
        # Keep configuration out of the differentiable pytree. Always use
        # the same custom rule, including when only context leaves vary.
        dynamic_shared = {key: value for key, value in shared.items() if key != "conjugate"}
        root, status, aux = _qp_solve_implicit(
            x0, e_mf, delta_v, dynamic_shared, stacked,
            shared.get("conjugate", False), float(tol), int(maxiter), method, initial_guess is not None,
            policy, root_scan,
        )
        candidates = aux._replace(valid=aux.valid > .5, selected_index=aux.selected_index.astype(jnp.int32),
                                  ambiguous=aux.ambiguous > .5, scanned=aux.scanned > .5,
                                  truncated=aux.truncated > .5)
        done = status[0] > 0.5
        count, branch = status[1].astype(jnp.int32), status[2] > .5
    else:
        info = _qp_forward(f, x0, tol=float(tol), maxiter=int(maxiter), method=method,
            scan=True, reference=e_mf, target=x0 if initial_guess is not None else None, return_info=True,
            policy=policy, root_scan=root_scan,
            masked_function=_masked_qp_residual(e_mf, delta_v, shared, stacked, method))
        candidates = info.candidates
        root, done, count, branch = info.roots, info.converged, info.candidate_count, info.branch_valid

    # Status is an observable, not a differentiable output of the custom
    # root rule. In particular, boolean reductions must not enter its AD chain.
    done = jax.lax.stop_gradient(done)
    if not return_diagnostics:
        return root, done
    f0, slope0 = jax.jvp(f, (e_mf,), (jnp.ones_like(e_mf),))
    slope = _df_dw_batch(root, e_mf, delta_v, shared, stacked)
    diagnostics = QPRootResult(root, f(root), done,
        jnp.where(jnp.abs(slope) >= _DFDW_MIN, 1/jnp.where(slope != 0, slope, 1.), jnp.nan),
        e_mf-f0, jnp.where(jnp.abs(slope0) >= _DFDW_MIN,
                          e_mf-f0/jnp.where(slope0 != 0, slope0, 1.), jnp.nan),
        jax.lax.stop_gradient(count), jax.lax.stop_gradient(branch), candidates)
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
    method: str = "secant",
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


__all__ = ["QPScan", "QPCandidates", "QPRootResult", "solve_quasiparticle_roots", "qp_residual",
           "qp_residual_batch", "sigma_cd_batch", "solve_qp_batch", "solve_qp_orbital"]
