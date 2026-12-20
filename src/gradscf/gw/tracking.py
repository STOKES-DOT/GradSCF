"""Host-side continuation between molecular evGW parameter points."""
from dataclasses import dataclass
from numbers import Integral, Real

import jax
import jax.numpy as jnp
import numpy as np

from ._orbital_match import match_orbitals
from .branches import _real_array
from .outer_response import occupation_gap
from .evgw import _compiled_ev, _compiled_uev, evgw_cd_restricted, evgw_cd_unrestricted
from .types import GWResult


@dataclass(frozen=True)
class EVStep:
    """One attempted endpoint. Unavailable diagnostics on failure are NaN."""
    fraction: float
    accepted: bool
    max_shift: float
    weight_ratio: float
    min_overlap: float
    return_error: float
    reason: str


@dataclass(frozen=True)
class EVPath:
    """Last solution and mapping from target to starting MO indices."""
    result: GWResult
    permutation: np.ndarray
    steps: tuple[EVStep, ...]


class TrackingError(ArithmeticError):
    """The last accepted fraction and the history including the rejected trial."""

    def __init__(self, fraction, steps):
        self.fraction = fraction
        self.steps = tuple(steps)
        last = steps[-1]
        super().__init__(f"evGW tracking stopped at {fraction:g} before {last.fraction:g}: {last.reason}")


def _take(values, indices):
    return np.take_along_axis(np.asarray(values), indices, axis=-1)


def _transport(correction, weight, blocks, tolerance, max_ratio):
    """A rotated degenerate diagonal can be carried only if it is scalar."""
    values = np.array(correction, copy=True)
    for spin, ids in blocks:
        row = np.atleast_2d(values)[spin]
        if np.ptp(row[ids]) > tolerance:
            raise ArithmeticError("Mixed orbital block has unresolved non-scalar QP corrections")
        z = np.atleast_2d(weight)[spin, ids]
        if np.max(z) > max_ratio*np.min(z):
            raise ArithmeticError("Mixed orbital block has incompatible QP weights")
        row[ids] = row[ids].mean()
    return values


def _match(left, right, cross, nocc, active, min_overlap, gap_tol):
    a, b = (jnp.asarray(p["mo_coeff"]) for p in (left, right))
    if np.shape(left["mo_energy"]) != np.shape(right["mo_energy"]):
        raise ValueError("The number of orbitals must stay fixed along the path")
    if cross is None:
        if not jnp.array_equal(a, b):
            raise ValueError("Changing MO frames require cross_overlap(old, new)")
        identity = np.broadcast_to(np.arange(active.shape[-1]), active.shape)
        return identity, (), 1.
    overlap = a.swapaxes(-1, -2) @ jnp.asarray(cross) @ b
    order, blocks, lowest = match_orbitals(left["mo_energy"], right["mo_energy"],
        overlap, nocc, active, min_overlap=min_overlap, gap_tol=gap_tol)
    for key in ("g_orbitals", "screening_occupied", "screening_virtual"):
        ids = left.get(key)
        if ids is not None and set(order[list(ids)]) != set(ids):
            raise ArithmeticError(f"Orbital assignment crosses the {key} window")
    return order, blocks, lowest


def _checked_solve(driver, data, seed, tol):
    try:
        result = jax.block_until_ready(driver(**data, initial_guess=seed))
    except jax.errors.JaxRuntimeError as exc:
        # Only retry the existing numerical convergence callback.
        if "outer solve failed convergence/response validity" not in str(exc):
            raise
        raise ArithmeticError("GW convergence or slope check failed") from exc
    mask = np.asarray(result.qp_computed_mask)
    z = np.asarray(result.qp_weight)[mask]
    valid = np.asarray(result.converged_mask)[mask]
    if result.qp_branch_valid is not None:
        valid = valid & np.asarray(result.qp_branch_valid)[mask]
    if not (bool(result.converged) and mask.any() and valid.all()
            and np.isfinite(np.asarray(result.mo_energy)).all()
            and np.all(np.abs(np.asarray(result.qp_residual)[mask]) < tol)
            and np.all(np.isfinite(z) & (z > 0))):
        raise ArithmeticError("Invalid GW endpoint, residual or local QP weight")
    return result


def track_evgw(prepare, start, target, *, nocc, initial_guess=None, initial_tangent=None,
               cross_overlap=None,
               max_shift=.01, max_weight_ratio=1.5, min_overlap=.9, gap_tol=1.e-6,
               max_halvings=8, check_reverse=True, **options):
    """Follow a molecular evGW branch along a straight parameter segment.

    prepare(point) supplies the changing array arguments of the R/U
    evGW driver. Supply static driver settings as keywords. The initial
    spectrum belongs to start. Changing orbitals require an AO overlap
    callback with the earlier basis on the left. Coordinates may also be
    a scalar parameter. All energy bounds are in Ha.

    initial_tangent optionally supplies an existing QP energy JVP at
    start along target-start. It predicts only trials leaving the start
    frame. All later steps and all return checks use ordinary transport.

    Each trial transports E_QP - epsilon_MF across matched spin sectors,
    checks changes in this correction and in Z, then optionally retraces
    the step. Bisect failed steps without advancing the accepted reference.
    This is a host-side diagnostic. Use path.result.mo_energy as the
    stopped initial_guess for implicit differentiation at the endpoint.
    """
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves((start, target, initial_guess, initial_tangent))):
        raise TypeError("track_evgw is host-only; differentiate the seeded evGW solve")
    if (any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
            for v in (max_shift, max_weight_ratio, min_overlap, gap_tol))
            or max_shift <= 0 or max_weight_ratio <= 1 or not 0 < min_overlap <= 1 or gap_tol < 0):
        raise ValueError("Invalid shift, weight ratio, overlap or gap threshold")
    if (isinstance(max_halvings, bool) or not isinstance(max_halvings, Integral)
            or max_halvings < 0 or type(check_reverse) is not bool):
        raise ValueError("Expected nonnegative integer max_halvings and boolean check_reverse")
    start, target = map(jnp.asarray, (start, target))
    if (start.shape != target.shape or any(jnp.iscomplexobj(v) or not jnp.isfinite(v).all()
                                           for v in (start, target))):
        raise ValueError("Use finite real endpoints of matching shape")
    start, target = (x.astype(jnp.float64) for x in (start, target))
    if options.get("continuation_steps") or isinstance(options.get("drpa_rank"), tuple):
        raise ValueError("External tracking needs a solver accepting an explicit initial_guess")
    config = dict(ev_solver="adaptive", max_iter=80, tol=1.e-8)
    config.update(options, nocc=nocc)
    for key in ("orbs", "g_orbitals", "screening_occupied", "screening_virtual"):
        if config.get(key) is not None:
            config[key] = tuple(config[key])
    tol = config["tol"]
    spin = isinstance(nocc, tuple)
    driver = _compiled_uev if spin else _compiled_ev
    if config["ev_solver"] != "adaptive":
        driver = evgw_cd_unrestricted if spin else evgw_cd_restricted

    def inputs(point):
        args = dict(prepare(point))
        if "initial_guess" in args or config.keys() & args.keys():
            raise ValueError("Supply each evGW control once, outside prepare")
        return dict(args, **config)

    left = inputs(start)
    if initial_tangent is not None:
        initial_tangent = _real_array("initial_tangent", initial_tangent)
        if initial_tangent.shape != np.shape(left["mo_energy"]):
            raise ValueError("initial_tangent must match the full starting QP spectrum")
    result = _checked_solve(driver, left, initial_guess, tol)
    active = np.asarray(result.qp_computed_mask)
    permutation = np.broadcast_to(np.arange(active.shape[-1]), active.shape)
    if jnp.array_equal(start, target):
        return EVPath(result, permutation, ())
    # Only guarded trials can be rejected and bisected. Leave the anchor
    # and unchecked paths on the same solver as standalone calculations.
    if check_reverse and config["ev_solver"] == "adaptive" and config.get("broadening") == "spectral":
        config["_tracking_trial"] = left["_tracking_trial"] = True
    steps = []
    previous = start
    fraction = 0.
    pending = [(1., 0)]
    while pending:
        end, depth = pending.pop()
        point = target if end == 1. else start + end*(target-start)
        shift = ratio = overlap = error = np.nan
        try:
            right = inputs(point)
            cross = None if cross_overlap is None else cross_overlap(previous, point)
            order, blocks, overlap = _match(left, right, cross, nocc, active, min_overlap, gap_tol)
            old, new = np.asarray(left["mo_energy"]), np.asarray(right["mo_energy"])
            correction = _take(np.asarray(result.mo_energy)-old, order)
            old_weight = _take(result.qp_weight, order)
            seed = new + _transport(correction, old_weight, blocks, gap_tol, max_weight_ratio)
            if initial_tangent is not None and fraction == 0. and not blocks:
                # A diagonal tangent cannot be rotated in a mixed subspace.
                # Bound the predicted correction against ordinary transport.
                predicted = _take(np.asarray(result.mo_energy) + end*initial_tangent, order)
                predicted = np.where(active, predicted, new)
                if (np.max(np.abs(predicted-seed)) <= max_shift
                        and occupation_gap(jnp.asarray(predicted), nocc) > 0):
                    seed = predicted
            trial = _checked_solve(driver, right, seed, tol)
            if not np.array_equal(active, trial.qp_computed_mask):
                raise ValueError("The computed window changed along the path")
            delta = np.asarray(trial.mo_energy)-new
            new_weight = np.asarray(trial.qp_weight)
            back = _transport(delta, new_weight, blocks, gap_tol, max_weight_ratio)
            shift = float(np.abs(delta-correction)[active].max())
            z = new_weight[active]/old_weight[active]
            ratio = float(np.maximum(z, 1/z).max())
            if shift > max_shift or ratio > max_weight_ratio:
                raise ArithmeticError(f"Correction shift {shift:.3e} Ha, weight ratio {ratio:.5g}")
            if check_reverse:
                reverse = old + _take(back, np.argsort(order, axis=-1))
                returned = _checked_solve(driver, left, reverse, tol)
                if not np.array_equal(active, returned.qp_computed_mask):
                    raise ValueError("The computed window changed on the return solve")
                difference = np.asarray(returned.mo_energy)-np.asarray(result.mo_energy)
                error = float(np.max(np.abs(difference[active])))
                if error > 8*tol:
                    raise ArithmeticError(f"Round-trip error {error:.3e} Ha exceeds 8*tol")
        except ArithmeticError as exc:
            steps.append(EVStep(end, False, shift, ratio, overlap, error, str(exc)))
            mid = (fraction+end)/2
            if depth >= max_halvings or not fraction < mid < end:
                raise TrackingError(fraction, steps) from exc
            pending.extend(((end, depth+1), (mid, depth+1)))
            continue
        steps.append(EVStep(end, True, shift, ratio, overlap, error, ""))
        permutation = _take(permutation, order)
        previous, fraction, left, result = point, end, right, trial
    return EVPath(result, permutation, tuple(steps))
