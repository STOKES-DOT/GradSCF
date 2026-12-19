"""Numerical continuation in correlation self-energy strength for RI GW."""

from math import isfinite
from numbers import Integral, Real

import jax
import jax.numpy as jnp


def stopped_trajectory(forward, initial):
    """Freeze the initial state and every captured input before numerical loops.

    Stopping only the returned seed can still trace the inner iterations in
    forward-over-reverse AD. The physical endpoint residual remains live.
    """
    solve, params = jax.closure_convert(forward, initial)
    result = solve(jax.lax.stop_gradient(initial), *jax.tree.map(jax.lax.stop_gradient, params))
    return jax.tree.map(jax.lax.stop_gradient, result)


def path_width(target, start, strength):
    """Eliminate eta along the prescribed path and retain the true endpoint."""
    return target if start is None else target + (1-strength)*(start-target)


def check_steps(steps, method="coupling", eta_start=None):
    if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
        raise ValueError("continuation_steps must be a nonnegative integer.")
    if method not in ("coupling", "arclength"):
        raise ValueError("continuation_method must be 'coupling' or 'arclength'.")
    if method == "arclength" and not steps:
        raise ValueError("Arclength continuation requires positive continuation_steps.")
    if eta_start is not None:
        if method != "arclength":
            raise ValueError("continuation_eta requires arclength continuation")
        if (not isinstance(eta_start, Real) or isinstance(eta_start, bool)
                or not isfinite(eta_start) or eta_start <= 0):
            raise ValueError("continuation_eta must be finite and positive in Hartree")


def continuation_seed(initial, correct, first_slope, *, steps, tol, method, solve_anchor=False):
    """Follow local roots with a secant predictor and checked corrections.

    The exchange-only state is either given or obtained with correct(x, 0).
    first_slope(anchor) approximates dx/dlambda before a secant is available.
    Integer ticks land on exactly lambda=1 even after step bisection. A trial
    that fails its physical residual check or moves farther from the predictor
    than the predicted displacement is retried with a smaller increment.
    Allow eight halvings per nominal step and at most 4*steps+16 attempts
    overall. This local test cannot certify branch uniqueness or pass a fold.
    """
    ticks = 256
    end = ticks * int(steps)

    def forward(seed):
        def attempt(loop):
            x, slope, index, step, tries, _ = loop
            target = jnp.where(index < 0, 0, jnp.minimum(index + step, end))
            slope = jax.lax.cond(index == 0, lambda: first_slope(x) / end, lambda: slope)
            dx = slope * (target - index)
            y, converged, norm = correct(x + dx, target.astype(x.dtype) / end)
            distance = jnp.max(jnp.abs(y - (x + dx)))
            close = (index < 0) | (distance <= jnp.maximum(jnp.max(jnp.abs(dx)), 8 * tol))
            ok = converged & (norm < tol) & jnp.isfinite(distance) & close
            updated = jnp.where(index < 0, 0., (y - x) / (target - index))
            # The first HF solve has no smaller coupling to retry.
            retry = jnp.where(index < 0, 0, (target - index) // 2)
            return (jnp.where(ok, y, x), jnp.where(ok, updated, slope),
                    jnp.where(ok, target, index),
                    jnp.where(ok, jnp.minimum(2 * step, ticks), retry), tries + 1,
                    (target, norm, converged, close))

        def running(loop):
            return (loop[2] < end) & (loop[3] > 0) & (loop[4] < 4 * steps + 16)

        start = -1 if solve_anchor else 0
        return jax.lax.while_loop(running, attempt, (
            seed, jnp.zeros_like(seed), start, ticks, 0,
            (start, jnp.array(jnp.inf, seed.dtype), False, False)))

    seed, _, index, _, attempts, trial = stopped_trajectory(forward, initial)

    def fail(index, attempts, trial):
        target, norm, converged, close = trial
        stage = "exchange anchor" if index < 0 else f"lambda={float(index)/end:.6g}"
        if not float(norm) < tol:
            reason = "residual check"
        elif not converged:
            reason = "QP slope check" if method == "evGW" else "spectrum or density check"
        elif not close:
            reason = "predictor displacement check"
        else:
            reason = "continuation attempt limit"
        raise ArithmeticError(
            f"{method} continuation stopped at {stage} after {int(attempts)} attempts "
            f"({reason} at lambda={float(target)/end:.6g}, residual {float(norm):.3e} Ha)."
        )

    jax.lax.cond(index == end, lambda: None, lambda: jax.debug.callback(fail, index, attempts, trial))
    return seed
