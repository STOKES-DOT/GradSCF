"""Secant pseudo-arclength prediction and bordered Newton–GMRES correction.

See Dickson et al., SIAM J. Numer. Anal. 45, 263 (2007),
https://ipsen.math.ncsu.edu/ps/sinum65438.pdf. The numerical path may
turn at simple folds. Physical response uses the original endpoint system.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._bordered import bordered_step
from ._continuation import stopped_trajectory


class ContinuationTrace(NamedTuple):
    """Stopped per-attempt scalars. Unused slots have NaN coupling."""
    coupling: jax.Array
    accepted: jax.Array
    residual: jax.Array
    step_size: jax.Array
    correction: jax.Array
    iterations: jax.Array
    linear_residual: jax.Array
    corrector_converged: jax.Array
    tangent_lambda: jax.Array
    min_qp_slope: jax.Array
    slope_orbital: jax.Array


def _trace_path(initial, equation, first_slope, *, ds, limit, max_iter, tol,
                strength=0., inverse=None, admissible=None, slope_check=None,
                metric=None, memory=None):
    """Advance from a known point on F(x, lambda)=0 for at most limit trials.

    Use a unit tangent in the supplied diagonal metric. The next point
    lies in the normal plane at the predictor, so lambda can decrease.
    A final intersecting step instead imposes lambda=1 exactly. Refuse
    large corrections, failed linear solves or unphysical points. This
    internal diagnostic can return a partial path, never an endpoint
    certificate. Only arclength_seed can supply an outer-solver seed.
    """
    if memory is not None:
        extra = (16*(initial.size+1) + 11*limit)*initial.dtype.itemsize
        memory = dict(memory, reserved_bytes=memory.get("reserved_bytes", 0)+extra)

    def forward(seed):
        zero, one = jnp.zeros((), seed.dtype), jnp.ones((), seed.dtype)
        weights = jnp.append(jnp.ones_like(seed) if metric is None else metric, one)
        last = jnp.zeros_like(weights).at[-1].set(1.)

        def norm(v):
            return jnp.sqrt(jnp.sum(weights*v*v))

        def correct(current, tangent, length):
            crossing = current[-1]+length*tangent[-1] >= 1.
            step = jnp.where(crossing, (1.-current[-1])/jnp.where(crossing, tangent[-1], 1.), length)
            predict = current+step*tangent
            predict = predict.at[-1].set(jnp.where(crossing, one, predict[-1]))
            row = jnp.where(crossing, last, weights*tangent)
            # A small step can leave even the uncorrected predictor within
            # the user's residual tolerance near a fold. Resolve its O(h^2)
            # normal error down to a scale set by floating-point precision.
            floor = 128*jnp.finfo(current.dtype).eps*jnp.maximum(1., jnp.max(jnp.abs(current)))
            local_tol = jnp.minimum(tol, jnp.maximum(floor, .1*step**2))

            def error(y):
                valid = jnp.all(jnp.isfinite(y)) & (y[-1] >= 0.) & (y[-1] <= 1.)
                if admissible is not None:
                    valid &= admissible(y[:-1])
                return jax.lax.cond(valid,
                    lambda: jnp.append(equation(y[:-1], y[-1]), row @ (y-predict)),
                    lambda: jnp.full_like(y, jnp.nan))

            def move(state):
                y, f, count, _, _ = state
                pre = None if inverse is None else inverse(y[:-1], y[-1])
                delta, valid, lin = bordered_step(
                    equation, y, row, -f, preconditioner=pre,
                    maxiter=3, restart=12, rtol=1.e-6, memory=memory)
                # A small linear residual alone can still send Newton into
                # a two-cycle near a pole. Shorten the correction before
                # rejecting this whole arclength step.
                def shorten(search):
                    alpha, _, _, _ = search
                    trial = y+alpha*delta
                    trial = trial.at[-1].set(jnp.where(crossing, one, trial[-1]))
                    local = norm(trial-predict) <= .5*step
                    g = jax.lax.cond(local, lambda: error(trial), lambda: jnp.full_like(f, jnp.nan))
                    decrease = jnp.linalg.norm(g) <= (1-1.e-4*alpha)*jnp.linalg.norm(f)
                    return alpha*.5, trial, g, decrease

                _, trial, g, improved = jax.lax.while_loop(
                    lambda s: valid & ~s[3] & (s[0] >= .125), shorten, (one, y, f, False))
                return jnp.where(improved, trial, y), jnp.where(improved, g, f), count+1, lin, improved

            def running(state):
                _, f, count, _, improved = state
                return (improved & (count < max_iter) & jnp.all(jnp.isfinite(f))
                        & (jnp.max(jnp.abs(f)) >= local_tol))

            y, f, count, lin, _ = jax.lax.while_loop(
                running, move, (predict, error(predict), jnp.int32(0), zero, True))
            residual = jnp.max(jnp.abs(f))
            distance = norm(y-predict)
            valid = (residual < local_tol) & (distance <= .5*step) & (norm(y-current) > 0.)
            slope, orbital = jnp.full_like(zero, jnp.nan), jnp.int32(-1)
            ok = valid
            if slope_check is not None:
                slope, orbital = jax.lax.cond(valid, lambda: slope_check(y[:-1], y[-1]),
                                              lambda: (slope, orbital))
                ok &= jnp.isfinite(slope) & (slope > 1.e-10)
            record = ContinuationTrace(y[-1], ok, residual, step, distance, count, lin,
                                       valid, tangent[-1], slope, orbital)
            return y, record

        def advance(state):
            point, tangent, length, index, trace = state
            trial, record = correct(point, tangent, length)
            accepted = record.accepted
            direction = trial-point
            new_tangent = direction/jnp.where(accepted, norm(direction), 1.)
            increase = (record.iterations <= 3) & (record.correction < .15*length)
            next_length = jnp.where(increase, jnp.minimum(ds, length*1.5), length)
            trace = jax.tree.map(lambda a, b: a.at[index].set(b), trace, record)
            return (jnp.where(accepted, trial, point), jnp.where(accepted, new_tangent, tangent),
                    jnp.where(accepted, next_length, .5*length), index+1, trace)

        def running(state):
            point, _, length, i, _ = state
            return (point[-1] < 1.) & (length >= ds/2**18) & (i < limit)

        empty = jnp.full((limit,), jnp.nan, seed.dtype)
        mask = jnp.zeros((limit,), dtype=bool)
        log = ContinuationTrace(empty, mask, empty, empty, empty,
                                jnp.zeros((limit,), jnp.int32), empty, mask, empty, empty,
                                jnp.full((limit,), -1, jnp.int32))
        tangent = jnp.append(first_slope(seed), one)
        start = (jnp.append(seed, jnp.asarray(strength, dtype=seed.dtype)),
                 tangent/norm(tangent), ds, 0, log)
        return jax.lax.while_loop(running, advance, start)

    point, _, _, tries, trace = stopped_trajectory(forward, initial)
    return point, tries, trace


def arclength_seed(initial, equation, first_slope, *, steps, max_iter, tol, method,
                   inverse=None, admissible=None, slope_check=None, metric=None, memory=None):
    """Require a full-strength endpoint and stop all predictor/corrector AD."""
    point, tries, trace = _trace_path(
        initial, equation, first_slope, ds=1./steps, limit=8*steps+24,
        max_iter=max_iter, tol=tol, inverse=inverse, admissible=admissible,
        slope_check=slope_check, metric=metric, memory=memory)

    def fail(s, i, trial):
        if float(s) == 1.:
            return
        if trial.accepted:
            reason = "attempt limit"
        elif trial.corrector_converged:
            reason = (f"physical check on MO {int(trial.slope_orbital)+1}, "
                      f"partial slope {float(trial.min_qp_slope):.4g}")
        else:
            reason = "Newton corrector or local displacement check"
        raise ArithmeticError(
            f"{method} arclength stopped at lambda={float(s):.10g} after {int(i)} attempts "
            f"({reason} at lambda={float(trial.coupling):.10g}, "
            f"residual {float(trial.residual):.3e}, linear residual {float(trial.linear_residual):.3e}).")

    last = jax.tree.map(lambda x: x[tries-1], trace)
    jax.lax.cond(point[-1] == 1., lambda: None, lambda: jax.debug.callback(
        fail, point[-1], tries, last))
    return point[:-1], trace
