"""Batched independent real scalar roots, with optional AD frequency slopes.

The callback must be elementwise in x: its Jacobian is diagonal. For coupled
systems use the general nonlinear/root interfaces. Physics-specific branch
selection and implicit response remain the caller's responsibility.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class ScalarRootConfig:
    method: str = 'newton'
    ftol: float = 1e-6
    xtol: float = 1e-6
    maxiter: int = 100
    step_cap: float = .05
    slope_floor: float = 1e-10
    max_backtrack: int = 4

    def __post_init__(self):
        if self.method != 'newton':
            raise ValueError('Scalar root method must be newton')
        for name in ('ftol', 'xtol', 'step_cap', 'slope_floor'):
            if not isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('maxiter', 'max_backtrack'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < (0 if name == 'max_backtrack' else 1):
                raise ValueError(f'Invalid scalar root limit: {name}')


class ScalarRootResult(NamedTuple):
    roots: object
    residual: object
    converged: object
    iterations: object
    function_evaluations: object
    derivative_evaluations: object
    backtracks: object
    newton_steps: object


def bisect(function, lower, upper, *, tolerance=1e-12, maxiter=100):
    """Batched bracketed continuous scalar roots; returns (roots, converged).

    This is a primal solver. Use attach_root for derivatives of an isolated
    root; branch decisions of bisection do not define its physical derivative.
    """
    if tolerance <= 0 or not isfinite(tolerance) or maxiter < 1:
        raise ValueError('Bisection requires positive tolerance and maxiter')
    lo, hi = jnp.asarray(lower), jnp.asarray(upper)
    fl, fh = function(lo), function(hi)
    valid = (lo <= hi) & jnp.isfinite(fl) & jnp.isfinite(fh) & (jnp.sign(fl)*jnp.sign(fh) <= 0)
    def step(_, state):
        lo, hi, fl = state
        mid = lo+(hi-lo)/2
        fm = function(mid)
        left = jnp.sign(fl)*jnp.sign(fm) <= 0
        exact = fm == 0
        return jnp.where(exact,mid,jnp.where(left,lo,mid)), jnp.where(left,mid,hi), jnp.where(exact,0.,jnp.where(left,fl,fm))
    lo, hi, _ = jax.lax.fori_loop(0, maxiter, step, (lo, hi, fl))
    roots = lo+(hi-lo)/2
    residual = function(roots)
    valid &= jnp.isfinite(residual) & (jnp.abs(residual) <= tolerance)
    return roots, valid


class _State(NamedTuple):
    x: object
    fx: object
    slope: object
    best_x: object
    best_f: object
    done: object
    converged: object
    step: object
    iterations: object
    evaluations: object
    derivatives: object
    backtracks: object
    newton_steps: object


def solve_scalar_roots(function, x0, *, x1=None, config=None, scan=False,
                       masked_function=None):
    """Solve independent roots; scan=True differentiates the finite trajectory.

    Newton uses JVP slopes and halves residual-increasing steps. A singular
    slope or exhausted line search stops the affected lane. Return its best
    finite iterate with converged=False. Counts refer to batch evaluations.
    In scan mode, recompute accepted steps to keep rejected domain errors
    out of the differentiated trajectory.
    """
    cfg = ScalarRootConfig() if config is None else config
    x0 = jnp.asarray(x0)
    if x0.ndim != 1 or not jnp.issubdtype(x0.dtype, jnp.floating):
        raise ValueError('Independent scalar roots require a real floating (n,) vector')
    x1 = x0 + 1e-4 if x1 is None else jnp.asarray(x1, dtype=x0.dtype)
    if x1.shape != x0.shape:
        raise ValueError('Initial root vectors must have equal shapes')

    def value_slope(x):
        return jax.jvp(function, (x,), (jnp.ones_like(x),))

    f0 = function(x0)
    f1, slope = value_slope(x1)
    if f0.shape != x0.shape or f1.shape != x0.shape or jnp.iscomplexobj(f1):
        raise ValueError('Residual must be a real vector with the same shape as x')
    better = jnp.isfinite(f1) & (~jnp.isfinite(f0) | (jnp.abs(f1) < jnp.abs(f0)))
    zeros = jnp.zeros(x0.shape, dtype=jnp.int32)
    flags = jnp.zeros_like(x0, dtype=bool)
    state = _State(x1, f1, slope, jnp.where(better, x1, x0),
                   jnp.where(better, f1, f0), flags, flags,
                   jnp.array(0), zeros, jnp.array(2), jnp.array(1), jnp.array(0), zeros)

    def body(s):
        active = ~s.done
        usable = active & jnp.isfinite(s.slope) & (jnp.abs(s.slope) >= cfg.slope_floor)
        step = jnp.clip(s.fx / jnp.where(usable, s.slope, 1.), -cfg.step_cap, cfg.step_cap)
        candidate = jnp.where(usable, s.x-step, s.x)

        def evaluate(x):
            fun = function if masked_function is None else lambda w: masked_function(w, usable)
            if scan:
                return jax.lax.stop_gradient(fun(x)), jnp.zeros_like(x)
            return jax.jvp(fun, (x,), (jnp.ones_like(x),))

        def bad(value):
            return usable & (~jnp.isfinite(value) | (jnp.abs(value) > jnp.abs(s.fx)))

        def backtrack(_, carry):
            xc, fc, sc, count = carry
            reject = bad(fc)
            def shorten():
                trial = jnp.where(reject, .5*(s.x+xc), xc)
                return trial, *evaluate(trial), count+1
            return jax.lax.cond(jnp.any(reject), shorten, lambda: carry)

        candidate, fc, sc, count = jax.lax.fori_loop(
            0, cfg.max_backtrack, backtrack, (candidate, *evaluate(candidate), jnp.array(0)))
        accepted = usable & ~bad(fc)
        candidate = jnp.where(accepted, candidate, s.x)
        if scan:
            fc, sc = value_slope(candidate)
        fc = jnp.where(accepted, fc, s.fx)
        sc = jnp.where(accepted, sc, s.slope)
        done = accepted & (jnp.abs(candidate-s.x) < cfg.xtol) & (jnp.abs(fc) < cfg.ftol)
        better = accepted & (~jnp.isfinite(s.best_f) | (jnp.abs(fc) < jnp.abs(s.best_f)))
        return _State(candidate, fc, sc, jnp.where(better,candidate,s.best_x),
                      jnp.where(better,fc,s.best_f), done | ~accepted, s.converged | done,
                      s.step+1, s.iterations+active.astype(jnp.int32),
                      s.evaluations+count+1+int(scan), s.derivatives+(1 if scan else count+1),
                      s.backtracks+count, s.newton_steps+accepted.astype(jnp.int32))

    if scan:
        def scan_body(s, _):
            return jax.lax.cond(jnp.all(s.done), lambda x:x, body, s), None
        state, _ = jax.lax.scan(scan_body, state, None, length=cfg.maxiter)
    else:
        state = jax.lax.while_loop(lambda s:(s.step < cfg.maxiter) & ~jnp.all(s.done), body, state)
    return ScalarRootResult(jnp.where(state.converged,state.x,state.best_x),
        jnp.where(state.converged,state.fx,state.best_f), state.converged, state.iterations,
        state.evaluations,state.derivatives,state.backtracks,state.newton_steps)
