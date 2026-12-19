"""Numerical multipole predictor and coupled corrections for molecular evGW.

Only the final CD residual defines a physical root and its response. All
spectral basis changes, grid choices and secant updates are stopped under AD.
"""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import array_device, workspace_bytes
from ..solvers.nonlinear.diis import DIIS_SPACE, diis_extrapolate
from ._continuation import stopped_trajectory


class EVIterations(NamedTuple):
    predictor_steps: jax.Array
    cd_steps: jax.Array
    repaired: jax.Array
    initial_cd_residual: jax.Array


def _inputs(data, x, rows, green, occupied, virtual):
    """Build the one transition-space model shared by RI and four-center."""
    plan = data["plan"]
    t = len(occupied)*len(virtual)
    g = len(green)
    n = x.size
    # dRPA eigensystem, live and fixed pole tensors, one grid of probes,
    # and the coupled inverse. No orbital or pole is truncated to fit.
    words = 10*t*t + 12*n*n + t*g*(12*len(rows)+6*32)
    words += 4*DIIS_SPACE*n + 6*(DIIS_SPACE+1)**2
    workspace_bytes(plan.max_memory, device=array_device(x),
                    resident_bytes=plan.resident_bytes+plan.working_bytes+words*x.dtype.itemsize)
    if "vertices" in data:
        v = data["vertices"]
        ov = v["b_ov"].reshape(v["b_ov"].shape[0], t)
        matrix = ov.T @ ov
        pair = ov.T @ v["b_mp"].reshape(ov.shape[0], len(rows)*g)
        left, right = v["b_pm"], v["b_mp"]
    else:
        matrix = data["matrix"]
        pair = data["right"].transpose(1, 0, 2).reshape(t, len(rows)*g)
        left, right = data["left_r"], data["right"]
    symmetric = (jnp.allclose(left, right, atol=1.e-12, rtol=1.e-10)
                 & jnp.allclose(matrix, matrix.T, atol=1.e-12, rtol=1.e-10))
    return matrix, pair, symmetric


def _screen(x, matrix, pair, i, a, ng):
    gaps = (x[a]-x[i, None]).reshape(-1)
    from .poles import transition_poles
    omega, couplings = transition_poles(gaps, matrix, pair)
    weights = (couplings**2/(2*omega[:, None])).reshape(gaps.size, -1, ng)
    return omega, weights.transpose(1, 0, 2)


def _model(offset, weights, width2):
    """Real part of a broadened pole sum and derivatives w.r.t. offsets."""
    inv = 1/(offset**2+width2)
    return (jnp.sum(weights*inv*offset, axis=(-2, -1)),
            jnp.sum(weights*inv*(width2*inv-offset**2*inv), axis=-2))


def _repair(x, base, poles, weights, width2, mask, span):
    """Probe only suspect external orbitals at fixed G and W."""
    def one(p):
        def equation(w):
            sigma, derivative = _model(w[:, None, None]-poles, weights[p], width2)
            return w-base[p]-sigma, 1-derivative.sum(-1)

        grid = x[p]+span*jnp.linspace(-1., 1., 129)
        # A short tile bounds grid scratch independently of the number of roots.
        f = jax.lax.map(lambda chunk: equation(chunk)[0],
                        jnp.pad(grid, (0, 31), mode="edge").reshape(-1, 32)).ravel()[:grid.size]
        hit = (f[:-1] <= 0.) & (f[1:] > 0.)
        # Rank upward crossings by largest provisional local weight. The
        # physical CD corrector below independently validates the endpoint.
        _, idx = jax.lax.top_k(jnp.where(hit, f[:-1]-f[1:], -jnp.inf), 12)
        lo, hi = grid[idx], grid[idx+1]
        denom = f[idx+1]-f[idx]
        w = lo-f[idx]*(hi-lo)/jnp.where(hit[idx], denom, 1.)

        def polish(_, value):
            error, slope = equation(value)
            return value-error/jnp.where(jnp.abs(slope) > 1.e-10, slope, 1.)

        w = jax.lax.fori_loop(0, 5, polish, w)
        error, slope = equation(w)
        ok = (hit[idx] & (jnp.abs(error) < 1.e-7) & (slope > 1.e-10)
              & jnp.isfinite(slope) & (w >= lo) & (w <= hi))
        best = jnp.argmin(jnp.where(ok, slope, jnp.inf))
        return jnp.where(jnp.any(ok), w[best], x[p])

    indices = jnp.nonzero(mask, size=x.size)[0]

    def replace(k, values):
        p = indices[k]
        return values.at[p].set(one(p))

    return jax.lax.fori_loop(0, mask.sum(), replace, x)


def _on_shell_start(initial, base, rows, evaluate, nocc, max_iter, tol):
    """Use one short damped on-shell history to locate a local branch.

    Step in the real pole model at the requested width before correcting
    for the CD convention. Keep the best tested iterate if mixing stalls.
    A warm start has max_iter=1 and skips this entire search.
    """
    history = jnp.zeros((DIIS_SPACE, rows.size), initial.dtype)
    zero = jnp.int32(0)
    empty = (history, history, zero, zero)
    limit = jnp.minimum(DIIS_SPACE, max_iter-1)

    def advance(state):
        x, best, norm, k, ring = state
        sigma = evaluate(x)
        error = base[rows] + sigma - x[rows]
        size = jnp.max(jnp.abs(error))
        improved = size < norm
        best = jnp.where(improved, x, best)
        norm = jnp.where(improved, size, norm)
        damped = x[rows]+.7*error
        mixed, *updated = diis_extrapolate(damped, error, *ring)
        # Discard a runaway extrapolation along with its residual history.
        local = jnp.max(jnp.abs(mixed-x[rows])) < jnp.maximum(.15, 5*size)
        ring = jax.tree.map(lambda a, b: jnp.where(local, a, b), tuple(updated), empty)
        trial = x.at[rows].set(jnp.where(local, mixed, damped))
        occ = jnp.arange(x.size) < nocc
        gap = jnp.min(jnp.where(occ, jnp.inf, trial))-jnp.max(jnp.where(occ, trial, -jnp.inf))
        valid = jnp.all(jnp.isfinite(trial)) & (gap > 0.)
        return jnp.where(valid, trial, best), best, norm, k+1, ring

    _, best, _, k, _ = jax.lax.while_loop(
        lambda s: (s[3] < limit) & (s[2] >= tol),
        advance, (initial, initial, jnp.array(jnp.inf, initial.dtype), 0, empty))
    return best, k


@partial(jax.jit, static_argnames=("update_w",))
def _predict(initial, base, reference, matrix, pair, rows, green, i, a,
             signs, update_w, eta, max_iter, tol, nocc):
    """Update the G poles together. Reuse W0 or refresh dRPA as requested."""
    # 2*eta follows the scale of the CD retarded denominators. This
    # Lorentzian approximation is never used to certify a CD root.
    width2 = (2*eta)**2
    fixed = None if update_w else _screen(reference, matrix, pair, i, a, green.size)
    eye = jnp.eye(initial.size, dtype=initial.dtype)

    def spectrum(x):
        omega, weights = _screen(x, matrix, pair, i, a, green.size) if update_w else fixed
        return x[green]+omega[:, None]*signs, weights

    def on_shell(x):
        poles, weights = spectrum(x)
        return _model(x[rows, None, None]-poles, weights, eta**2)[0]

    seed, used = _on_shell_start(initial, base, rows, on_shell, nocc, max_iter, tol)

    def step(state):
        x, k, since, scans, repaired, _, _ = state
        poles, weights = spectrum(x)
        sigma, derivative = _model(x[rows, None, None]-poles, weights, width2)
        f = x[rows]-base[rows]-sigma
        slope = 1-derivative.sum(-1)
        # Frozen rows stay identity. W changes between sweeps but its
        # derivative is only needed in the final physical response.
        jac = eye.at[rows, rows].set(slope)
        jac = jac.at[rows[:, None], green].add(derivative)
        error = jnp.max(jnp.abs(f))
        done = (error < tol) & jnp.all(slope > 1.e-10)
        stalled = since >= 8
        inspect = (stalled | (error < 1.e-8)) & ~done
        # Search the dominant residuals, keeping every orbital in G/W.
        mask = (slope <= 0.) | (stalled & (jnp.abs(f) > jnp.maximum(1.e-5, .1*error)))
        span = jnp.minimum(.35, .07*(1+scans))
        new = jax.lax.cond(inspect & jnp.any(mask),
            lambda: _repair(x[rows], base[rows], poles, weights, width2, mask, span),
            lambda: x[rows])
        changed = jnp.abs(new-x[rows]) > 1.e-7
        trial = jax.lax.cond(jnp.any(changed),
            lambda: x.at[rows].set(new),
            lambda: x-jnp.clip(jnp.linalg.solve(jac, jnp.zeros_like(x).at[rows].set(f)), -.05, .05))
        occ = jnp.arange(trial.size) < nocc
        gap = jnp.min(jnp.where(occ, jnp.inf, trial))-jnp.max(jnp.where(occ, trial, -jnp.inf))
        valid = jnp.all(jnp.isfinite(trial)) & (gap > 0)
        stop = done | ~valid | (k+1 >= max_iter)
        return (jnp.where(stop, x, trial), k+1, jnp.where(inspect, 0, since+1),
                scans+inspect, repaired.at[rows].max(changed & ~stop), stop, jac)

    x, k, _, _, repaired, _, jac = jax.lax.while_loop(
        lambda state: ~state[-2], step, (seed, used, 0, 0, jnp.zeros(initial.shape, bool), False, eye))
    inverse = jnp.linalg.solve(jac, eye)
    return x, k, repaired, jnp.where(jnp.all(jnp.isfinite(inverse)), inverse, eye)


def adaptive_root(residual, initial, reference, data, *, orbs, green, occupied, virtual,
                  nocc, update_w, eta, max_iter, tol, damping, warm_start=False):
    """One physical CD residual per candidate, with inverse secant updates."""
    rows, m, i, a = (jnp.asarray(ids, dtype=jnp.int32) for ids in (orbs, green, occupied, virtual))
    base = reference+data["delta_v"]
    signs = jnp.where(m < nocc, -1., 1.)
    computed = jnp.zeros_like(reference, bool).at[rows].set(True)

    if not (green and occupied and virtual):
        # With no poles the exact equation is affine, including frozen levels.
        x = jax.lax.stop_gradient(jnp.where(computed, base, reference))
        norm = jax.lax.stop_gradient(jnp.max(jnp.abs(residual(x))))
        info = EVIterations(jnp.int32(0), jnp.int32(1), jnp.zeros_like(computed), norm)
        return x, norm, norm < tol, None, info

    matrix, pair, symmetric = _inputs(data, initial, orbs, green, occupied, virtual)
    # A caller-supplied spectrum fixes the starting branch. Only form its
    # inverse model, without replacing any entries by another spectral root.
    sweeps = 1 if warm_start else min(max_iter, 64)

    def forward(start):
        seed, k, repaired, h = _predict(start, base, reference, matrix, pair, rows,
            m, i, a, signs, update_w, eta, sweeps, min(1.e-10, tol), nocc)
        f0 = residual(seed)
        norm = lambda f: jnp.max(jnp.abs(f))

        def step(state):
            x, error, h, it = state
            trial = x-jnp.clip((1-damping)*(h@error), -.05, .05)
            trial = jnp.where(computed, trial, reference)
            valid = (jnp.all(jnp.isfinite(trial)) &
                     (trial[:nocc].max() < trial[nocc:].min()))
            f = jax.lax.cond(valid, lambda: residual(trial),
                             lambda: jnp.full_like(error, jnp.nan))
            change = f-error
            denom = change @ change
            update = jnp.outer(trial-x-h@change, change)
            scale = jnp.maximum(norm(f), norm(error))
            use = denom > jnp.finfo(f.dtype).eps*scale**2
            candidate = h + update/jnp.where(use, denom, 1.)
            h = jnp.where(use & jnp.all(jnp.isfinite(candidate)), candidate, h)
            return trial, f, h, it+1

        def running(state):
            n = norm(state[1])
            return (state[-1] < max_iter) & jnp.isfinite(n) & (n >= tol)

        x, f, h, it = jax.lax.while_loop(running, step, (seed, f0, h, 1))
        return x, norm(f), h, EVIterations(k, it, repaired, norm(f0))

    energy, norm, h, info = stopped_trajectory(forward, initial)
    return energy, norm, symmetric & jnp.isfinite(norm) & (norm < tol), h, info
