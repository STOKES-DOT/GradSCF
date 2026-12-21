"""Numerical multipole predictor and coupled corrections for molecular evGW.

Only the final physical residual defines a root and its response. All
spectral basis changes, grid choices and secant updates are stopped under AD.
"""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import array_device, array_storage_bytes, workspace_bytes
from ..solvers.nonlinear.diis import DIIS_SPACE, diis_extrapolate
from ._continuation import stopped_trajectory
from ._drpa import projected_spectrum, projection_bytes
from ._graphical import crossing_estimates
from ._subspace import cluster_labels
from .outer_response import occupation_gap
from .spectral import projected_weight


_PREDICTOR_CAP = 64


class EVIterations(NamedTuple):
    """Stopped diagnostics. Competing peaks concern the predictor only."""

    predictor_steps: jax.Array
    cd_steps: jax.Array
    repaired: jax.Array
    initial_cd_residual: jax.Array
    rank_used: jax.Array | None = None
    competing: jax.Array | None = None


class _ProjectedWeights(NamedTuple):
    """Signed couplings, either already projected or streamed one row at a time."""
    omega: jax.Array
    projection: jax.Array | None
    vertices: jax.Array

    def coupling(self, p):
        if self.projection is None:
            return self.vertices[p]
        return self.projection @ self.vertices[:, p, :]

    def materialize(self):
        signed = jax.lax.map(self.coupling, jnp.arange(self.vertices.shape[1]))
        return _ProjectedWeights(self.omega, None, signed)

    def row(self, p):
        return self.coupling(p)**2 / (2*self.omega[:, None])


class _CacheablePair(NamedTuple):
    """Static layout tag for RI rows that fit one signed pole projection."""
    vertex: jax.Array
    ordered: jax.Array


def _stream_pairs(t, p, g, item):
    return 12*t*g*p*item > 128 << 20


def _inputs(data, x, rows, green, occupied, virtual, drpa_rank=None, *, symmetric_pairs=False):
    """Build the one transition-space model shared by RI and four-center."""
    plan = data["plan"]
    g = len(green)
    spin = virtual is None
    t = sum(n*(g-n) for n in occupied) if spin else len(occupied)*len(virtual)
    v = data.get("vertices")
    q = (v[0] if spin else v)["b_ov"].shape[0] if v is not None else 0
    n = x.size
    # The predictor completes before the physical CD corrector starts.
    # Keep the coupled inverse, but release its spectral scratch between stages.
    item = x.dtype.itemsize
    reduced = drpa_rank is not None and drpa_rank < t
    stream = "vertices" in data and _stream_pairs(t, len(rows), g, item)
    if reduced:
        # Projection and flagged-orbital repairs run in separate stages.
        repairs = item*drpa_rank*(q+g*(12+6*32))
        scratch = max(projection_bytes(t, q, drpa_rank), repairs)
    else:
        words = 10*t*t + t*g*(12*(1 if stream else len(rows))+6*32)
        if stream:
            words += 4*t*q
        scratch = words*item
    if spin:
        scratch += item*q*(2*t+2*len(rows)*g)
    # The signed block uses at most nine streamed columns, below the
    # 32-probe scan budget. Also reserve the small complex Schur solve.
    scratch += 32*item*min(_MAX_BLOCK, len(rows))**2
    history = 13*n*n + 4*DIIS_SPACE*n + 6*(DIIS_SPACE+1)**2
    # The evGW0 charge preconditioner is already included in the CD plan
    # and can stay live throughout the spectral prediction.
    fixed = array_storage_bytes(*jax.tree.leaves(data.get("fixed_ri")))
    peak = max(plan.working_bytes, scratch + fixed)
    spare = workspace_bytes(plan.max_memory, device=array_device(x),
                            resident_bytes=plan.resident_bytes + history*item + peak)
    if v is not None:
        if spin:
            # Fold multiplicity into OV only, as in _spin_conventional.prepare.
            ov = jnp.concatenate([s["b_ov"].reshape(q, -1) for s in v], axis=1)/jnp.sqrt(2.)
            left, right = (jnp.concatenate([s[key] for s in v], axis=1)
                           for key in ("b_pm", "b_mp"))
        else:
            ov = v["b_ov"].reshape(q, t)
            left, right = v["b_pm"], v["b_mp"]
        if reduced:
            return None, (ov, right), jnp.allclose(left, right, atol=1.e-12, rtol=1.e-10)
        # The predictor and CD workspaces do not overlap. Reuse an
        # existing real W0 spectrum before forming any transition Gram.
        vertex = .5*(left+right) if symmetric_pairs else right
        if stream:
            fits = scratch + fixed + item*t*len(rows)*g <= peak + spare
            pair = _CacheablePair(ov.T, vertex) if fits else (ov.T, vertex)
            poles = getattr(data.get("fixed_ri"), "inverse", None)
            if isinstance(poles, tuple) and len(poles) == 2:
                valid = jnp.all(jnp.isfinite(poles[0]) & (poles[0] > 0.))
                return poles, pair, valid & jnp.allclose(left, right, atol=1.e-12, rtol=1.e-10)
        else:
            pair = ov.T @ vertex.reshape(q, len(rows)*g)
        matrix = ov.T @ ov
    else:
        matrix = data["matrix"]
        left, right = data["left_r"], data["right"]
        vertex = .5*(left+right) if symmetric_pairs else right
        pair = vertex.transpose(1, 0, 2).reshape(t, len(rows)*g)
    symmetric = (jnp.allclose(left, right, atol=1.e-12, rtol=1.e-10)
                 & jnp.allclose(matrix, matrix.T, atol=1.e-12, rtol=1.e-10))
    return matrix, pair, symmetric


def _gaps(x, i, a, ng):
    if a is None:
        from ._spin_conventional import transition_gaps
        return transition_gaps(x.reshape(2, ng), i)
    return (x[a]-x[i, None]).reshape(-1)


def _screen(x, matrix, pair, i, a, ng, drpa_rank=None):
    if isinstance(matrix, tuple):
        omega, projection = matrix
        return omega, _ProjectedWeights(omega, projection, pair[1])
    gaps = _gaps(x, i, a, ng)
    if matrix is None:
        ov, ordered = pair
        reduced = projected_spectrum(gaps, ov*(2*jnp.sqrt(gaps)), drpa_rank)
        return reduced.omega, _ProjectedWeights(reduced.omega, reduced.amplitudes, ordered)
    from .poles import transition_poles
    if isinstance(pair, tuple):
        vertex, ordered = pair
        omega, projection = transition_poles(gaps, matrix, vertex)
        return omega, _ProjectedWeights(omega, projection, ordered)
    omega, couplings = transition_poles(gaps, matrix, pair)
    signed = couplings.reshape(gaps.size, -1, ng).transpose(1, 0, 2)
    return omega, _ProjectedWeights(omega, None, signed)


def _model(offset, weights, width2):
    """Real part of a broadened pole sum and derivatives w.r.t. offsets."""
    inv = 1/(offset**2+width2)
    return (jnp.sum(weights*inv*offset, axis=(-2, -1)),
            jnp.sum(weights*inv*(width2*inv-offset**2*inv), axis=-2))


def _row_poles(poles, row, count):
    return poles if poles.ndim == 2 else poles[row // (count//2)]


def _evaluate_rows(x, poles, weights, width2):
    if (isinstance(weights, _ProjectedWeights) and weights.projection is None
            and not _stream_pairs(weights.omega.size, x.size, weights.vertices.shape[-1],
                                  weights.vertices.dtype.itemsize)):
        weights = weights.vertices**2/(2*weights.omega[None, :, None])
    if isinstance(weights, _ProjectedWeights):
        def apply(p):
            return _model(x[p]-_row_poles(poles, p, x.size), weights.row(p), width2)
        return jax.lax.map(apply, jnp.arange(x.size))
    # Broadcast within each spin, without padding a cross-spin Green bath.
    if poles.ndim == 2:
        offset = x[:, None, None]-poles
    else:
        offset = (x.reshape(2, -1, 1, 1)-poles[:, None]).reshape(weights.shape)
    return _model(offset, weights, width2)


class _TraceGroups(NamedTuple):
    """Represent a cluster by its first requested row, in the caller's order."""
    leader: jax.Array
    size: jax.Array

    def mean(self, values):
        scale = self.size.reshape((-1,)+(1,)*(values.ndim-1))
        return jnp.zeros_like(values).at[self.leader].add(values)[self.leader]/scale


def _predictor_groups(reference, base, rows, nocc, *, tolerance=1.e-6):
    """Use a trace seed only for complete reference and static multiplets."""
    counts = jnp.asarray(nocc).reshape(-1, 1)
    levels = reference.reshape(counts.size, -1)
    n = levels.shape[1]
    sector = 2*jnp.arange(counts.size)[:, None] + (jnp.arange(n) >= counts)
    order = (jnp.argsort(levels, axis=1)+n*jnp.arange(counts.size)[:, None]).ravel()
    same = jnp.diff(sector.ravel()[order]) == 0
    labels = cluster_labels(reference[order], jnp.where(same, tolerance, -jnp.inf))
    labels = jnp.zeros_like(labels).at[order].set(labels)
    group = labels[rows]
    ids = jnp.arange(rows.size, dtype=jnp.int32)
    first = jnp.full_like(labels, rows.size).at[group].min(ids)
    size = jnp.zeros_like(labels).at[labels].add(1)
    complete = size == jnp.zeros_like(labels).at[group].add(1)
    high = jnp.full_like(base, -jnp.inf).at[labels].max(base)
    low = jnp.full_like(base, jnp.inf).at[labels].min(base)
    use = (complete & (high-low <= tolerance))[group]
    return _TraceGroups(jnp.where(use, first[group], ids), jnp.where(use, size[group], 1))


_SWEEP_GROUPS = 16


def _crowded(suspect, groups, spins):
    """Keep the ordinary branch search if one repair panel covers each spin."""
    leaders = jnp.zeros_like(suspect).at[groups.leader].max(suspect)
    return jnp.any(leaders.reshape(spins, -1).sum(axis=1) > _SWEEP_GROUPS)


def _repair_mask(error, slope, groups):
    """Prioritize whole multiplets by their share of the squared residual."""
    power = jnp.zeros_like(error).at[groups.leader].add(error**2)
    # Limit the ordinary work to 16 groups before ties. Nonpositive
    # slopes require a search even at an apparent zero of the residual.
    ranked = jax.lax.top_k(power, min(error.size, _SWEEP_GROUPS))[0]
    count = jnp.sum(jnp.cumsum(ranked) < .8*jnp.sum(power))
    cutoff = ranked[jnp.minimum(count, ranked.size-1)]
    selected = (power > 0.) & (power >= cutoff*(1.-1.e-12))
    return selected[groups.leader] | (slope <= 1.e-10)


class _Sweep(NamedTuple):
    priority: jax.Array
    leaders: jax.Array
    enabled: jax.Array


def _sweep_order(x, signs, green, groups, enabled=True):
    """Order holes downwards and particles upwards within each spin."""
    direction = jnp.zeros_like(x).at[green].set(signs)
    priority = jnp.where(enabled, groups.mean(direction*x), jnp.arange(x.size))
    return _Sweep(priority, groups.leader[green], enabled)


def _repair(x, base, poles, weights, width2, mask, span, *, incumbent=None, rank=False,
            groups=None, sweep=None):
    """Probe suspect external levels. Positive incumbent slopes request a competitor."""
    if isinstance(weights, _ProjectedWeights):
        get = weights.row
    else:
        get = weights if callable(weights) else weights.__getitem__

    def one(p, current):
        row = get(p)
        if groups is not None:
            # Average squared vertices, never the amplitudes. Stream the
            # partners to preserve the one-target workspace bound.
            members = jnp.nonzero(groups.leader == p, size=x.size)[0]
            row = jax.lax.fori_loop(1, groups.size[p], lambda j, r: r+get(members[j]), row)
            row = row/groups.size[p]
        bath = _row_poles(poles, p, x.size)
        if sweep is not None:
            # The poles in W0 stay fixed. Each updated G level shifts all its
            # satellite poles for the next row, within the same spin only.
            ids = sweep.leaders.reshape(-1, bath.shape[-1])[p // bath.shape[-1]]
            shift = current[ids]-x[ids]
            if incumbent is not None:
                # Competing roots must be scored against the same spectrum.
                shift = jnp.where(incumbent[p] > 0., 0., shift)
            bath = bath + jnp.where(sweep.enabled, shift, 0.)

        def equation(w):
            sigma, derivative = _model(w[:, None, None]-bath, row, width2)
            return w-base[p]-sigma, 1-derivative.sum(-1)

        radius = jnp.broadcast_to(span, x.shape)[p]
        grid = x[p]+radius*jnp.linspace(-1., 1., 129)
        # A short tile bounds grid scratch independently of the number of roots.
        f = jax.lax.map(lambda chunk: equation(chunk)[0],
                        jnp.pad(grid, (0, 31), mode="edge").reshape(-1, 32)).ravel()[:grid.size]
        z, roots = crossing_estimates(grid, f, jnp.diff(grid), grid[1:] == grid[-1])
        scores, idx = jax.lax.top_k(z, 12)
        lo, hi, w = grid[idx], grid[idx+1], roots[idx]

        def polish(_, state):
            value, left, right = state
            error, slope = equation(value)
            left = jnp.where(error <= 0., value, left)
            right = jnp.where(error >= 0., value, right)
            step = value-error/jnp.where(slope > 0., slope, 1.)
            inside = (slope > 0.) & (step >= left) & (step <= right)
            return jnp.where(inside, step, .5*(left+right)), left, right

        w, _, _ = jax.lax.fori_loop(0, 6, polish, (w, lo, hi))
        error, slope = equation(w)
        ok = ((scores > 0.) & (jnp.abs(error) < 1.e-7) & (slope > 1.e-10)
              & jnp.isfinite(slope) & (w >= lo) & (w <= hi))
        if incumbent is not None:
            # A competing peak is only a trial until the coupled check.
            other = (jnp.abs(w-x[p]) > jnp.sqrt(width2)) & (slope < 4*incumbent[p])
            ok &= (incumbent[p] <= 0.) | other
        best = jnp.argmin(jnp.where(ok, slope, jnp.inf))
        found = jnp.any(ok)
        return jnp.where(found, w[best], x[p]), jnp.where(found, slope[best], jnp.inf)

    if groups is not None:
        mask = jnp.zeros_like(mask).at[groups.leader].max(mask)
    indices = (jnp.nonzero(mask, size=x.size)[0] if sweep is None else
               jnp.argsort(jnp.where(mask, sweep.priority, jnp.inf)))

    def replace(k, state):
        p = indices[k]
        energy, slope = one(p, state[0])
        return state[0].at[p].set(energy), state[1].at[p].set(slope)

    result = jax.lax.fori_loop(0, mask.sum(), replace, (x, jnp.full_like(x, jnp.inf)))
    if groups is not None:
        energies, slopes = (v[groups.leader] for v in result)
        result = jnp.where(jnp.isfinite(slopes), energies, x), slopes
    return result if rank else result[0]


def on_shell_diis(initial, base, rows, evaluate, nocc, limit, tol, *,
                  damping=.3, diis_space=DIIS_SPACE):
    """Damped on-shell DIIS for a pole solution or a short CD prediction."""
    history = jnp.zeros((diis_space, rows.size), initial.dtype)
    zero = jnp.int32(0)
    empty = (history, history, zero, zero)

    def advance(state):
        x, best, norm, k, ring = state
        sigma = evaluate(x)
        error = base[rows] + sigma - x[rows]
        size = jnp.max(jnp.abs(error))
        improved = size < norm
        best = jnp.where(improved, x, best)
        norm = jnp.where(improved, size, norm)
        damped = x[rows]+(1.-damping)*error
        mixed, *updated = diis_extrapolate(damped, error, *ring) if diis_space else (damped, *ring)
        # Discard a runaway extrapolation along with its residual history.
        local = jnp.max(jnp.abs(mixed-x[rows])) < jnp.maximum(.15, 5*size)
        ring = jax.tree.map(lambda a, b: jnp.where(local, a, b), tuple(updated), empty)
        trial = x.at[rows].set(jnp.where(local, mixed, damped))
        valid = occupation_gap(trial, nocc) > 0
        return jnp.where(valid, trial, best), best, norm, k+1, ring

    _, best, norm, k, _ = jax.lax.while_loop(
        lambda s: (s[3] < limit) & (s[2] >= tol),
        advance, (initial, initial, jnp.array(jnp.inf, initial.dtype), 0, empty))
    return best, k, norm


def _on_shell_start(initial, base, rows, evaluate, nocc, max_iter, tol):
    """Short DIIS prefix. Reserve at least one step for the branch solver."""
    return on_shell_diis(initial, base, rows, evaluate, nocc, min(DIIS_SPACE, max_iter-1), tol)[:2]


_GAIN_RATIO = 1.05


def _promotions(slope, alternative):
    """Target the largest relative weight gains, preserving ties at the cutoff."""
    gain = jnp.where(alternative >= 1., slope/alternative, 0.)
    cutoff = jax.lax.top_k(gain, min(4, gain.size))[0][-1]
    return (gain > _GAIN_RATIO) & (gain >= cutoff*(1.-1.e-8))


# Keep the streamed temporary within the existing 32-frequency scan tile.
_MAX_BLOCK = 9


def _block_mass(p, x, base, poles, weights, groups, width):
    """Score a complete spin block in the stopped trace predictor."""
    size = min(x.size, _MAX_BLOCK)
    count = groups.size[p]
    members = jnp.nonzero(groups.leader == p, size=size)[0]
    scale = jnp.sqrt(2*weights.omega[:, None])
    bath = _row_poles(poles, p, x.size).ravel()

    def column(j, block):
        v = weights.coupling(members[j])/scale
        return block.at[:, j].set(v.ravel())

    vertices = jax.lax.fori_loop(0, count, column, jnp.zeros((bath.size, size), x.dtype))
    center = jnp.sum(jnp.where(groups.leader == p, x, 0.))/count
    static = base[p]*jnp.eye(size, dtype=x.dtype)
    return projected_weight(static, bath, vertices, center, width, count=count)


class _BranchTrial(NamedTuple):
    energy: jax.Array
    jacobian: jax.Array
    slope: jax.Array
    remaining: jax.Array
    focus: jax.Array
    mass: jax.Array


@partial(jax.jit, static_argnames=("update_w", "nocc", "drpa_rank", "max_iter"))
def _predict(initial, base, reference, matrix, pair, rows, green, i, a,
             signs, update_w, eta, max_iter, tol, nocc, drpa_rank=None, spectral_width=False):
    """Update the G poles together. Reuse W0 or refresh dRPA as requested."""
    # The legacy CD predictor estimates the resonant width as 2*eta.
    # For spectral broadening the physical pole sum uses eta directly.
    width2 = jnp.where(spectral_width, 1., 4.)*eta**2
    def screen(x):
        return _screen(x, matrix, pair, nocc if a is None else i, a, green.shape[-1], drpa_rank)
    fixed = None if update_w else screen(reference)
    if fixed is not None and max_iter > 1 and isinstance(pair, _CacheablePair):
        # Project once with the same row GEMM and retain signs for _block_mass.
        # Keep squaring inside each row, avoiding a second full-size tensor.
        omega, weights = fixed
        fixed = omega, weights.materialize()
    eye = jnp.eye(initial.size, dtype=initial.dtype)
    empty = jnp.zeros(initial.shape, bool)
    columns = green if green.ndim == 1 else jnp.repeat(green, rows.size//2, axis=0)

    def linearize(derivative):
        # Retain frozen identity rows. The live response also includes W.
        slope = 1-derivative.sum(-1)
        jac = eye.at[rows, rows].set(slope)
        return slope, jac.at[rows[:, None], columns].add(derivative)

    def inverse(jac):
        h = jnp.linalg.solve(jac, eye)
        return jnp.where(jnp.all(jnp.isfinite(h)), h, eye)

    def spectrum(x):
        omega, weights = screen(x) if update_w else fixed
        return x[green][..., None, :]+omega[:, None]*signs[..., None, :], weights

    if max_iter == 1:
        # A supplied branch only needs the initial linear model. Do not
        # trace a cold search, DIIS history or multiplet retries into it.
        poles, weights = spectrum(initial)
        _, derivative = _evaluate_rows(initial[rows], poles, weights, width2)
        _, jac = linearize(derivative)
        return initial, jnp.array(1), empty, inverse(jac), empty

    groups = _predictor_groups(reference, base, rows, nocc)
    ids = jnp.arange(rows.size, dtype=jnp.int32)
    eligible_sweep = (
        not update_w and rows.size == green.size == initial.size
        and _stream_pairs(fixed[0].size, rows.size, green.shape[-1], initial.dtype.itemsize)
    )
    if eligible_sweep:
        # G and the output can enumerate the same orbitals in different orders.
        green_rows = jnp.argsort(rows)[green]
    diagonal = base[rows]
    base = base.at[rows].set(groups.mean(diagonal))
    initial = initial.at[rows].set(groups.mean(initial[rows]))

    def on_shell(x):
        poles, weights = spectrum(x)
        return groups.mean(_evaluate_rows(x[rows], poles, weights, eta**2)[0])

    seed, used = _on_shell_start(initial, base, rows, on_shell, nocc, max_iter, tol)

    def step(state):
        x, k, since, scans, repaired, competing, backup, best, sweep, _, _ = state
        retry = backup.remaining > 0
        isolated = backup.focus >= 0
        poles, weights = spectrum(x)
        sigma, derivative = _evaluate_rows(x[rows], poles, weights, width2)
        f = x[rows]-diagonal-sigma
        # Once all physical pole rows are local to the current peak, finish
        # with their individual equations. This avoids extra CD corrections
        # for small splittings introduced by the trace seed.
        local = spectral_width & (jnp.max(jnp.abs(f)) < .05*eta)
        f, derivative = jax.lax.cond(local, lambda: (f, derivative),
            lambda: (x[rows]-base[rows]-groups.mean(sigma), groups.mean(derivative)))
        slope, jac = linearize(derivative)
        error = jnp.max(jnp.abs(f))
        positive = jnp.all(slope > 1.e-10)
        done = (error < tol) & positive
        # Only a fixed W0 has a common pole frame across the search.
        # Competing branches have their own acceptance and rollback policy.
        _, _, best_error, best_positive = best
        improve = ((positive & ~best_positive) |
                   ((positive == best_positive) & (error < best_error)))
        improve &= (not update_w) & ~retry & jnp.isfinite(error) & jnp.all(jnp.isfinite(jac))
        best = jax.tree.map(lambda a, b: jnp.where(improve, a, b),
                            (x, jac, error, positive), best)
        # Decide once at the damped seed. A small number of problematic
        # levels should not change the branch of an ordinary cold solve.
        large = jnp.abs(f) > jnp.maximum(1.e-5, .1*error)
        if eligible_sweep:
            crowded = _crowded(large | (slope <= 0.), groups, 2 if a is None else 1)
            sweep = jnp.where(k == used, crowded, sweep)
        stalled = since >= jnp.where(sweep, 4, 8)
        inspect = (stalled | (error < 1.e-8)) & ~done & (k+1 < max_iter) & ~retry
        mask = (slope <= 0.) | (stalled & large)
        order = None
        span = jnp.minimum(.35, .07*(1+scans))
        if eligible_sweep:
            mask = jnp.where(sweep, _repair_mask(f, slope, groups), mask)
            order = _sweep_order(x[rows], signs, green_rows, groups, sweep)
            radius = jnp.clip(2*groups.mean(jnp.abs(f)), 8*jnp.sqrt(width2), .07)
            span = jnp.where(sweep, radius, span)
        # Only a cold, converged predictor can propose a branch change.
        # Re-solve the coupled spectrum once, keeping a complete fallback.
        review = done & (k+1 < max_iter) & ~retry
        rank_slope = groups.mean(slope)
        mask = jnp.where(review, rank_slope >= 2., mask)
        mask &= ~isolated | (groups.leader == backup.focus)
        span = jnp.where(review, .45, span)
        new, alt = jax.lax.cond((inspect | review) & jnp.any(mask),
            lambda: _repair(x[rows], base[rows], poles, weights, width2, mask, span,
                            incumbent=jnp.where(review, rank_slope, 0.), rank=True, groups=groups, sweep=order),
            lambda: (x[rows], jnp.full_like(slope, jnp.inf)))
        changed = jnp.abs(new-x[rows]) > 1.e-7
        competing = competing.at[rows].max(review & changed)
        # A near tie or a near-tangent crossing is not a reliable promotion.
        # Count a complete multiplet once against the four-candidate budget.
        score = jnp.where(groups.leader == ids, alt, jnp.inf)
        promote = review & changed & _promotions(rank_slope, score)[groups.leader]
        move = (inspect & changed) | promote
        bound = jnp.where(sweep, jnp.minimum(.05, jnp.sqrt(width2)), .05)
        trial = jax.lax.cond(done | jnp.any(move),
            lambda: x.at[rows].set(jnp.where(move, new, x[rows])),
            lambda: x-jnp.clip(jnp.linalg.solve(jac, jnp.zeros_like(x).at[rows].set(f)), -bound, bound))
        valid = occupation_gap(trial, nocc) > 0
        start = jnp.any(promote) & valid
        # A retry at an already converged negative-slope root cannot
        # improve by repeating a zero Newton step.
        stop = ((done & ~start) | ~valid | (k+1 >= max_iter)
                | (backup.remaining == 1) | (retry & (error < tol)))
        # Restore both the seed and its inverse model if any proposed
        # gain disappears when the other G/W levels move.
        proposed = jnp.where(isolated, groups.leader == backup.focus, backup.slope > 0.)
        gain = (rank_slope >= 1.) & (rank_slope < backup.slope)
        accept = retry & stop & done & jnp.all(~proposed | gain)
        # Compare the two converged predictors at their respective G/W
        # spectra. The Lorentzian window has the same width in both.
        mass = jax.lax.cond(isolated & (start | accept),
            lambda: _block_mass(backup.focus, x[rows], base[rows], poles, weights,
                                groups, 2*jnp.sqrt(width2)),
            lambda: jnp.zeros((), x.dtype))
        # An isolated gain must not cost another cluster a material
        # amount of local weight. Use the same ratio as for promotion.
        stable = jnp.all(rank_slope <= _GAIN_RATIO*backup.slope)
        improved = (backup.mass > 0.) & (mass <= 1.+1.e-10) & (mass > (1.+1.e-6)*backup.mass)
        accept &= ~isolated | (stable & improved)
        revert = retry & stop & ~accept
        out = jnp.where(revert, backup.energy, jnp.where(stop, x, trial))
        repaired = repaired.at[rows].max((inspect & move & ~stop) | (accept & proposed))
        saved = _BranchTrial(x, jac, jnp.where(promote | isolated, rank_slope, 0.), jnp.int32(16),
                             backup.focus, mass)
        # Simultaneous promotions can reject a good cluster along with
        # an unrelated bad one, or move its dominant peak. Revisit the
        # weakest affected multiplet alone, once within the original cap.
        slope_out = jnp.where(revert, backup.slope, rank_slope)
        eligible = proposed & (groups.size > 1) & (groups.size <= _MAX_BLOCK) & (slope_out >= 2.)
        revisit = retry & stop & ~isolated & (k+2 < max_iter) & jnp.any(eligible)
        focus = jnp.argmax(jnp.where(eligible, slope_out, 0.)).astype(jnp.int32)
        older = backup._replace(remaining=jnp.where(stop, 0, jnp.maximum(0, backup.remaining-1)),
                                focus=jnp.where(revisit, groups.leader[focus], backup.focus))
        stop &= ~revisit
        pending = jax.tree.map(lambda a, b: jnp.where(start, a, b), saved, older)
        exhausted = (not update_w) & ~retry & ~done & (k+1 >= max_iter) & jnp.isfinite(best[2])
        out = jnp.where(exhausted, best[0], out)
        jac = jnp.where(exhausted, best[1], jnp.where(revert, backup.jacobian, jac))
        return (out, k+1, jnp.where(inspect, 0, since+1), scans+inspect, repaired,
                competing, pending, best, sweep, stop, jac)

    backup = _BranchTrial(seed, eye, jnp.zeros_like(diagonal), jnp.int32(0),
                          jnp.int32(-1), jnp.zeros((), initial.dtype))
    best = (seed, eye, jnp.array(jnp.inf, seed.dtype), False)
    x, k, _, _, repaired, competing, _, _, _, _, jac = jax.lax.while_loop(
        lambda state: ~state[-2], step, (seed, used, 0, 0, empty, empty, backup, best, False, False, eye))
    return x, k, repaired, inverse(jac), competing


def _active_columns(error, rows):
    size = min(4, rows.size)
    values, order = jax.lax.top_k(jnp.abs(error[rows]), size)
    ids = rows[order]
    active = values > .1*values[0]
    axes = jax.nn.one_hot(ids, error.size, dtype=error.dtype)
    return ids, axes, active


def _refresh_inverse(equation, x, error, inverse, rows, *, share=False, columns=None):
    """Replace the most inaccurate Jacobian columns via a small Schur solve.

    For coordinate columns E and the current inverse H, use J E from
    the complete CD residual. H' = H - (H J E - E) (E.T H J E)^-1 E.T H
    retains the coupling to all other rows. A panel action can process
    directions together without duplicating the dielectric workspace.
    """
    ids, axes, active = _active_columns(error, rows)
    size = ids.size
    if columns is not None:
        products = columns(x, axes * active[:, None])
    else:
        if share:
            _, action = jax.linearize(equation, x)
        else:
            def action(axis):
                return jax.jvp(equation, (x,), (axis,))[1]

        def column(inputs):
            axis, use = inputs
            return jax.lax.cond(use, lambda: action(axis), lambda: jnp.zeros_like(x))

        products = jax.lax.map(column, (axes, active))
    change = (inverse @ products.T-axes.T)*active
    block = jnp.eye(size, dtype=x.dtype)+change[ids]
    correction = jnp.linalg.solve(block, inverse[ids])
    candidate = inverse-change@correction
    defect = jnp.max(jnp.abs(block@correction-inverse[ids]))
    ok = jnp.all(jnp.isfinite(candidate)) & (defect <= 1.e-10*(1+jnp.max(jnp.abs(inverse[ids]))))
    return jnp.where(ok, candidate, inverse)


class _Prediction(NamedTuple):
    energy: jax.Array
    steps: jax.Array
    repaired: jax.Array
    inverse: jax.Array
    valid: jax.Array
    competing: jax.Array | None = None


def _check_ranks(predict, correct, ranks, t, eta, tol):
    """Compare independent predictors, then verify the coupled CD endpoints.

    A large change of seed can only trigger a refinement or rejection. A
    small change still needs two independently converged physical solutions.
    The carry retains the most recent correction for the next comparison.
    """
    first = _Prediction(*predict(ranks[0]))
    inf = jnp.asarray(jnp.inf, first.energy.dtype)

    def skipped(prediction):
        return prediction.energy, inf, prediction.inverse, jnp.array(0), inf

    def refine(state, rank):
        old, endpoint, _, _, totals = state
        new = _Prediction(*predict(rank))

        if rank == t:
            result = correct(new)
            error, steps = result[1], result[3]
            done = error < tol
        else:
            drift = jnp.max(jnp.abs(new.energy-old.energy))

            def compare():
                prior = jax.lax.cond(endpoint[3] > 0, lambda: endpoint, lambda: correct(old))
                current = correct(new)
                delta = jnp.max(jnp.abs(prior[0]-current[0]))
                residual = jnp.maximum(prior[1], current[1])
                steps = current[3]+jnp.where(endpoint[3] > 0, 0, prior[3])
                agree = old.valid & (residual < tol) & (delta <= 8*tol)
                return current, agree, jnp.maximum(residual, delta), steps

            result, done, error, steps = jax.lax.cond(
                jnp.isfinite(drift) & (drift <= jnp.maximum(2*eta, 8*tol)), compare,
                lambda: (skipped(new), jnp.array(False), drift, jnp.array(0)))

        info = EVIterations(totals.predictor_steps+new.steps, totals.cd_steps+steps,
                            totals.repaired | new.repaired, result[4], jnp.int32(rank), new.competing)
        return new, result, done & new.valid, error, info

    totals = EVIterations(first.steps, jnp.array(0), first.repaired, inf,
                          jnp.int32(ranks[0]), first.competing)
    state = (first, skipped(first), jnp.array(False), inf, totals)
    for rank in ranks[1:]:
        state = jax.lax.cond(state[2], lambda s: s, lambda s: refine(s, rank), state)
    _, (x, norm, h, _, _), valid, error, info = state
    return x, jnp.where(valid, norm, error), valid, h, info


def _contour_blocks(data, x, matrix, pair):
    """Return the number of equal pair panels, or zero for ordinary CD."""
    if matrix is None or isinstance(pair, tuple):
        return 0
    t, columns = pair.shape
    if t > min(512, columns):
        return 0
    plan = data["plan"]
    # Reserve the ordinary path as well as all target columns, the real
    # Loewner matrix, and one complex block action at a time.
    available = workspace_bytes(plan.max_memory, device=array_device(x),
                                resident_bytes=plan.resident_bytes)
    fixed = array_storage_bytes(*jax.tree.leaves(data.get("fixed_ri")))
    budget = min(128 << 20, available-plan.working_bytes-fixed)
    # Full real vertices and their tangents stay resident. Checkpointed
    # complex contractions need space only for the current panel.
    words = 16*(t*t + pair.size + x.size**2) + 4*t*data["grid"][0].size
    for blocks in (1, 2, 4, 8):
        if columns % blocks == 0 and x.dtype.itemsize*(words + 16*pair.size//blocks) <= budget:
            return blocks
    return 0


def _contour_equation(matrix, pair, grid, reference, base, rows, green, i, a, signs, eta,
                      update_w, blocks):
    """Finite-grid warm corrections. Keep the regular CD endpoint and implicit AD."""
    from .poles import contour_frame, contour_contraction

    def frame(x):
        return contour_frame(_gaps(x, i, a, green.shape[-1]), matrix, pair, grid)

    fixed = None if update_w else frame(reference)
    # Packed U levels retain separate Green lines in one charge frame.
    shape = (*green.shape[:-1], -1, 1)

    def equation(x):
        delta = x[rows].reshape(shape)-x[green][..., None, :]
        sign = jnp.broadcast_to(signs[..., None, :], delta.shape).ravel()
        z = delta.ravel()+1j*sign*eta
        sigma = contour_contraction(frame(x) if update_w else fixed, z, sign, blocks)
        error = x[rows]-base[rows]-sigma.real.reshape(rows.size, -1).sum(-1)
        return (x-reference).at[rows].set(error)

    return equation


def _local_step(jac, error, radius, damping):
    """Pick a bounded on-shell step using only the small orbital matrix.

    Compare the damped fixed-point direction and regularized Newton steps in
    the same local linear model. Only the winning trial needs a CD evaluation.
    """
    u, s, vh = jnp.linalg.svd(jac, full_matrices=False)
    shifts = jnp.concatenate((jnp.zeros(1), jnp.logspace(-6., 4., 11)))
    floor = jnp.finfo(s.dtype).eps * jnp.maximum(1., s[0]**2)
    gain = s / jnp.maximum(s**2 + shifts[:, None], floor)
    steps = (gain * (u.T @ error)) @ vh
    steps = jnp.vstack((steps, error))
    scale = jnp.where(jnp.max(jnp.abs(steps), axis=1) < radius, 1., 1.-damping)
    steps = jnp.clip(steps * scale[:, None], -radius, radius)
    predicted = error - steps @ jac.T
    score = jnp.sum(predicted**2, axis=1)
    return steps[jnp.argmin(jnp.where(jnp.isfinite(score), score, jnp.inf))]


def _correct_on_shell(evaluate, seed, nocc, eta, damping, tol, max_iter, monitor, columns=None,
                      recycle=None):
    """Use fixed W for the step model and rebuild W at each evGW trial."""
    norm = lambda f: jnp.max(jnp.abs(f))
    def evaluate_at(x, frame):
        if recycle is None:
            return (*evaluate(x), None)
        panel, frame = recycle(x, frame)
        return (*evaluate(x, panel=panel), frame)

    error, jac, frame = evaluate_at(seed, None)
    if monitor is not None:
        monitor(1, seed, error, True, False)

    def running(state):
        size = norm(state[1])
        return (state[3] < max_iter) & jnp.isfinite(size) & (size >= tol)

    def step(state):
        x, f, matrix, it, radius, rejected, frame = state
        if columns is not None:
            # Two rejected trials at the same energy can indicate strong W
            # feedback. Restore exact coupled columns once at this point.
            def refresh():
                ids, axes, active = _active_columns(f, jnp.arange(x.size))
                kw = {} if recycle is None else dict(panel=recycle(x, frame)[0])
                coupled = columns(x, axes*active[:, None], **kw).T
                use = active & jnp.all(jnp.isfinite(coupled), axis=0)
                return matrix.at[:, ids].set(jnp.where(use, coupled, matrix[:, ids]))
            matrix = jax.lax.cond(rejected == 2, refresh, lambda: matrix)
        dx = _local_step(matrix, f, radius, damping)
        trial = x - dx
        value, model, new_frame = jax.lax.cond(occupation_gap(trial, nocc) > 0,
            lambda: evaluate_at(trial, frame), lambda: (jnp.full_like(f, jnp.nan), matrix, frame))
        # Compare predicted and measured reductions. A singular linearization
        # cannot make an invalid endpoint acceptable.
        predicted = f - matrix @ dx
        reduction = f @ f - value @ value
        expected = f @ f - predicted @ predicted
        accept = ((reduction > 0) | (norm(value) < tol)) & jnp.all(jnp.isfinite(model))
        grow = (expected > 0) & (reduction > .75*expected)
        shrink = ~accept | (expected <= 0) | (reduction < .25*expected)
        # Retry inside the actual step, even for a short Newton displacement.
        bound = jnp.where(~accept & (norm(dx) > 0), jnp.minimum(radius, norm(dx)), radius)
        radius = jnp.where(shrink, .5*bound, jnp.where(grow, jnp.minimum(.05, 2*radius), radius))
        x, f, matrix, frame = jax.tree.map(lambda a, b: jnp.where(accept, a, b),
            (trial, value, model, new_frame), (x, f, matrix, frame))
        if monitor is not None:
            monitor(it+1, x, f, True, ~accept)
        return x, f, matrix, it+1, radius, jnp.where(accept, 0, rejected+1), frame

    x, f, matrix, it, *_ = jax.lax.while_loop(
        running, step, (seed, error, jac, 1, jnp.minimum(eta, .05), 0, frame))
    eye = jnp.eye(x.size, dtype=x.dtype)
    inverse = jnp.linalg.solve(matrix, eye)
    inverse = jnp.where(jnp.all(jnp.isfinite(inverse)), inverse, eye)
    return x, norm(f), inverse, it, norm(error)


def adaptive_root(residual, initial, reference, data, *, orbs, green, occupied, virtual,
                  nocc, update_w, eta, max_iter, tol, damping, warm_start=False, drpa_rank=None,
                  tracking_trial=False, on_cd_step=None, nw=100, proposal=None, fitted=False):
    """Coupled correction with a single physical CD evaluation per trial."""
    shape = initial.shape
    plan = data["plan"]
    full = tuple(range(shape[-1]))
    joint = (not fitted and nw is not None and "vertices" in data and plan.ri_panel_size > 0
             and not plan.spectral_width and not plan.spectral_frame
             and plan.screening_config is None and tuple(orbs) == full
             and (isinstance(nocc, tuple) or
                  (tuple(green) == full and tuple(occupied) == full[:nocc]
                   and tuple(virtual) == full[nocc:])))
    if isinstance(nocc, tuple):
        # Pack only the small energy state. W sees both spins and G stays local.
        n = shape[-1]
        green, occupied, virtual = range(n), nocc, None
        orbs = tuple(p+s*n for s in range(2) for p in orbs)
        m = jnp.arange(2*n, dtype=jnp.int32).reshape(shape)
        signs = jnp.where(jnp.arange(n) < jnp.asarray(nocc)[:, None], -1., 1.)
        i = a = None
        has_bath = any(0 < no < n for no in nocc)
    else:
        m, i, a = (jnp.asarray(ids, dtype=jnp.int32) for ids in (green, occupied, virtual))
        signs = jnp.where(m < nocc, -1., 1.)
        has_bath = bool(green and occupied and virtual)
    rows = jnp.asarray(orbs, dtype=jnp.int32)
    initial, reference = initial.ravel(), reference.ravel()
    base = reference+jnp.asarray(data["delta_v"]).ravel()

    def equation(x):
        return residual(x.reshape(shape)).ravel()

    computed = jnp.zeros_like(reference, bool).at[rows].set(True)

    if not has_bath:
        # With no poles the exact equation is affine, including frozen levels.
        x = jax.lax.stop_gradient(jnp.where(computed, base, reference))
        f = jax.lax.stop_gradient(equation(x))
        if on_cd_step is not None:
            on_cd_step(1, x, f, False, False)
        norm = jnp.max(jnp.abs(f))
        empty = jnp.zeros(shape, bool)
        info = EVIterations(jnp.int32(0), jnp.int32(1), empty, norm, competing=empty)
        return x.reshape(shape), norm, norm < tol, None, info

    checked = isinstance(drpa_rank, tuple)
    if checked and warm_start:
        raise ValueError("A drpa_rank sequence requires independent predictions without initial_guess")
    sweeps = 1 if warm_start else min(max_iter, _PREDICTOR_CAP)

    def correct(prediction, contour=None):
        evaluate = equation if contour is None else contour
        seed, h = prediction.energy, prediction.inverse
        if proposal is not None:
            seed = proposal(seed, h)
        columns = None
        if joint and contour is None:
            from ._ev_response import on_shell_model, residual_columns
            params = dict(data=data, nocc=nocc, nw=nw, update_w=update_w, eta=eta, reference=reference)
            columns = partial(residual_columns, **params)
            counts = nocc if isinstance(nocc, tuple) else (nocc,)
            n = shape[-1]
            transitions = sum(no*(n-no) for no in counts)
            if not warm_start and _stream_pairs(transitions, rows.size, n, seed.dtype.itemsize):
                recycle = None
                if update_w and drpa_rank is None:
                    from ._ri_recycle import prepare_recycler
                    recycle = prepare_recycler(data, nocc, eta)
                return _correct_on_shell(partial(on_shell_model, **params), seed, nocc, eta,
                                         damping, tol, max_iter, on_cd_step,
                                         columns=columns if update_w else None, recycle=recycle)

        f0 = evaluate(seed)
        if on_cd_step is not None:
            on_cd_step(1, seed, f0, False, False)
        norm = lambda f: jnp.max(jnp.abs(f))

        # Limit unresolved cold seeds to a local pole neighbourhood. A rejected
        # trial consumes one CD evaluation but never enters the secant history.
        guarded = ((not warm_start) & (prediction.steps >= sweeps)
                   & (norm(f0) >= eta) & (not plan.spectral_width))
        initial_radius = jnp.where(guarded, jnp.minimum(eta, .05), .05)

        def step(state):
            x, error, h, it, previous, radius, fresh = state
            # Keep the inexpensive secant model while it contracts. A warm
            # continuation can start near a pole with a stale inverse.
            slow = ~fresh & ((norm(error) >= .8*previous) | ((it == 1) & warm_start))
            h = jax.lax.cond(slow, lambda: _refresh_inverse(
                evaluate, x, error, h, rows, share=contour is not None, columns=columns), lambda: h)
            dx = h@error
            fraction = jnp.where((norm(dx) < eta) & (norm(error) < previous), 1., 1.-damping)
            trial = x-jnp.clip(fraction*dx, -radius, radius)
            trial = jnp.where(computed, trial, reference)
            f = jax.lax.cond(occupation_gap(trial, nocc) > 0, lambda: evaluate(trial),
                             lambda: jnp.full_like(error, jnp.nan))
            worse = (norm(f) > norm(error)) & (f @ f > error @ error)
            reject = guarded & (worse | ~jnp.all(jnp.isfinite(f)))
            radius = jnp.where(reject, .5*jnp.minimum(radius, norm(dx)),
                               jnp.where(norm(f) < .5*norm(error), jnp.minimum(.05, 2*radius), radius))
            trial, f = jnp.where(reject, x, trial), jnp.where(reject, error, f)
            change = f-error
            denom = change @ change
            update = jnp.outer(trial-x-h@change, change)
            scale = jnp.maximum(norm(f), norm(error))
            use = denom > jnp.finfo(f.dtype).eps*scale**2
            candidate = h + update/jnp.where(use, denom, 1.)
            h = jnp.where(use & jnp.all(jnp.isfinite(candidate)), candidate, h)
            if on_cd_step is not None:
                on_cd_step(it+1, trial, f, slow, reject)
            return trial, f, h, it+1, norm(error), radius, reject & (slow | fresh)

        def running(state):
            n = norm(state[1])
            return (state[3] < max_iter) & jnp.isfinite(n) & (n >= tol)

        state = (seed, f0, h, 1, jnp.inf, initial_radius, False)
        x, f, h, it, *_ = jax.lax.while_loop(running, step, state)
        return x, norm(f), h, it, norm(f0)

    def forward(start):
        def predict(rank):
            matrix, pair, symmetric = _inputs(data, start, orbs, green, occupied, virtual, rank)
            seed, k, repaired, h, competing = _predict(start, base, reference, matrix, pair, rows,
                m, i, a, signs, update_w, eta, sweeps, min(1.e-10, tol), nocc, rank,
                data["plan"].spectral_width)
            return _Prediction(seed, k, repaired, h, symmetric, competing), matrix, pair

        if checked:
            return _check_ranks(lambda rank: predict(rank)[0], correct, drpa_rank, i.size*a.size, eta, tol)
        pred, matrix, pair = predict(drpa_rank)
        contour = None
        if tracking_trial and warm_start and data["plan"].spectral_frame and drpa_rank is None:
            blocks = _contour_blocks(data, start, matrix, pair)
            if blocks:
                contour = _contour_equation(matrix, pair, data["grid"], reference, base, rows, m,
                                            nocc if a is None else i, a, signs, eta, update_w, blocks)
        x, norm, h, it, initial_norm = correct(pred, contour)
        info = EVIterations(pred.steps, it, pred.repaired, initial_norm, competing=pred.competing)
        return x, norm, pred.valid & jnp.isfinite(norm) & (norm < tol), h, info

    x, norm, done, inverse, info = stopped_trajectory(forward, initial)
    info = info._replace(repaired=info.repaired.reshape(shape), competing=info.competing.reshape(shape))
    return x.reshape(shape), norm, done, inverse, info
