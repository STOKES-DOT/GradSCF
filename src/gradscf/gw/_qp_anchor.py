"""Device-side numerical anchors for real molecular CD quasiparticles.

The host Brent solver in _secular is an independent reference. Here the
bath is shared, orbital and frequency batches have bounded workspace,
and bracketed Newton operates entirely on the active JAX device.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import DEFAULT_MAX_MEMORY_MB, array_device, workspace_bytes
from ._graphical import graphical_root, grid_layout, grid_workspace
from ._low_rank import drpa_eigh, projected_poles, reduced_size
from .branches import _group_sum, _pole_bath


class QPAnchor(NamedTuple):
    """Stopped zero-width diagnostics. weight_gap is a conservative lower bound."""
    energy: jax.Array
    weight: jax.Array
    weight_gap: jax.Array
    pole_gap: jax.Array
    residual: jax.Array
    valid: jax.Array
    intervals_solved: jax.Array
    retried: jax.Array


def _dominant(base, bath, group, vertices, *, panel_size=1):
    """Deflate repeated/dark poles. Retain their energies for isolation tests."""
    eps = jnp.finfo(base.dtype).eps
    squared = vertices**2
    residues = _group_sum(squared, group)
    active = residues > 0
    # Pad with a finite exterior endpoint so that all shapes are static.
    total = residues.sum()
    radius = 2*jnp.sqrt(total)
    left = jnp.minimum(base, bath[0])-radius
    right = jnp.maximum(base, bath[-1])+radius
    n = jnp.sum(active)
    indices = jnp.nonzero(active, size=bath.size, fill_value=0)[0]
    keep = jnp.arange(bath.size) < n
    poles = jnp.where(keep, bath[indices], right)
    r = jnp.where(keep, residues[indices], 0.)
    edges = jnp.concatenate((left[None], poles, right[None]))
    # Upper bounds from Cauchy-Schwarz and the nearest two poles. These
    # order the work only. Unresolved intervals retain their entire mass.
    # For x > base, only poles to the left can give positive terms in
    # x-base = sum(r/(x-d)). Bound their contribution by Cauchy-Schwarz.
    # Reversing the sign gives the right-hand mass for x < base.
    left_mass = jnp.concatenate((jnp.zeros(1), jnp.cumsum(r)))
    right_mass = jnp.concatenate((jnp.cumsum(r[::-1])[::-1], jnp.zeros(1)))
    mass = jnp.where(edges[:-1] > base, left_mass, right_mass)
    distance = jnp.maximum(0., jnp.maximum(edges[:-1]-base, base-edges[1:]))
    bound = jnp.where(distance > 0, mass/jnp.maximum(mass+distance**2, jnp.finfo(base.dtype).tiny), 1.)
    c = jnp.cbrt(r)
    width = jnp.diff(poles)
    local = 1/(1+(c[:-1]+c[1:])**3 / jnp.where(width > 0, width**2, 1.))
    bound = bound.at[1:-1].min(jnp.where(jnp.arange(1, bath.size) < n, local, 1.))
    order = jnp.argsort(jnp.where(jnp.arange(bound.size) <= n, -bound, 1.))

    def equation(x):
        delta = jnp.where(keep, x-poles, 1.)
        inv = 1/delta
        terms = r*inv
        return x-base-jnp.sum(terms), 1+jnp.sum(terms*inv), terms

    def interval(k):
        lo, hi = edges[k], edges[k+1]
        mid = lo+.5*(hi-lo)

        def two_pole_start():
            # Freeze the smooth background at the midpoint and invert the
            # two bounding poles exactly. Measure from the nearer end of
            # this model's root to avoid cancellation for tiny residues.
            rl, rr = r[k-1], r[k]
            c = equation(mid)[0]*(hi-lo)+2*(rl-rr)
            near, far = jnp.where(c >= 0, rl, rr), jnp.where(c >= 0, rr, rl)
            shift = jnp.abs(c)+far-near
            fraction = 2*near/(jnp.abs(c)+near+far+jnp.hypot(shift, 2*jnp.sqrt(near*far)))
            first = jnp.where(c >= 0, lo+fraction*(hi-lo), hi-fraction*(hi-lo))
            return jnp.where((lo < first) & (first < hi), first, mid)

        guess = jax.lax.cond((k > 0) & (k < n), two_pole_start, lambda: mid)

        def step(state):
            i, a, b, x, _ = state
            f, df, _ = equation(x)
            a, b = jnp.where(f < 0, x, a), jnp.where(f >= 0, x, b)
            newton = x-f/df
            y = jnp.where((a < newton) & (newton < b), newton, a+.5*(b-a))
            done = (newton == x) | (y <= a) | (y >= b)
            return i+1, a, b, jnp.where(done, x, y), done
        _, _, _, x, _ = jax.lax.while_loop(
            lambda s: (s[0] < 96) & ~s[4], step, (0, lo, hi, guess, False))
        f, df, terms = equation(x)
        gap = jnp.min(jnp.abs(bath-x))
        error = jnp.abs(f)
        uncertainty = error + 32*eps*jnp.maximum(1., abs(x)+abs(base)+jnp.sum(abs(terms)))
        ok = ((x > lo) & (x < hi) & (error <= 1.e-10)
              & (gap > uncertainty+3.e-10) & jnp.isfinite(df))
        # One worst-case relative perturbation bounds every denominator
        # in F'. This avoids two further full bath reductions per interval.
        relative = uncertainty/jnp.where(ok, gap, 1.)
        low = 1/(1+(df-1)/(1-relative)**2)
        high = 1/(1+(df-1)/(1+relative)**2)
        return jnp.where(ok, low, 0.), jnp.where(ok, high, 0.), (x, 1/df, gap, error)

    def visit(state):
        i, best, upper, runner, rest, winner = state
        low, high, candidate = interval(order[i])
        better = low > best
        return (i+1, jnp.maximum(best, low), jnp.where(better, high, upper),
                jnp.maximum(runner, jnp.where(better, upper, high)), rest-low,
                jax.tree.map(lambda a, b: jnp.where(better, a, b), candidate, winner))

    def margin(s):
        return s[1]-jnp.maximum(s[3], s[4])-32*s[0]*eps

    def panel(state):
        # Solve a bounded tile concurrently. Prefix reductions implement
        # visit's strict first-winner rule without a scan over intervals.
        i, best, upper, runner, rest, winner = state
        lanes = i+jnp.arange(panel_size)
        low, high, candidates = jax.vmap(interval)(order[jnp.minimum(lanes, n)])
        prefix = jnp.maximum(best, jax.lax.cummax(low))
        leads = low > jnp.append(best, prefix[:-1])
        leader = jax.lax.cummax(jnp.where(leads, jnp.arange(1, panel_size+1), 0))
        tops = jnp.append(upper, high)[leader]
        # Every new leader displaces the previous leader into the runners.
        other = jnp.where(leads, jnp.append(upper, tops[:-1]), high)
        runners = jnp.maximum(runner, jax.lax.cummax(other))
        remaining = rest-jnp.cumsum(low)
        trial = (lanes+1, prefix, tops, runners, remaining)
        # Stop on the first certified prefix or at the last active pole
        # interval. Never count padded or speculative trials in the bound.
        done = (margin(trial) > 1.e-8) | (lanes >= n)
        end = jnp.where(jnp.any(done), jnp.argmax(done), panel_size-1)
        selected = jax.tree.map(lambda old, new: jnp.append(old, new)[leader[end]],
                                winner, candidates)
        return (*[x[end] for x in trial], selected)

    dark = n == 0
    gap = jnp.min(jnp.abs(bath-base))
    initial = (0, 0., 0., 0., 1., (base, 1., gap, 0.))
    regular = jnp.isfinite(base) & jnp.isfinite(total) & jnp.all(jnp.isfinite(bath))
    result = jax.lax.while_loop(
        lambda s: regular & ~dark & (s[0] <= n) & (margin(s) <= 1.e-8),
        visit if panel_size == 1 else panel, initial)
    x, weight, gap, error = result[-1]
    separation = jnp.where(dark, 1., margin(result))
    # Recheck the undeflated arrowhead, including couplings of repeated poles.
    offsets = x-bath
    tail = vertices/jnp.where(offsets != 0., offsets, 1.)
    error = jnp.sqrt(weight)*jnp.hypot(x-base-jnp.dot(vertices, tail),
                                        jnp.linalg.norm(vertices-offsets*tail))
    valid = (regular & (separation > 1.e-8) & (gap > 1.e-10) & (error <= 1.e-10)
             & ~jnp.any((vertices != 0) & (squared == 0)))
    return QPAnchor(jnp.where(valid, x, jnp.nan), weight, separation, gap,
                    error, valid, result[0].astype(jnp.int32), jnp.zeros_like(valid))


def _symmetric(left, right):
    scale = jnp.maximum(1., jnp.max(jnp.abs(left)))
    return jnp.max(jnp.abs(left-right)) <= 128*jnp.finfo(left.dtype).eps*scale


def anchor_workspace(size, naux, n_green, *, panel_size=1, cached=False):
    """dRPA, vertices and bounded scratch for one orbital's interval tile."""
    bath = size*n_green
    eigensolve = 0 if cached else 8*size**2
    return 8*(eigensolve+4*size*naux+48*bath+(panel_size-1)*(8*bath+48))


def _panel_width(bath, spare):
    """Cap speculative interval scratch at 128 MiB and the remaining budget."""
    if bath < 128:
        return 1
    lanes = 1+min(spare, 128 << 20)//(8*(8*bath+48))
    return min(128, bath, 1 << (lanes.bit_length()-1))


def _full_spectrum(shared, channels, transition, graph, detached):
    """Form or reuse the exact molecular dRPA spectral map."""
    cached = shared.get("shifted", shared.get("anchor_frame"))
    if transition is None:
        gaps, panels = [], []
        for e, ov, multiplicity in channels:
            i, a = e if isinstance(e, tuple) else (e[:ov.shape[1]], e[ov.shape[1]:])
            gap = (a[None, :]-i[:, None]).reshape(-1)
            gaps.append(gap)
            panels.append(ov.reshape(ov.shape[0], -1)*jnp.sqrt(2*multiplicity*gap))
        d = jnp.concatenate(gaps)
        t = jnp.concatenate(panels, axis=1)
        # The real zero-width resolvent already contains the exact dRPA
        # factorization. Its retarded (complex) partner cannot be reused.
        model = shared.get("resolvent_data")
        if cached is None and model is not None:
            cached = model.get("factorization")
    else:
        d, v = transition["gap"], transition["matrix"]
        t = 2*jnp.sqrt(d)
    if cached is None:
        matrix = jnp.diag(d**2)+(t.T@t if transition is None else t[:, None]*v*t)
        values, vectors = drpa_eigh(matrix) if graph is not None else jnp.linalg.eigh(matrix)
    else:
        values, vectors = detached(cached.values), detached(cached.vectors)
        # A shifted solve has a complex symmetric operator but retains
        # the eigenvectors of the real dRPA matrix for preconditioning.
        matrix = jax.lax.stop_gradient(cached.matrix)
    omega = jnp.sqrt(values)
    projection = vectors.T@t.T if transition is None else vectors.T*t
    projection /= jnp.sqrt(2*omega)[:, None]
    stable = jnp.all(d > 0) & jnp.all(values > 0) & _symmetric(matrix, matrix.T)
    return omega, projection, stable


def secular_anchor(base, shared, stacked, *, max_memory=DEFAULT_MAX_MEMORY_MB,
                   graph=None, centers=None, rescan=None):
    """Prepare a zero- or finite-width anchor on the actual CD windows."""
    method = "graphical" if graph is not None else "secular"
    if shared.get("conjugate", False) or "q0" in shared:
        raise ValueError(f"{method} requires real molecular GW vertices")
    if not jax.config.x64_enabled:
        raise ValueError(f"{method} requires JAX float64")
    def detached(x):
        return jax.lax.stop_gradient(jnp.asarray(x, dtype=jnp.float64))

    base = detached(base)
    energy = detached(shared["mo_energy"])
    if graph is not None:
        centers = detached(centers)
        eta = detached(shared["eta"])
    transition = shared.get("transition")
    channels = shared["channels"]
    if transition is None:
        left, right = stacked["b_pm"], stacked["b_mp"]
        size = sum(b.shape[1]*b.shape[2] for _, b, _ in channels)
    else:
        left, right = stacked["c_left"], stacked["c_right"]
        size = transition["gap"].size
    if any(jnp.iscomplexobj(x) for x in jax.tree.leaves((left, right, channels, transition))):
        raise ValueError(f"{method} requires real molecular GW vertices")
    if (not size or not energy.size) and graph is None:
        return QPAnchor(base, jnp.ones_like(base), jnp.ones_like(base),
                        jnp.full_like(base, jnp.inf), jnp.zeros_like(base),
                        jnp.isfinite(base), jnp.zeros_like(base, dtype=jnp.int32),
                        jnp.zeros_like(base, dtype=bool))
    reduced = shared.get("reduced") if graph is not None else None
    if reduced is not None:
        size = reduced.omega.size
    # Dense dRPA, projected transition vectors and linear bath scratch.
    plan = shared.get("execution_plan")
    resident = 0 if plan is None else plan.resident_bytes
    budget = max_memory if plan is None else plan.max_memory
    required = anchor_workspace(size, left.shape[1], energy.size,
                                cached=reduced is not None or "shifted" in shared)
    if graph is not None:
        required += grid_workspace(graph[1], size*energy.size, base.size, graph[2])
    available = workspace_bytes(budget, resident_bytes=resident, device=array_device(base))
    if required > available:
        raise ValueError(f"{method} RPA eigensolve, bath and search workspace exceed max_memory")
    # Only selected RI and conventional drivers provide complete resident
    # accounting here. The full cached route retains its scalar preflight.
    if graph is not None and (not size or not energy.size):
        empty = jnp.zeros((0,), base.dtype)
        return jax.lax.map(lambda x: graphical_root(x[0], x[1], empty, empty, eta, graph),
                           (base, centers))
    panel_size = _panel_width(size*energy.size, available-required) if plan is not None else 1
    left, right, channels, transition = jax.tree.map(detached, (left, right, channels, transition))
    if reduced is None:
        omega, projection, stable = _full_spectrum(shared, channels, transition, graph, detached)
    else:
        omega, projection = reduced.omega, reduced.projection
        stable = jnp.all(jnp.isfinite(omega) & (omega > 0))
    sign = shared.get("occupation_sign", jnp.sign(energy-shared["ef"]))
    bath = _pole_bath(energy, omega, jax.lax.stop_gradient(sign))

    if graph is not None:
        width = reduced_size(size)*energy.size
        def crossing(args, panel=1):
            offset, center, p, q = args
            offset = jnp.where(stable & _symmetric(p, q), offset, jnp.nan)
            def evaluate(poles, vertices):
                return graphical_root(offset, center, poles, vertices, eta, graph, panel=panel)
            return projected_poles(evaluate, bath, (projection @ q).ravel(), width)

        inputs = base, centers, left, right
        if rescan is not None:
            # The new spectrum is common. Project and scan only unresolved rows.
            previous, mask = rescan
            indices = jnp.nonzero(mask, size=mask.size)[0]

            def repair(k, result):
                i = indices[k]
                row = crossing(tuple(x[i] for x in inputs))
                return jax.tree.map(lambda a, b: a.at[i].set(b), result, row)

            return jax.lax.fori_loop(0, mask.sum(), repair, previous)
        group, panel = grid_layout(graph[1], bath.size, base.size,
                                   available-required if plan is not None else 0)
        if panel == 1:
            return jax.lax.map(crossing, inputs)

        def parallel(rows):
            return jax.lax.map(lambda row: crossing(row, panel), rows,
                               batch_size=group if group > 1 else None)

        return jax.lax.platform_dependent(
            inputs, cuda=parallel, default=lambda rows: jax.lax.map(crossing, rows))

    order = jnp.argsort(bath)
    bath = bath[order]
    # Exact deflation needs the original bath index, including the holes
    # left by repeated poles. Compact eigenvalue labels would shift the gaps.
    start = jnp.concatenate((jnp.ones(1, dtype=bool), bath[1:] != bath[:-1]))
    group = jax.lax.cummax(jnp.where(start, jnp.arange(bath.size), 0))
    def one(args):
        a, p, q = args
        valid = stable & _symmetric(p, q)
        vertices = (projection @ q).reshape(-1)[order]
        args = (jnp.where(valid, a, jnp.nan), bath, group, vertices)
        if panel_size == 1:
            return _dominant(*args)
        return jax.lax.platform_dependent(
            *args, cuda=lambda *xs: _dominant(*xs, panel_size=panel_size), default=_dominant)

    return jax.lax.map(one, (base, left, right))
