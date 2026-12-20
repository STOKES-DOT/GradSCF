"""Finite-width, weight-ranked pole crossings for molecular CD initialization.

The crossing and slope conventions follow MOLGW's find_fixed_point.
The grid is a numerical search. The live CD equation supplies the final
energy, slope and implicit derivative. No KS substitution on failure.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# Cap each orbital's 65-point slabs at 24.375 MiB of FP64 values.
_BATH_CHUNK = 48 * 1024


class GraphicalRoots(NamedTuple):
    """Stopped grid estimates, ordered by decreasing positive grid weight."""
    energies: jax.Array
    weights: jax.Array
    count: jax.Array
    valid: jax.Array
    radii: jax.Array
    intervals_scanned: jax.Array
    selected_index: jax.Array

    def _selected(self, values):
        idx = jnp.maximum(0, self.selected_index)[..., None]
        selected = jnp.take_along_axis(values, idx, axis=-1)[..., 0]
        return jnp.where(self.selected_index >= 0, selected, jnp.nan)

    @property
    def energy(self):
        return self._selected(self.energies)

    @property
    def radius(self):
        return self._selected(self.radii)


def grid_options(scan):
    if scan is None:
        return 1., 40001, 4
    if scan.adaptive or scan.points is None:
        raise ValueError("graphical uses a fixed QPScan grid")
    return scan.half_width, int(scan.points), int(scan.max_brackets)


def diagnostic_bytes(targets, keep):
    """Energies, weights, radii and per-orbital status, including padding."""
    return 8*targets*(3*keep+8)


def _tile_bytes(bath_size, panel=1):
    # Eight live FP64 intermediates for 65 fine nodes or 32 bound pairs.
    return 8*8*65*min(_BATH_CHUNK, panel*bath_size)


def grid_workspace(points, bath_size, targets, keep):
    """One orbital's residue vector, bounded tiles, crossings and diagnostics."""
    return 8*(14*points+bath_size) + _tile_bytes(bath_size) + diagnostic_bytes(targets, keep)


def grid_layout(points, bath_size, targets, spare_bytes):
    """Fit orbital groups and parallel frequency tiles in spare device memory."""
    # The caller has reserved one orbital with one tile. Additional orbital
    # rows need projected vertices, compaction arrays and their own residues.
    budget = min(spare_bytes, 1 << 30)
    if budget <= 0:
        return 1, 1
    row = 8*(14*points+8*bath_size)
    for group, panel in ((4, 4), (2, 4), (2, 2), (1, 4), (1, 2)):
        extra = (group-1)*row + group*_tile_bytes(bath_size, panel)-_tile_bytes(bath_size)
        if group <= targets and extra <= budget:
            return group, panel
    return 1, 1


def _bath_sum(contract, bath, residues, panel):
    """Sum each pole exactly once. Parallel tiles share the scratch cap."""
    width = max(1, _BATH_CHUNK//panel)
    if bath.size <= width:
        return contract(bath, residues)

    # Process a possibly short prefix first, then only full slices. No
    # padded copy or overlapping endpoint appears in the accumulated sum.
    blocks = (bath.size-1)//width
    prefix = bath.size-blocks*width

    def add(k, total):
        start = prefix+k*width
        d = jax.lax.dynamic_slice_in_dim(bath, start, width)
        r = jax.lax.dynamic_slice_in_dim(residues, start, width)
        return total+contract(d, r)

    first = contract(bath[:prefix], residues[:prefix])
    return jax.lax.fori_loop(0, blocks, add, first)


def upward_crossings(lo, hi, last):
    """Assign an exact zero to its right interval, except at the upper edge."""
    hit = ((lo <= 0.) & (hi > 0.)) | ((lo < 0.) & (hi == 0.) & last)
    return hit & jnp.isfinite(lo) & jnp.isfinite(hi)


def crossing_estimates(w, f, step, last):
    """Estimate the frequency and inverse slope of each upward crossing."""
    lo, hi = f[:-1], f[1:]
    hit = upward_crossings(lo, hi, last)
    z = step/jnp.where(hit, hi-lo, 1.)
    root = w[:-1]-lo*z
    ok = hit & jnp.isfinite(z) & (z >= 1.e-5) & jnp.isfinite(root)
    return jnp.where(ok, z, 0.), jnp.where(ok, root, 0.)


def graphical_root(base, center, bath, vertices, eta, options, *, panel=1):
    """Rank linear interpolants of upward crossings in a finite window.

    Each Lorentzian x/(x²+eta²) has extrema only at ±eta or the interval
    endpoints. Nonnegative residues give bounds on the sum. Eliminate only
    tiles whose entire residual range excludes zero, then evaluate every
    remaining grid interval. A sign change across a pole at eta=0 is invalid.
    """
    half, points, keep = options
    step = 2*half/(points-1)
    width = min(64, points-1)
    n = (points-2)//width+1
    panel = min(panel, n)
    offsets = jnp.arange(n, dtype=jnp.int32)*width
    r = vertices**2
    regular = (jnp.isfinite(eta) & (eta > 0.) & jnp.isfinite(base)
               & jnp.isfinite(center) & jnp.isfinite(r.sum()) & jnp.all(jnp.isfinite(bath)))
    eta = jnp.where(regular, eta, 1.)

    def grid(index):
        return center+(step*index-half)

    def kernel(x):
        return x/(x*x+eta**2)

    # The error guard widens the possible range before rejecting a tile.
    guard = (128+4*bath.size)*jnp.finfo(base.dtype).eps*(
        1+abs(center)+half+abs(base)+r.sum()/(2*eta))

    def possible(index, span=width, margin=guard):
        lo, hi = grid(index), grid(jnp.minimum(index+span, points-1))

        def bounds(d, weights):
            a, b = lo-d, hi-d
            fa, fb = kernel(a), kernel(b)
            lower = jnp.where((a <= -eta) & (-eta <= b), -.5/eta, jnp.minimum(fa, fb))
            upper = jnp.where((a <= eta) & (eta <= b), .5/eta, jnp.maximum(fa, fb))
            return jnp.stack((weights@lower, weights@upper))

        lower, upper = _bath_sum(bounds, bath, r, panel)
        return regular & (lo-base-upper <= margin) & (hi-base-lower >= -margin)

    if bath.size <= _BATH_CHUNK or n < 32:
        active = jax.lax.map(possible, offsets, batch_size=min(32*panel, n))
    else:
        # A parent interval contains every child's Lorentzian range. Widen
        # the parent guard for roundoff and refine only surviving groups.
        group = 16
        parents = offsets[::group]
        coarse = jax.lax.map(lambda i: possible(i, group*width, 2*guard),
                             parents, batch_size=min(32*panel, parents.size))
        live = jnp.nonzero(coarse, size=parents.size)[0]

        def refine(k, flags):
            index = live[k]
            child = jnp.minimum(index*group+jnp.arange(group), n-1)
            return flags.at[index].set(jax.vmap(possible)(offsets[child]))

        flags = jnp.zeros((parents.size, group), dtype=bool)
        active = jax.lax.fori_loop(0, coarse.sum(), refine, flags).ravel()[:n]

    # Compact only tile indices. A padded index n is dropped by the
    # scatter, so a partial final batch cannot overwrite a real crossing.
    padded = ((n+panel-1)//panel)*panel
    ids = jnp.nonzero(active, size=padded, fill_value=n)[0].reshape(-1, panel)
    empty = jnp.zeros((n, width), dtype=base.dtype)

    def samples(tile):
        index = tile*width+jnp.arange(width+1)
        w = grid(index)
        f = w-base-_bath_sum(lambda d, v: kernel(w[:, None]-d)@v, bath, r, panel)
        f = jnp.where(index < points, f, jnp.nan)
        return crossing_estimates(w, f, step, index[1:] == points-1)

    def evaluate(k, tables):
        tiles = ids[k]
        values = jax.vmap(samples)(tiles)
        return tuple(t.at[tiles].set(v, mode="drop") for t, v in zip(tables, values))

    batches = (active.sum()+panel-1)//panel
    scores, roots = jax.lax.fori_loop(0, batches, evaluate, (empty, empty))
    scores, roots = scores.ravel(), roots.ravel()
    weights, indices = jax.lax.top_k(scores, keep)
    energies = jnp.where(weights > 0., roots[indices], jnp.nan)
    # A CD correction cannot leave its window or pass the midpoint to
    # a competing crossing, even if that crossing is outside the top k.
    def isolation(index):
        other = (scores > 0.) & (jnp.arange(scores.size) != index)
        nearest = jnp.min(jnp.where(other, abs(roots-roots[index]), jnp.inf))
        edge = half-abs(roots[index]-center)
        rounding = 8*jnp.finfo(base.dtype).eps*(1+abs(center)+half)
        radius = jnp.minimum(.5*nearest, edge+rounding)
        gap = jnp.min(jnp.where(other, abs(scores-scores[index]), jnp.inf))
        resolved = (scores[index] > 0.) & (gap > 1.e-6*jnp.maximum(1., scores[index]))
        return jnp.where(resolved, radius, 0.)

    radii = jax.vmap(isolation)(indices) if keep <= 4 else jax.lax.map(isolation, indices)
    valid = regular & (radii[0] > 0.)
    scanned = jnp.sum(jnp.where(active, jnp.minimum(width, points-1-offsets), 0))
    return GraphicalRoots(energies, weights, (scores > 0.).sum(dtype=jnp.int32),
                          valid, radii, scanned.astype(jnp.int32), jnp.int32(0))
