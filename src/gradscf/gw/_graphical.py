"""Finite-width, weight-ranked pole crossings for molecular CD initialization.

The crossing and slope conventions follow MOLGW's find_fixed_point.
The grid is a numerical search. The live CD equation supplies the final
energy, slope and implicit derivative. No KS substitution on failure.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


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


def grid_workspace(points, bath_size, targets, keep):
    """One orbital's bounded tiles, crossing buffers and retained diagnostics."""
    return 8*(14*points + 8*65*bath_size) + diagnostic_bytes(targets, keep)


def grid_layout(points, bath_size, targets, spare_bytes):
    """Fit orbital groups and parallel frequency tiles in spare device memory."""
    # The caller has already reserved a single orbital with one tile.
    # Limit extra scratch even when a large memory budget is available.
    budget = min(spare_bytes, 1 << 30)
    for group, panel in ((4, 4), (2, 4), (2, 2), (1, 4), (1, 2)):
        extra = 8*((group-1)*14*points + (group*panel-1)*8*65*bath_size)
        if group <= targets and extra <= budget:
            return group, panel
    return 1, 1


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

    def possible(index):
        lo, hi = grid(index), grid(jnp.minimum(index+width, points-1))
        a, b = lo-bath, hi-bath
        fa, fb = kernel(a), kernel(b)
        lower = jnp.where((a <= -eta) & (-eta <= b), -.5/eta, jnp.minimum(fa, fb))
        upper = jnp.where((a <= eta) & (eta <= b), .5/eta, jnp.maximum(fa, fb))
        return regular & (lo-base-r@upper <= guard) & (hi-base-r@lower >= -guard)

    active = jax.lax.map(possible, offsets, batch_size=min(32*panel, n))
    panel = min(panel, n)
    # Compact only tile indices. A padded index n is dropped by the
    # scatter, so a partial final batch cannot overwrite a real crossing.
    padded = ((n+panel-1)//panel)*panel
    ids = jnp.nonzero(active, size=padded, fill_value=n)[0].reshape(-1, panel)
    empty = jnp.zeros((n, width), dtype=base.dtype)

    def samples(tile):
        index = tile*width+jnp.arange(width+1)
        w = grid(index)
        f = w-base-kernel(w[:, None]-bath)@r
        lo, hi = f[:-1], f[1:]
        # Assign a grid-point zero to its right interval, except at the
        # closed upper boundary. Keep one representative of each hit.
        hit = ((lo <= 0.) & (hi > 0.)) | ((lo < 0.) & (hi == 0.) & (index[1:] == points-1))
        hit &= (index[1:] < points) & jnp.isfinite(lo) & jnp.isfinite(hi)
        z = step/jnp.where(hit, hi-lo, 1.)
        root = w[:-1]-lo*z
        ok = hit & jnp.isfinite(z) & (z >= 1.e-5) & jnp.isfinite(root)
        return jnp.where(ok, z, 0.), jnp.where(ok, root, 0.)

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
