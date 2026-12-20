"""Target-specific dRPA checks for sparse unresolved graphical rows."""
import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from ._drpa import charge_factor, local_spectrum
from ._graphical import graphical_root
from ._qp_anchor import _symmetric
from ._ri_panel import _iterate, _matvec, _product


def _same_satellite(first, second, eta):
    """Check the winner and its closest competitor in weight at two resolutions."""
    a, b = first.weights, second.weights
    z = jnp.minimum(a[0], b[0])
    change = jnp.abs(a[0]-b[0])
    radius = jnp.minimum(first.radius, second.radius)
    # A small residue alone cannot distinguish a physical satellite from
    # a spurious crossing. Require stable ordering and comparable isolation.
    if a.size < 2:
        return jnp.array(False)
    lead = jnp.minimum(a[0]-a[1], b[0]-b[1])
    competing = (first.count > 1) & (second.count > 1)
    runner = ((jnp.abs(first.energies[1]-second.energies[1]) <= eta)
              & (jnp.abs(a[1]-b[1]) <= .1*jnp.minimum(a[1], b[1])))
    return (first.valid & second.valid & competing & runner
            & (radius >= 2*eta) & (jnp.maximum(a[0], b[0]) <= 1.)
            & (change <= jnp.minimum(.01, .08*z))
            & (lead > jnp.maximum(4*change, .1*z))
            & (jnp.abs(first.energy-second.energy) <= jnp.minimum(.25*eta, .125*radius)))


def _interior_directions(gap, vertex, rhs, sign, energy, peaks, eta, inverse, width):
    """Resolve interior resonances around three competing graphical peaks.

    The spectral shift is (frequency + i eta)^2, distinct from retarded
    CD screening. Use the same COCG primitive and check the original
    equation. A failed probe disqualifies this numerical approximation.
    """
    transfer = sign * (peaks[:, None]-energy)
    # Find a common band around the two leading competitors. Search the
    # sorted transfers to avoid a transition-by-G distance matrix.
    centers = jnp.sort(jnp.where(transfer[:2] > 0., transfer[:2], jnp.inf).ravel())
    pos = jnp.searchsorted(centers, gap)
    distance = jnp.minimum(abs(gap-centers[jnp.maximum(pos-1, 0)]),
                           abs(gap-centers[jnp.minimum(pos, centers.size-1)]))
    order = jnp.argsort(distance)
    strength = jnp.where(transfer[0] > 0, jnp.sum(rhs**2, axis=0), 0.)
    idx = jax.lax.top_k(strength, width)[1]
    freq = transfer[:, idx].ravel()
    probes = jnp.tile(rhs[:, idx], (1, peaks.size))
    probes = jnp.where(freq > 0., probes, 0.).astype(jnp.complex128)
    weights = 1/((freq+1j*eta)**2-gap[:, None]**2)
    def operator(y):
        return _matvec(vertex, weights, y)
    bound = 1.e-14+1.e-9*jnp.linalg.norm(probes, axis=0)
    y, ok, _ = _iterate(operator, probes, inverse, bound, 192)
    solution = -weights*_product(vertex.T, y)
    extra = jnp.concatenate((solution.real, solution.imag), axis=1)
    return order, extra, distance[order], jnp.all(ok)


def _agree_three(old, new, eta):
    """Only authorize an ordered prefix that agrees on both local grids."""
    a, b = old.weights[:3], new.weights[:3]
    delta = abs(a-b)
    radii = jnp.minimum(old.radii[:3], new.radii[:3])
    shift = abs(old.energies[:3]-new.energies[:3])
    separated = jnp.minimum(a[:-1]-a[1:], b[:-1]-b[1:]) > 4*(delta[:-1]+delta[1:])
    # The last authorized peak needs a margin against the first omitted
    # competitor too. With only three retained slots a fourth is unknown.
    def isolated(grid):
        if grid.weights.size < 4:
            return grid.count <= 3
        return grid.weights[2]-grid.weights[3] > jnp.maximum(4*delta[2], .05*grid.weights[2])

    return (old.valid & new.valid & isolated(old) & isolated(new) & jnp.all(radii >= eta)
            & jnp.all(shift < jnp.minimum(.1*eta, .125*radii))
            & jnp.all(delta <= .05*jnp.minimum(a, b)) & jnp.all(separated)
            & (jnp.maximum(a[0], b[0]) <= 1.))


def local_checks(state, rows, targets, graph, gap, vertex, eta, ranks):
    """Try two target-specific spaces before a larger shared spectrum.

    The cubes of the projected dimensions budget each pass. Only an
    unresolved minority should pay for individual spectral constructions.
    """
    g, q = rows[0]["b_mp"].shape[-1], vertex.shape[0]
    low = ranks[0]
    width = min(g, 12)
    extra = 6*width
    larger = min(low+g, ranks[1]-3*g-extra)
    no_retry = tuple(jnp.zeros_like(pending) for _, _, pending in state)
    if (len(ranks) < 3 or graph[2] < 2 or q <= 3*g+extra or q > ranks[1]
            or larger <= low or not g):
        return state, no_retry

    targets = jax.lax.stop_gradient(targets)
    order = jnp.argsort(gap)
    cutoff = gap[order[low]]
    def covered(peak, energy, sign):
        return jnp.max((peak[..., None]-energy)*sign, axis=-1)+8*eta < cutoff

    def separated(values, k):
        return values[k]-values[k-1] > 128*jnp.finfo(gap.dtype).eps*(1+values[k])

    interior = tuple(~covered(grid.energy, energy, sign)
                     for (grid, _, _), (energy, sign, _, _) in zip(state, targets))
    eligible = tuple(pending & grid.valid & (~band | ((graph[2] >= 3) & (grid.count >= 3)))
                     for (grid, _, pending), band in zip(state, interior))

    def allowed(active, k):
        count = sum(mask.sum() for mask in active)
        cap = ranks[2]**3 // (k+3*g+extra)**3
        return (count > 0) & (count <= cap) & separated(gap[order], k)

    def apply(original):
        static = charge_factor(gap, vertex, 0.)
        need_inverse = jnp.any(jnp.stack([(a & b).any() for a, b in zip(eligible, interior)]))
        inverse = jax.lax.cond(need_inverse,
            lambda: cho_solve((static, True), jnp.eye(q, dtype=vertex.dtype)),
            lambda: jnp.zeros_like(static))

        def stage(previous, active, k, scale):
            shift = (scale*gap[order[k]])**2
            factor = charge_factor(gap, vertex, shift)
            outputs = []
            for spin, (energy, sign, center, base) in enumerate(targets):
                grid, used, pending = previous[spin]
                mask = active[spin]
                ids = jnp.nonzero(mask, size=mask.size)[0]

                def repair(j, carry):
                    item, accepted, dimensions = carry
                    p = ids[j]
                    rhs = jax.lax.stop_gradient(rows[spin]["b_mp"][p])
                    prior = jax.tree.map(lambda field: field[p], grid)

                    def search(indices, directions=None):
                        local = local_spectrum(gap, vertex, indices, k, rhs, static, factor,
                                               shift, directions)
                        bath = energy+sign*local.omega[:, None]
                        return graphical_root(base[p], center[p], bath.ravel(),
                                              local.projection.ravel(), eta, graph)

                    def valence():
                        root = search(order)
                        ok = _same_satellite(prior, root, eta) & covered(root.energy, energy, sign)
                        return root, ok, jnp.int32(k+3*g)

                    def core():
                        peaks = prior.energies[:3]
                        indices, directions, distances, valid = _interior_directions(
                            gap, vertex, rhs, sign, energy, jnp.nan_to_num(peaks), eta, inverse, width)
                        root = search(indices, jnp.where(valid, directions, 0.))
                        ok = (valid & separated(distances, k) & (distances[k] > 8*eta)
                              & (root.count >= 3) & _agree_three(prior, root, eta))
                        # The first pass centers the probes. Only a second
                        # independent local model can approve three slots.
                        return root._replace(valid=root.valid & valid), ok & (k != low), jnp.int32(k+3*g+extra)

                    if graph[2] >= 3:
                        root, ok, rank = jax.lax.cond(interior[spin][p], core, valence)
                    else:
                        root, ok, rank = valence()
                    ok &= _symmetric(rows[spin]["b_pm"][p], rhs)
                    updated = jax.tree.map(lambda x, y: x.at[p].set(y), item, root)
                    return updated, accepted.at[p].set(ok), dimensions.at[p].set(rank)

                result, accepted, dims = jax.lax.fori_loop(
                    0, mask.sum(), repair, (grid, jnp.zeros_like(pending), used))
                outputs.append((result, jnp.where(accepted, dims, used), pending & ~accepted))
            return tuple(outputs)

        screened = stage(original, eligible, low, 1.)
        retry = tuple(active & pending for active, (_, _, pending) in zip(eligible, screened))
        checked = jax.lax.cond(allowed(retry, larger), lambda s: stage(s, retry, larger, 2.),
                               lambda s: s, screened)
        # Failed local tests must leave the previous shared grid intact.
        outputs, retries = [], []
        for old, new, band in zip(original, checked, interior):
            grid, used, pending = new
            def choose(a, b):
                return jnp.where(pending.reshape((-1,)+(1,)*(a.ndim-1)), a, b)
            outputs.append((jax.tree.map(choose, old[0], grid), used, pending))
            retries.append(old[2] & ~pending & band)
        return tuple(outputs), tuple(retries)

    enabled = allowed(eligible, low) & jnp.all(jnp.isfinite(gap) & (gap > 0))
    return jax.lax.cond(enabled, apply, lambda s: (s, no_retry), state)
