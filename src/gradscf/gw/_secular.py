"""Scalar real arrowhead problems for numerical zero-broadening GW seeds.

For the arrowhead and interlacing relations see Jakovčević Stor, Slapničar
and Barlow, Linear Algebra Appl. 464, 62 (2015), doi:10.1016/j.laa.2013.10.007,
Eqs. (5)-(7). For the central spectral weights see Monino and Loos, J. Chem.
Phys. 156 (2022), doi:10.1063/5.0089317, Eqs. (17)-(18).
"""
import numpy as np


_EPS = np.finfo(np.float64).eps
_ATOL = 1.e-10


def _intervals(base, poles, residues):
    """Prioritize intervals by upper bounds on their individual weights."""
    # Spectral norm of the off-diagonal arrowhead part.
    total = np.sum(residues)
    radius = np.sqrt(total)
    edges = np.r_[min(base, poles[0]) - 2*radius, poles, max(base, poles[-1]) + 2*radius]
    distance = np.maximum(0., np.maximum(edges[:-1] - base, base - edges[1:]))
    # At a root, (x - base)^2 <= total * (1/Z - 1) by Cauchy-Schwarz.
    bound = total / (total + distance**2)
    # Minimize r_i/t² + r_{i+1}/(width-t)² over each interior interval.
    r = np.cbrt(residues)
    local = 1 / (1 + (r[:-1] + r[1:])**3 / np.diff(poles)**2)
    bound[1:-1] = np.minimum(bound[1:-1], local)
    return edges, np.argsort(-bound, kind="stable")


def dominant_root(base, distinct, index, vertices, gap_tol, weight_tol):
    """Resolve the dominant isolated root, retaining dark poles for gap tests.

    The positive residues give F'(x) >= 1 on each interval. Coincident
    poles combine by adding squared couplings. All zero-coupling and
    deflated states have zero central projection. The sum rule permits
    skipping any number of intervals once their *combined* remaining
    mass cannot win, even if their roots form a single degenerate group.
    """
    from scipy.optimize import brentq

    invalid = (np.nan, np.nan, np.nan, np.nan, np.inf, False, 0)
    squared = vertices**2
    if not np.isfinite(squared).all() or np.any((vertices != 0) & (squared == 0)):
        return invalid
    residues = np.bincount(index, weights=squared)
    active = residues > 0
    if not active.any():
        gap = np.min(abs(base - distinct))
        ok = gap > gap_tol and weight_tol < 1.
        return base if ok else np.nan, 1., 1., gap, 0., ok, 0
    poles, residues = distinct[active], residues[active]

    def secular(x):
        return x - base - np.sum(residues / (x - poles))

    if not np.isfinite(np.sum(residues)):
        return invalid
    edges, order = _intervals(base, poles, residues)
    best = runner = winner_upper = 0.
    margin = -np.inf
    remaining = 1.
    winner = None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for count, k in enumerate(order, start=1):
            left, right = edges[k:k+2]
            lo, hi = np.nextafter(left, right), np.nextafter(right, left)
            if not lo < hi or not (secular(lo) <= 0 <= secular(hi)):
                continue
            x, info = brentq(secular, lo, hi, xtol=np.finfo(float).tiny,
                             rtol=4*_EPS, maxiter=150, full_output=True, disp=False)
            if not info.converged:
                continue
            delta = x - poles
            terms = residues / delta
            error = abs(x - base - np.sum(terms))
            # Unit central amplitude before normalization. F' >= 1 also
            # bounds the root position error by the scalar residual.
            scale = abs(x) + abs(base) + np.sum(abs(terms))
            uncertainty = error + 32*_EPS*max(scale, 1.)
            gap = np.min(abs(distinct - x))
            if not (error <= _ATOL and gap > gap_tol + uncertainty + 2*_ATOL):
                # Leave every ambiguous or unresolved state's mass unassigned.
                continue
            weight = 1 / (1 + np.sum(residues / delta**2))
            low = 1 / (1 + np.sum(residues / (abs(delta)-uncertainty)**2))
            high = 1 / (1 + np.sum(residues / (abs(delta)+uncertainty)**2))
            remaining -= low
            if low > best:
                runner = max(runner, winner_upper)
                best, winner_upper = low, high
                winner = (x, weight, gap)
            else:
                runner = max(runner, high)
            margin = best - max(runner, remaining) - 32*count*_EPS
            if margin > weight_tol:
                break

    if winner is None:
        return (*invalid[:-1], len(order))
    x, weight, gap = winner
    # Independently check the original, undeflated arrowhead.
    offsets = x - distinct[index]
    tail = vertices / offsets
    error = x - base - np.sum(vertices * tail)
    norm = np.sqrt(weight) * np.hypot(error, np.linalg.norm(vertices - offsets*tail))
    valid = margin > weight_tol and norm <= _ATOL
    return x if valid else np.nan, weight, margin, gap, norm, valid, count
