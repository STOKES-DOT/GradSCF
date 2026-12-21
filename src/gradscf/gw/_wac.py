"""Molecular contour deformation with analytic continuation of screened pairs.

Panadés-Barrueta and Golze, JCTC 19 (2023), doi:10.1021/acs.jctc.3c00555.
The imaginary integral keeps its original grid. The *residue* fit samples a
different, shifted analytic family to match GradSCF's finite-width CD.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import array_device, workspace_bytes
from . import _aaa, _rational, _wac_local, _wac_moments as moments
from .freq import scaled_legendre_grid


@jax.tree_util.register_static
@dataclass(frozen=True)
class WAC:
    """Static CD-WAC settings. Energies and frequencies are in Hartree.

    By default the fit only proposes steps. Set verify=False explicitly to
    solve and differentiate the approximate equation. Positive slope and
    consistency with the samples cannot certify the fit between samples.
    """
    n_imag: int = 16
    n_real: int = 16
    max_frequency: float | None = None
    batch_size: int = 128
    verify: bool = True
    steps: int = 3
    refine: int = 0
    approximant: str = "thiele"
    supports: int = 6
    pieces: int = 1
    moment: bool = False
    error_tol: float | None = None
    slope_tol: float | None = None

    def __post_init__(self):
        for key, minimum in (("n_imag", 2), ("n_real", 0), ("batch_size", 1),
                             ("steps", 1), ("refine", 0), ("supports", 1), ("pieces", 1)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"WAC {key} must be an integer >= {minimum}")
        if not isinstance(self.verify, bool):
            raise ValueError("WAC verify must be boolean")
        if self.refine > self.n_real:
            raise ValueError("WAC refine cannot exceed n_real")
        if self.approximant not in ("aaa", "thiele"):
            raise ValueError("WAC approximant must be 'aaa' or 'thiele'")
        if not isinstance(self.moment, bool):
            raise ValueError("WAC moment must be boolean")
        window = _wac_local.window_size(self.n_real, self.pieces)
        if self.approximant == "aaa" and self.supports*2 > self.n_imag+window:
            raise ValueError("AAA supports exceed half the nodes in a WAC window")
        for tol in (self.error_tol, self.slope_tol):
            if tol is not None and (isinstance(tol, bool) or not isinstance(tol, Real)
                                    or not isfinite(tol) or tol <= 0):
                raise ValueError("WAC error and slope tolerances must be finite and positive")
        top = self.max_frequency
        if top is not None and (isinstance(top, bool) or not isinstance(top, Real)
                                or not isfinite(top) or top <= 0.):
            raise ValueError("WAC max_frequency must be a finite positive energy in Ha")

    @property
    def guarded(self):
        return self.error_tol is not None or self.slope_tol is not None


def resolve(frequency=None, wac=None, method="g0w0"):
    if frequency == "poles":
        if method not in {"evgw", "evgw0"} or wac is not None:
            raise ValueError("frequency='poles' requires molecular evGW or evGW0 without CD-WAC")
        return None
    if frequency not in (None, "cd", "cd-wac"):
        raise ValueError("Unknown GW frequency backend")
    if wac is not None and not isinstance(wac, WAC):
        raise TypeError("wac must be a gw.WAC configuration")
    if wac is not None and frequency == "cd":
        raise ValueError("wac conflicts with frequency='cd'")
    if method == "scgw" and (wac is not None or frequency is not None):
        raise ValueError("Matsubara scGW has no CD residue channel")
    return WAC() if frequency == "cd-wac" and wac is None else wac


def nodes(config, maximum, eta):
    """Common unsquared reference nodes. Preserve the live frequency scale."""
    nu, _ = scaled_legendre_grid(config.n_imag)
    upper = _upper(config, maximum)
    real = upper * ((jnp.arange(config.n_real)+.5)/max(config.n_real, 1))**2
    return jnp.concatenate((1j*nu, real+1j*eta))


def _upper(config, maximum):
    return config.max_frequency if config.max_frequency is not None else 1.1*maximum+.05


def fit_bytes(config, count):
    """Samples, fit, per-lane validation and bounded reciprocal differences."""
    m = config.n_imag + config.n_real + config.refine
    # Reverse-mode scans may retain a quadratic tape for a single tile.
    tile = min(config.batch_size, count)
    base = 16*(count*(8*m + 16) + tile*(32*m + 8*m*m))
    extra = 0
    if config.approximant == "aaa":
        k = config.supports
        extra += 16*(count*4*k + tile*16*(m+k)*k)
    if config.moment:
        extra += 16*(count*6+(1 << 19))
    return (base+extra)*config.pieces + (base if config.guarded else 0)


def dielectric(z, channels, eta):
    """I-Pi(z) with d = gap - i eta. At z=w+i eta this is exactly CD."""
    from .polarizability import rho_response_real
    eye = jnp.eye(channels[0][1].shape[0], dtype=jnp.complex128)
    return eye - sum(rho_response_real(z-1j*eta, e, block, eta=eta, spin_factor=spin)
                     for e, block, spin in channels)


class _Tail(NamedTuple):
    model: object
    scale: jax.Array
    moment: jax.Array
    origin: jax.Array
    valid: jax.Array


class Screen(NamedTuple):
    model: object
    zero: jax.Array
    slope: jax.Array
    upper: jax.Array
    coarse: object = None
    quadratic: jax.Array | None = None


def _query(model, z):
    if isinstance(model, _wac_local.Local):
        return _wac_local._query(model, z, _query)
    if isinstance(model, _Tail):
        x = moments.coordinate(z, model.scale)
        value, ok = _query(model.model, x)
        out = moments.restore(z, model.scale, value, model.moment, model.origin)
        valid = ok & model.valid & jnp.isfinite(out)
        return jnp.where(valid, out, 0.), valid
    if isinstance(model, _aaa.AAA):
        return _aaa._query(model, z)
    return _rational._query(model, z)


def _fit(config, grid, values, *, moment=None, scale=None):
    """Solve bounded independent interpolation problems with shared nodes."""
    def window(z, y):
        if moment is not None:
            z, y = moments.samples(z, y, moment, scale)

        def solve(block):
            if config.approximant == "aaa":
                return _aaa.fit(z, block, config.supports)
            return _rational.fit(z, block)

        shape = y.shape[:-1]
        flat = y.reshape(-1, z.size)
        if flat.shape[0] <= config.batch_size:
            result = solve(y)
        else:
            packed = jax.lax.map(jax.checkpoint(solve), flat, batch_size=config.batch_size)
            result = jax.tree.map(lambda a: a.reshape((*shape, *a.shape[1:])), packed)
        if moment is None:
            return result
        at_zero, ok = _query(result, jnp.zeros(shape, dtype=z.dtype))
        return _Tail(result, jnp.broadcast_to(scale, shape), moment, at_zero, ok)

    if config.pieces > 1:
        return _wac_local.fit(grid, values, config.n_imag, config.pieces, window)
    return window(grid, values)


def _extra_nodes(config, grid, values, upper, eta, offsets):
    """Add shared anchors in bins with the largest transfer-weighted fit changes."""
    coarse = _fit(config, grid, values)
    middle = upper*((jnp.arange(config.n_real)+1.)/config.n_real)**2
    queries = offsets+1j*eta
    predicted, valid = _query(coarse, queries)
    # Compare to the closest sample, increasing priority for unreliable lanes.
    index = jnp.searchsorted(middle, offsets.ravel()).clip(max=config.n_real-1)
    real = values[..., config.n_imag:].reshape(-1, config.n_real)
    nearest = real[jnp.arange(index.size), index]
    error = jnp.where(valid.ravel(), abs(predicted.ravel()-nearest), jnp.inf)
    score = jnp.zeros_like(middle).at[index].max(error)
    selected = jax.lax.top_k(score, config.refine)[1]
    return middle[selected]+1j*eta


def _refine(config, grid, values, sample, upper, eta, offsets):
    extra = _extra_nodes(config, grid, values, upper, eta, offsets)
    return jnp.concatenate((grid, extra)), jnp.concatenate((values, sample(extra)), axis=-1)


def build(config, data, spectra, nocc, eta, *, occupied=None, virtual=None, transfers=None):
    """Share one response factorization per node across both spin sectors.

    Returns one Screen per spin. Vertex order stays explicit for ordered ERIs.
    No (node, auxiliary, target, intermediate) array is materialized.
    """
    plan = data["plan"]
    if plan is None or plan.spectral_width:
        raise ValueError("CD-WAC needs real molecular vertices and broadening='cd'")
    spin = isinstance(nocc, tuple)
    counts = nocc if spin else (nocc,)
    levels = tuple(spectra) if spin else (spectra,)
    if occupied is None:
        pairs = tuple((e[:no], e[no:]) for e, no in zip(levels, counts))
    else:
        pairs = ((spectra[jnp.asarray(occupied, dtype=int)], spectra[jnp.asarray(virtual, dtype=int)]),)
    ri = "vertices" in data
    if ri:
        vertices = data["vertices"] if spin else (data["vertices"],)
        channels = tuple((pair, v["b_ov"], 1. if spin else 2.) for pair, v in zip(pairs, vertices))
        def packed(key):
            return jnp.concatenate([v[key].transpose(1, 0, 2) for v in vertices])
        left, right = packed("b_pm"), packed("b_mp")
    else:
        left, right = data["left_r"], data["right"]
        gap = jnp.concatenate([(v[None, :]-o[:, None]).ravel() for o, v in pairs])
    p, q, g = right.shape
    if not p*g*q:
        return (None,)*len(counts)
    count = p*g
    solver = plan.real_axis_config
    iterative = solver is not None and solver.method == "gmres"
    width = min(count, plan.rhs_batch, max(1, (64 << 20)//(32*q)))
    if iterative:
        # Respect the single-RHS reservation of the retarded Krylov plan.
        width = 1
    t = sum(o.size*v.size for o, v in pairs)
    work = plan.working_bytes if iterative else 16*(10*q*q + 6*q*t + 8*q*width)
    scratch = work + 32*q*count + fit_bytes(config, count)
    order = config.n_imag+config.n_real+config.refine
    # The retained representation coexists with the CD repair workspace.
    persistent = count*(64+config.pieces*(128+48*order)+int(config.guarded)*32*order)
    workspace_bytes(plan.max_memory, device=array_device(right),
                    resident_bytes=plan.resident_bytes+max(plan.working_bytes+persistent, scratch))
    lhs, rhs = (b.transpose(1, 0, 2).reshape(q, count) for b in (left, right))
    eye = None if iterative else jnp.eye(q, dtype=jnp.complex128)

    def at(z):
        if not ri:
            from .conventional import _retarded_weights, product
            chi = _retarded_weights(z-1j*eta, gap, eta)
        if not iterative:
            if ri:
                action = jnp.linalg.solve(dielectric(z, channels, eta), eye)-eye
            else:
                action = jnp.linalg.solve(eye-chi[:, None]*data["matrix"], jnp.diag(chi))

        def tile(k, result):
            start = jnp.minimum(k*width, count-width)
            l = jax.lax.dynamic_slice_in_dim(lhs, start, width, axis=1)
            r = jax.lax.dynamic_slice_in_dim(rhs, start, width, axis=1)
            if iterative and not ri:
                values = product(data["matrix"], chi, l, r, solver)
            else:
                if iterative:
                    from .screened import screened_action
                    y = screened_action(z-1j*eta, channels, r, eta=eta, config=solver)
                else:
                    # Keep both large vertex arrays real throughout the product.
                    y = jax.lax.complex(action.real@r, action.imag@r)
                values = jnp.sum(l*y, axis=0)
            return jax.lax.dynamic_update_slice_in_dim(result, values, start, axis=0)

        return jax.lax.fori_loop(0, (count+width-1)//width, jax.checkpoint(tile),
                                 jnp.zeros(count, jnp.complex128)).reshape(p, g)

    def sample(z):
        return jnp.moveaxis(jax.lax.map(jax.checkpoint(at), z), 0, -1)

    maximum = jnp.max(jnp.stack([jnp.ptp(e) for e in levels]))
    grid = nodes(config, maximum, eta)
    values = sample(grid)
    upper = _upper(config, maximum)
    if config.refine:
        if transfers is None:
            raise ValueError("CD-WAC refinement requires the target and internal G energies")
        offsets = jnp.concatenate([abs(o[:, None]-m[None, :]) for o, m in transfers])
        grid, values = _refine(config, grid, values, sample, upper, eta, offsets)
    coarse = quadratic = moment = None
    if config.guarded:
        # The independent, lower-order fit omits alternating real and
        # imaginary samples. Never differentiate the acceptance decision.
        ids = jnp.concatenate((jnp.arange(0, config.n_imag, 2),
                               jnp.arange(config.n_imag, grid.size, 2)))
        probe = WAC(n_imag=max(2, len(ids)), n_real=0, batch_size=config.batch_size)
        coarse = jax.lax.stop_gradient(_fit(probe, grid[ids], values[..., ids]))
        scale = jnp.maximum(1., jnp.max(abs(left), axis=1))
        quadratic = jnp.max(abs(left-right), axis=1) <= 64*jnp.finfo(left.dtype).eps*scale
    if config.moment:
        moment = moments.leading(left, right, None if ri else gap, eta,
                                 channels=channels if ri else None)
    model = _fit(config, grid, values, moment=moment, scale=upper/2)
    # At the own G pole the signed half-residue and its frequency slope
    # are needed independently of the undamped static subtraction.
    zero, slope = jax.jvp(at, (1j*jnp.asarray(eta, dtype=jnp.float64),),
                          (jnp.asarray(1.+0j, dtype=jnp.complex128),))
    def part(i):
        s = slice(i*(p//len(counts)), (i+1)*(p//len(counts)))
        selected, check, same = jax.tree.map(lambda a: a[s], (model, coarse, quadratic))
        return Screen(selected, zero[s], slope[s], jnp.asarray(upper), check, same)
    return tuple(part(i) for i in range(len(counts)))


def transfers(frame, w, eta, config, weights):
    """Return individual W matrix elements and a stopped acceptance mask.

    Disagreement estimates interpolation error, without providing a bound.
    Split an absolute per-target budget among active nonzero transfers.
    """
    z = w+1j*eta
    values, valid = _query(frame.model, z)
    valid &= w <= frame.upper
    if frame.coarse is not None:
        count = jnp.maximum(1, jnp.sum((weights != 0) & (w != 0), axis=1, keepdims=True))
        check, ok = _query(frame.coarse, z)
        valid &= ok & (~frame.quadratic | moments.passive(values, w))
        if config.error_tol is not None:
            valid &= abs(values-check)*count <= config.error_tol
        if config.slope_tol is not None:
            def slope(model):
                return jax.jvp(lambda x: _query(model, x)[0], (z,), (jnp.ones_like(z),))[1]
            valid &= abs(slope(frame.model)-slope(frame.coarse))*count <= config.slope_tol
    values = jnp.where(w == 0, frame.zero+w*frame.slope, values)
    return values, jax.lax.stop_gradient(valid | (w == 0))


def sigma(omega, shared, stacked, frame, active=None):
    """Real-axis fit plus the original imaginary integral and static term."""
    from .self_energy import _imag_axis_integral, _static_residue_weights
    energy, sign = shared["mo_energy"], shared["occupation_sign"]
    eta = shared["eta"]
    if active is not None:
        omega = jnp.where(active, omega, 0.)
    # Preserve CD's one-sided derivative at an exact G pole. Reversing
    # the operands is value-equivalent but changes JAX's abs JVP at zero.
    w = jnp.abs(energy[None, :]-omega[:, None])
    weights = _static_residue_weights(omega[:, None], energy, shared["ef"], sign)
    if active is not None:
        weights = jnp.where(active[:, None], weights, 0.)
    config = shared.get("wac")
    values, use = transfers(frame, w, eta, config, weights)
    missing = jnp.where(use, 0., weights)
    static = stacked["wmn_static"]
    integral = jax.vmap(lambda x, row, zero: _imag_axis_integral(
        x, row, energy, shared["ef"], shared["freqs"], shared["wts"], eta, zero, sign))
    result = integral(omega, stacked["wmn_p"], static)
    result += jnp.sum(weights*(jnp.where(use, values, 0.)-static), axis=1)
    if config is not None and (not config.verify or config.guarded):
        from .self_energy import _real_poles
        result = jax.lax.cond(jnp.any(missing != 0),
            lambda: result+_real_poles(w, missing, shared, stacked, eta), lambda: result)
    else:
        result = jnp.where(jnp.any(missing != 0, axis=1), jnp.nan, result)
    return result if active is None else jnp.where(active, result, 0.)


def propose(start, base, shared, stacked, frame, steps, radius, *, correction=None):
    """Bounded, stopped Newton probes inside the original isolated branch."""
    def value(x):
        result = sigma(x, shared, stacked, frame)
        if correction is not None:
            result = result+correction(x)
        return x-base-result.real

    def trial(_, state):
        x, best, norm = state
        residual, slope = jax.jvp(value, (x,), (jnp.ones_like(x),))
        good = jnp.isfinite(residual) & jnp.isfinite(slope) & (slope > 1.e-10)
        improve = good & (abs(residual) < norm)
        best = jnp.where(improve, x, best)
        norm = jnp.where(improve, abs(residual), norm)
        y = x-residual/jnp.where(good, slope, 1.)
        return jnp.where(good & (abs(y-start) < radius), y, best), best, norm

    _, best, _ = jax.lax.fori_loop(0, steps+1, trial, (start, start, jnp.full_like(start, jnp.inf)))
    return jax.lax.stop_gradient(best)


def check(config, eta, *, broadening="cd"):
    if config is None:
        return
    resolve(wac=config)
    if broadening != "cd":
        raise ValueError("CD-WAC requires broadening='cd'")
    if jnp.ndim(eta) or jnp.iscomplexobj(eta) or (
            not isinstance(eta, jax.core.Tracer) and not 0 < float(eta) < float("inf")):
        raise ValueError("CD-WAC requires positive finite eta")


def single_shot(config, solver, initial):
    """Only a cold, nonlinear solve needs a verified numerical proposal."""
    if config is not None and config.verify and (initial is not None or solver is None):
        return None
    return config


def prepare(config, data, spectra, nocc, eta, orbs, *, green=None, occupied=None, virtual=None):
    """Build a shared frame once per W spectrum, reusing a local evGW0 cache."""
    if config is None:
        return (None,)*(2 if isinstance(nocc, tuple) else 1)
    if "wac_frame" in data:
        return data["wac_frame"]
    levels = tuple(spectra) if isinstance(nocc, tuple) else (spectra,)
    transfers = tuple((e[jnp.asarray(orbs, dtype=int)],
                       e if green is None else e[jnp.asarray(green, dtype=int)]) for e in levels)
    result = build(config, data, spectra, nocc, eta, occupied=occupied,
                   virtual=virtual, transfers=transfers)
    return jax.tree.map(jax.lax.stop_gradient, result) if config.verify else result


def predict_spectrum(seed, inverse, evaluate, nocc, computed, damping, eta, steps):
    """Stop a short fitted trajectory before exact coupled CD correction.

    Accept only a better candidate within the branch neighbourhood. The
    subsequent physical solve uses its own tolerance and original occupations.
    """
    from .outer_response import occupation_gap

    # A fitted root may be on a satellite even when all sample values
    # interpolate accurately. Only allow a local perturbation of an
    # existing spectral anchor, independent of the number of WAC steps.
    bound = jnp.minimum(.05, .05*eta) if inverse is not None else .05
    mask = computed.reshape(seed.shape)

    def trial(state):
        k, x, best, previous, _ = state
        f = jnp.where(mask, evaluate(x), 0.)
        norm = jnp.max(abs(f))
        improve = jnp.isfinite(norm) & (norm < previous)
        step = f if inverse is None else inverse @ f
        new = x-jnp.where(mask, (1-damping)*step, 0.)
        ok = improve & (occupation_gap(new, nocc) > 0) & jnp.all(abs(new-seed) <= bound)
        if inverse is not None:
            ok &= norm <= .1*eta
        return k+1, new, jnp.where(improve, x, best), norm, ok

    state = (0, seed, seed, jnp.inf, True)
    return jax.lax.while_loop(lambda s: (s[0] <= steps) & s[-1], trial, state)[2]
