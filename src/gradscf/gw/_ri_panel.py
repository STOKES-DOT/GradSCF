"""Shared auxiliary-space solves for real molecular retarded RI screening.

The dielectric is complex symmetric, so COCG uses the transpose bilinear
form. The static inverse or shared real dRPA frame only preconditions the solve.
All decisions are made outside the differentiated linear equation.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from .._memory import array_device, workspace_bytes


class RIPanel(NamedTuple):
    vertices: jax.Array
    gaps: jax.Array
    spins: jax.Array
    eta: jax.Array
    inverse: jax.Array | tuple[jax.Array, ...]


def ri_resident(q, t):
    """Persistent bytes beyond the original real OV tensors, including packing."""
    return 8*(q*t + q*q + 2*t + 1)


def ri_workspace(q, t, width, nrhs=1):
    """Additional bytes including the frame, panel and a single LU repair."""
    return 8*(4*q*t + 24*q*q + width*nrhs*(72*q + 18*t))


def pack_channels(channels):
    """Pack the two charge sectors once, without constructing an inverse."""
    vertices, gaps, spins = [], [], []
    for energy, ov, multiplicity in channels:
        if jnp.iscomplexobj(ov):
            raise NotImplementedError("Shared RI panels require real molecular factors")
        no = ov.shape[1]
        i, a = energy if isinstance(energy, tuple) else (energy[:no], energy[no:])
        gap = (a[None, :]-i[:, None]).reshape(-1)
        gaps.append(gap)
        spins.append(jnp.full_like(gap, multiplicity))
        vertices.append(ov.reshape(ov.shape[0], gap.size))

    b = jnp.concatenate(vertices, axis=1)
    gap, spin = jnp.concatenate(gaps), jnp.concatenate(spins)
    return b, gap, spin


def prepare_ri_panel(channels, eta, *, cholesky=None, inverse=None):
    """Pack all spin-conserving transitions and prepare the common static inverse.

    The optional factor is for the real zero-frequency *imaginary-axis*
    dielectric. The retarded operator at zero still depends on eta.
    """
    b, gap, spin = pack_channels(channels)
    if inverse is not None:
        # Recycle the numerical preconditioner only. The new panel owns
        # both the primal operator and its derivative, including eta.
        if cholesky is not None or inverse.shape != (b.shape[0],)*2:
            raise ValueError("Expected one matching RI preconditioner")
        return RIPanel(b, gap, spin, jnp.asarray(eta), jax.lax.stop_gradient(inverse))
    eye = jnp.eye(b.shape[0], dtype=b.dtype)
    if cholesky is None:
        static = eye + (b*(2*spin/gap)) @ b.T
        cholesky = jnp.linalg.cholesky(jax.lax.stop_gradient(static))
    inverse = cho_solve((jax.lax.stop_gradient(cholesky), True), eye)
    return RIPanel(b, gap, spin, jnp.asarray(eta), inverse)


def _weights(state, freq):
    w = freq[None, :]
    d = state.gaps[:, None]
    return state.spins[:, None]*(1/(w-d+2j*state.eta)-1/(w+d))


def _product(real, x):
    """GEMM for many complex columns with no full complex copy of real."""
    packed = jnp.concatenate((x.real, x.imag), axis=1)
    y, z = jnp.split(real @ packed, 2, axis=1)
    return jax.lax.complex(y, z)


def _matvec(vertices, weight, x):
    return x-_product(vertices, weight*_product(vertices.T, x))


def ri_operator(state, freq, x):
    """Apply epsilon per frequency. x and the result have shape (width,q,nrhs)."""
    w = jnp.repeat(_weights(state, freq), x.shape[-1], axis=1)
    y = _matvec(state.vertices, w, x.transpose(1, 0, 2).reshape(x.shape[1], -1))
    return y.reshape(x.shape[1], x.shape[0], -1).transpose(1, 0, 2)


def _iterate(apply, b, inverse, bound, maxiter, *, panel=None):
    """Batched preconditioned COCG, with independent recurrences per column."""
    def bilinear(x, y):
        return jnp.sum(x*y, axis=0)

    def divide(x, y):
        good = jnp.isfinite(y) & (y != 0)
        return jnp.where(good, x/jnp.where(good, y, 1.), 0.)

    def advance(state, operator, tolerance, cutoff):
        def step(state):
            k, x, r, p, rho, active = state
            ap = operator(p)
            alpha = divide(rho, bilinear(p, ap))
            x = jnp.where(active, x+p*alpha, x)
            r = r-ap*alpha
            active &= (jnp.linalg.norm(r, axis=0) > tolerance) & jnp.isfinite(alpha) & (alpha != 0.)
            z = _product(inverse, r)
            next_rho = bilinear(r, z)
            p = jnp.where(active, z+p*divide(next_rho, rho), 0.)
            return k+1, x, r, p, next_rho, active

        def running(s):
            pending = jnp.sum(s[-1]) > cutoff if cutoff else jnp.any(s[-1])
            return (s[0] < maxiter) & pending

        return jax.lax.while_loop(running, step, state)

    p = _product(inverse, b)
    state = (0, jnp.zeros_like(b), b, p, bilinear(b, p), jnp.linalg.norm(b, axis=0) > bound)
    width = b.shape[1]
    tail = width//4 if panel is not None and width >= 64 else 0
    k, x, r, p, rho, active = advance(state, apply, bound, tail)
    if tail:
        # A few difficult poles can otherwise keep the entire panel alive.
        # Pack once and continue the same recurrences at their original k.
        # Padding writes past the last column are discarded by the scatter.
        def finish():
            dst = jnp.nonzero(active, size=tail, fill_value=width)[0]
            ids = jnp.minimum(dst, width-1)
            short = k, x[:, ids], r[:, ids], p[:, ids], rho[ids], dst < width
            v, d = panel
            weights = d[:, ids]
            it, y, *_ = advance(short, lambda y: _matvec(v, weights, y), bound[ids], 0)
            return it, x.at[:, dst].set(y, mode="drop")

        k, x = jax.lax.cond((k < maxiter) & jnp.any(active), finish, lambda: (k, x))
    # Re-evaluate the physical operator. A failed recurrence, including
    # an isotropic direction under the bilinear form, cannot pass silently.
    error = jnp.linalg.norm(apply(x)-b, axis=0)
    return x, jnp.isfinite(error) & (error <= bound), k


def spectral_fits(plan, q, t, pairs, device=None):
    """Use the full real eigensystem only when its cost can be amortized."""
    if (not plan.allow_spectral_ri or not plan.ri_panel_size or plan.spectral_width or t < 512
            or pairs < max(512, t//2)):
        return False
    try:
        available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes, device=device)
    except ValueError:
        # This optional eigensolve can be skipped while retaining the
        # original streaming plan and its own independent memory checks.
        return False
    # The projected modes replace the inverse preconditioner. Budget one
    # full EVD, both real vertices and the live screening workspace.
    setup = 8*(10*t*t + 5*t*q + q*q)
    keep = 8*t*(q+1)
    return max(setup, plan.working_bytes+keep) <= available


def choose_panel(state, plan, pairs):
    """Retain the static preconditioner for reduced or small calculations."""
    if spectral_fits(plan, *state.vertices.shape, pairs, array_device(state.vertices)):
        return spectral_panel(state)
    return state


def spectral_modes(vertices, gaps, spins):
    """The full numerical charge frame, independent of target and shift."""
    from .poles import transition_poles
    v = jax.lax.stop_gradient(vertices*jnp.sqrt(.5*spins))
    return transition_poles(jax.lax.stop_gradient(gaps), v.T@v, v.T)


def spectral_panel(state):
    """Reuse the lossless dRPA modes only as a numerical RI inverse.

    At z=w+2iη, the real dRPA resolvent has the exact resonant denominator
    of CD. Its antiresonant term differs by a smooth correction. Refine
    against the physical operator, including both finite-width terms.
    """
    return state._replace(inverse=spectral_modes(state.vertices, state.gaps, state.spins))


def _spectral_solve(operator, b, state, freq, bound, steps):
    """Refine all shifts with one rectangular projection and verify each RHS."""
    omega, projection, *offset = state.inverse
    if offset:
        freq = freq-offset[0]
    denom = (freq[None, :]+2j*state.eta)**2 - omega[:, None]**2

    def update(r):
        return r+_product(projection.T, _product(projection, r)/denom)

    def check(x, k):
        r = b-operator(x)
        err = jnp.linalg.norm(r, axis=0)
        ok = jnp.isfinite(err) & (err <= bound)
        return k, x, r, ok

    def step(args):
        k, x, r, ok = args
        return check(jnp.where(ok, x, x+update(r)), k+1)

    _, x, _, valid = jax.lax.while_loop(
        lambda a: (a[0] < steps) & ~jnp.all(a[3]), step, check(update(b), 0))
    return x, valid


def _compact(vertices):
    # On small GPU contractions the extra reduction and gather launches
    # outweigh the saved columns. Keep the wide loop for those panels.
    return vertices.size >= 65536 or jax.default_backend() == "cpu"


def ri_action(state, freq, rhs, *, rtol=1.e-12, atol=1.e-14, maxiter=192):
    """Checked (epsilon^-1 - I) rhs for one width × auxiliary × RHS panel."""
    width, q, nrhs = rhs.shape
    if freq.shape != (width,) or q != state.vertices.shape[0]:
        raise ValueError("Retarded RI panel shape mismatch")
    weight = _weights(state, freq)
    stacked = jnp.repeat(weight, nrhs, axis=1)
    flat = rhs.transpose(1, 0, 2).reshape(q, width*nrhs).astype(weight.dtype)

    def apply(x):
        return _matvec(state.vertices, stacked, x)

    def solve(operator, b):
        bound = atol+rtol*jnp.linalg.norm(b, axis=0)
        if not isinstance(state.inverse, tuple):
            x, valid, _ = _iterate(operator, b, state.inverse, bound, maxiter,
                                    panel=(state.vertices, stacked) if _compact(state.vertices) else None)
        else:
            x, valid = _spectral_solve(operator, b, state, jnp.repeat(freq, nrhs),
                                       bound, min(10, maxiter))
        bad = ~jnp.all(valid.reshape(width, nrhs), axis=1)
        failed = jnp.nonzero(bad, size=width)[0]

        def repair(k, values):
            j = failed[k]
            v = state.vertices
            d = weight[:, j]
            matrix = jnp.eye(q)-jax.lax.complex((v*d.real)@v.T, (v*d.imag)@v.T)
            block = jax.lax.dynamic_slice_in_dim(b, j*nrhs, nrhs, axis=1)
            y = jnp.linalg.solve(matrix, block)
            error = jnp.linalg.norm(_matvec(v, d[:, None], y)-block, axis=0)
            good = jnp.isfinite(error) & (error <= jax.lax.dynamic_slice_in_dim(bound, j*nrhs, nrhs))
            y = jnp.where(good, y, jnp.nan)
            return jax.lax.dynamic_update_slice_in_dim(values, y, j*nrhs, axis=1)
        return jax.lax.fori_loop(0, bad.sum(), repair, x)

    result = jax.lax.custom_linear_solve(apply, flat, solve=solve, symmetric=True)
    return (result-flat).reshape(q, width, nrhs).transpose(1, 0, 2)
