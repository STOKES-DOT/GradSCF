"""Analytical full-frequency on-shell self-energy for molecular evGW.

The EVSC convention of MOLGW (m_gw_selfenergy_analytic.f90) puts one
signed width on each pole. No quadrature or CD residue evaluation is used.
"""
from dataclasses import replace

import jax
import jax.numpy as jnp

from ..solvers.nonlinear import attach_root
from . import _adaptive as ev
from .poles import _projected_contraction, _transition_operator
from .outer_response import occupation_gap, require_occupation_gap, require_valid


def _root(matrix, diagonal):
    """Positive square root in a fixed, numerically diagonal coordinate system."""
    def sylvester(op, rhs):
        def solve(_, b):
            return b / (diagonal[:, None] + diagonal[None, :])
        return jax.lax.custom_linear_solve(op, rhs, solve=solve, symmetric=True)

    return attach_root(lambda r: r @ r - matrix, jnp.diag(diagonal),
                       tangent_solve=sylvester)


def _frame(gaps, matrix, pair, cache):
    operator, scale = _transition_operator(gaps, matrix)
    values, u = jnp.linalg.eigh(jax.lax.stop_gradient(operator))
    omega = jnp.sqrt(values)
    # U is a coordinate choice. The live matrix retains off-diagonal
    # derivatives within degenerate dRPA eigenspaces, including under AD.
    root = _root(u.T @ operator @ u, omega)
    norm = jnp.sqrt(2*omega)
    factor = _root(2*root, norm)
    streamed = isinstance(pair, tuple)
    coupled = (u.T*scale) @ (pair[0] if streamed else pair)
    normalized = jax.lax.custom_linear_solve(
        lambda v: factor @ v, coupled, solve=lambda _, b: b/norm[:, None], symmetric=True)
    if streamed:
        weights = ev._ProjectedWeights(omega, normalized, pair[1])
        if cache:
            weights = weights.materialize()
    else:
        weights = ev._ProjectedWeights(omega, None, normalized)
    return root, weights, u


def make_map(data, reference, nocc, orbs, green, occupied, virtual, update_w, eta):
    """Share the OV Gram, and for evGW0 the entire pole projection, across calls."""
    n = reference.shape[-1]
    spin = isinstance(nocc, tuple)
    if spin:
        green, occupied, virtual = range(n), nocc, None
    count = len(orbs)
    rows = count*(2 if spin else 1)
    g = len(green)
    t = sum(o*(n-o) for o in nocc) if spin else len(occupied)*len(virtual)
    if not t or not g or not rows:
        return lambda x: (jnp.zeros_like(x, dtype=jnp.complex128), jnp.zeros_like(x))

    matrix, pair, valid = ev._inputs(data, reference, range(rows), green, occupied, virtual,
                                     symmetric_pairs=True)
    targets = jnp.asarray(orbs)
    ids = jnp.asarray(green)
    counts = jnp.atleast_1d(jnp.asarray(nocc))
    sign = jnp.where(ids < counts[:, None], -1., 1.)
    index = jnp.arange(rows)
    cache = not update_w and isinstance(pair, ev._CacheablePair)

    def frame(x):
        gaps = ev._gaps(x.ravel(), nocc if spin else jnp.asarray(occupied),
                        None if spin else jnp.asarray(virtual), n)
        root, weights, u = _frame(gaps, matrix, pair, cache)
        if not isinstance(pair, tuple):
            signed = weights.vertices.reshape(t, rows, g).transpose(1, 0, 2)
            weights = weights._replace(vertices=signed)
        return root, weights, u, gaps

    fixed = None if update_w else frame(reference)

    def evaluate(x, *, local=False):
        root, weights, u, gaps = frame(x) if update_w else fixed
        if local:
            return _step_model(x, weights, u if update_w else None, gaps, sign, nocc, eta)
        levels = x.reshape(-1, n)[:, ids]
        probes = x[..., targets].ravel()

        def row(p):
            channel = p//count
            s = sign[channel]
            vertices = weights.coupling(p)

            def sigma(w):
                shifts = s*(w-levels[channel])+1j*eta
                terms = _projected_contraction(root, weights.omega, vertices, vertices, shifts)
                return -jnp.sum(s*terms)

            # Hold the internal G and W spectra fixed in the partial slope.
            value, slope = jax.jvp(sigma, (probes[p],), (jnp.ones((), x.dtype),))
            return value, slope.real

        values, slopes = jax.lax.map(jax.checkpoint(row), index)

        def scatter(y):
            packed = jnp.where(valid, y, jnp.nan).reshape(x.shape[:-1]+(count,))
            return jnp.zeros_like(x, dtype=y.dtype).at[..., targets].set(packed)
        return scatter(values), scatter(slopes)

    return evaluate


def _mode_response(u, omega, gaps, nocc, n):
    """Pole displacements for a step, holding the numerical mode axes fixed."""
    ratio = omega[:, None]/gaps
    jac = .5*u.T**2*(ratio+1./ratio)
    columns = []
    start = 0
    for no in nocc if isinstance(nocc, tuple) else (nocc,):
        end = start+no*(n-no)
        block = jac[:, start:end].reshape(omega.size, no, n-no)
        columns.extend((-block.sum(2), block.sum(1)))
        start = end
    return jnp.concatenate(columns, axis=1)


def _step_model(x, weights, u, gaps, sign, nocc, eta):
    """Full-window step model including pole motion and 1/Omega normalization.

    The step ignores rotations and numerator-vertex changes. Re-evaluate
    the full spectrum at every trial. AD only sees the physical map.
    """
    n = x.shape[-1]
    omega = weights.omega
    lines = x.reshape(-1, 1, n)+omega[:, None]*sign[:, None, :]

    def one(p):
        z = x.ravel()[p]-lines[p//n]
        inv = 1./(z**2+eta**2)
        scaled = weights.coupling(p)**2*inv
        f = scaled*z
        slope = scaled*(eta**2-z**2)*inv
        mode = (slope*sign[p//n]).sum(1)+f.sum(1)/omega
        return f.sum(), slope.sum(0), mode

    value, green, mode = jax.lax.map(one, jnp.arange(x.size))
    slope = 1.-green.sum(1)
    blocks = green.reshape(-1, n, n)
    jac = jnp.diag(slope)+jax.scipy.linalg.block_diag(*blocks)
    if u is not None:
        jac += mode @ _mode_response(u, omega, gaps, nocc, n)
    return value, slope, jac, lines, weights


def _local_solve(evaluate, initial, reference, base, nocc, eta, limit, tol):
    """Correct large spectra locally and revisit unstable spin blocks together."""
    ids = jnp.arange(initial.size)
    groups = ev._predictor_groups(reference.ravel(), base.ravel(), ids, nocc)
    n = initial.shape[-1]
    counts = jnp.asarray(nocc).reshape(-1, 1)
    signs = jnp.where(jnp.arange(n) < counts, -1., 1.).ravel()
    order = ev._sweep_order(initial.ravel(), signs, ids, groups)

    def step(state):
        x, k, _, _ = state
        sigma, slope, jac, lines, weights = evaluate(x.reshape(initial.shape), local=True)
        error = x-base.ravel()-sigma
        dx = jnp.linalg.solve(jac, error)
        good = jnp.all(jnp.isfinite(dx))
        dx = jnp.where(good, dx, error)
        mask = (slope <= 1.e-10) | (jnp.abs(dx) > 2*eta)
        norm = jnp.max(jnp.abs(error))
        done = (norm < tol) & ~jnp.any(slope <= 1.e-10)

        def repair():
            return ev._repair(x, base.ravel(), lines, lambda p: weights.coupling(p)**2,
                              eta**2, mask, jnp.clip(2*jnp.abs(error), 8*eta, .1),
                              groups=groups, sweep=order)
        candidate = x-jnp.clip(dx, -2*eta, 2*eta)
        trial = jax.lax.cond(~done & jnp.any(mask), repair, lambda: candidate)
        trial = jnp.where(jnp.all(trial == x), candidate, trial)
        valid = (occupation_gap(trial, nocc) > 0) & jnp.isfinite(norm)
        stop = done | ~valid | (k+1 >= limit)
        return jnp.where(stop, x, trial), k+1, norm, stop

    return jax.lax.while_loop(lambda state: ~state[3], step,
                              (initial.ravel(), jnp.int32(0), jnp.inf, False))[:3]


def solve(data, reference, coeff, nocc, orbs, green, occupied, virtual, *,
          initial, adaptive, warm_start, update_w, eta, tol, damping, max_iter, diis_space, config):
    """One on-shell map per DIIS step. Certify and linearize only the endpoint."""
    from ._continuation import stopped_trajectory
    from .types import GWResult

    shape = reference.shape
    evaluate = make_map(data, reference, nocc, orbs, green, occupied, virtual, update_w, eta)
    base = reference + jnp.asarray(data["delta_v"])
    ids = jnp.asarray(orbs, dtype=jnp.int32)
    computed = jnp.zeros_like(reference, dtype=bool).at[..., ids].set(True)
    rows = jnp.arange(reference.size).reshape(shape)[..., ids].ravel()

    def defect(energy, sigma):
        return energy-jnp.where(computed, base+sigma.real, reference)

    def residual(energy):
        return defect(energy, evaluate(energy)[0])

    n = shape[-1]
    counts = nocc if isinstance(nocc, tuple) else (nocc,)
    t = sum(o*(n-o) for o in counts)
    full = tuple(range(n))
    complete = (orbs == full and (isinstance(nocc, tuple) or
                (green == full and occupied == full[:nocc] and virtual == full[nocc:])))
    local = adaptive and complete and t > 0 and ev._stream_pairs(
        t, reference.size, n, reference.dtype.itemsize)

    def forward(seed):
        # A warm adaptive start already identifies a branch. Skip discovery.
        if local and warm_start:
            x, used = seed, 0
        else:
            x, used, norm = ev.on_shell_diis(
                seed.ravel(), base.ravel(), rows,
                lambda v: evaluate(v.reshape(shape))[0].real.ravel()[rows],
                nocc, max_iter, tol, damping=damping,
                diis_space=ev.DIIS_SPACE if local else diis_space)
            if not local:
                return x, used, norm
        energy, steps, norm = _local_solve(evaluate, x.reshape(shape), reference,
                                           base, nocc, eta, max_iter, tol)
        return energy, used+steps, norm

    if adaptive and not local:
        # Use the existing spin-block search with the physical pole width.
        # The residual and any local repair use the same analytic equation.
        spectral = dict(data, plan=replace(data["plan"], spectral_width=True))
        solution, norm, done, _, info = ev.adaptive_root(
            residual, initial, reference, spectral, orbs=orbs, green=green,
            occupied=occupied, virtual=virtual, nocc=nocc, update_w=update_w,
            eta=eta, max_iter=max_iter, tol=tol, damping=damping, warm_start=warm_start, nw=None)
        steps = info.predictor_steps+info.cd_steps
    else:
        solution, steps, norm = stopped_trajectory(forward, initial)
        done = jnp.isfinite(norm) & (norm < tol)
    require_valid(done, norm, "evGW pole iteration")
    require_occupation_gap(solution.reshape(shape), nocc, "evGW poles")
    plan = data["plan"]
    energy = attach_root(residual, solution.reshape(shape), config=config, converged=done,
                         max_memory=plan.max_memory, reserved_bytes=plan.resident_bytes,
                         operator_min_bytes=plan.working_bytes)
    sigma, slope = evaluate(energy)
    error = defect(energy, sigma)
    valid = computed & jnp.isfinite(sigma) & jnp.isfinite(slope) & (1.-slope > 1.e-10)
    weight = jnp.where(valid, 1./jnp.where(valid, 1.-slope, 1.), jnp.nan)
    return GWResult(mo_energy=energy, mo_coeff=jnp.asarray(coeff), converged=done,
                    sigma_qp=sigma, qp_residual=error, qp_weight=weight,
                    qp_branch_valid=valid, qp_computed_mask=computed,
                    g_orbitals=green, screening_occupied=occupied, screening_virtual=virtual,
                    screening_energy=energy if update_w else reference,
                    method="evgw" if update_w else "evgw0", frequency="poles",
                    pole_iterations=steps)
