"""Bounded coupled corrections for restricted RI-evGW branch tracking."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .._memory import array_device, workspace_bytes
from ._pole_response import make_pole_inverse, pole_workspace_bytes
from .freq import scaled_legendre_grid
from .g0w0 import g0w0_cd_restricted
from .integrals import prepare_restricted, screen_restricted
from .self_energy import sigma_cd


@partial(jax.jit, static_argnames=("nocc", "nw", "max_evaluations"))
def _correct(inputs, seed, *, nocc, nw, eta, tol, max_evaluations, radius):
    """Keep the expensive transforms fixed and recompute W at each spectrum."""
    n = seed.size
    labels = tuple(range(n))
    data = inputs["_preparation"]

    def evaluate(e):
        return g0w0_cd_restricted(**inputs, nocc=nocc, nw=nw, eta=eta,
                                 mo_energy_poles=e, evaluate_only=True)

    def step(state):
        energy, residual, k = state
        inverse = make_pole_inverse(energy, data["vertices"], targets=labels,
            green=labels, occupied=labels[:nocc], virtual=labels[nocc:], nocc=nocc,
            eta=eta, plan=data["plan"])
        trial = energy - inverse(residual)
        valid = (jnp.all(jnp.isfinite(trial)) & (jnp.max(jnp.abs(trial-seed)) <= radius)
                 & (jnp.max(trial[:nocc]) < jnp.min(trial[nocc:])))
        trial = jnp.where(valid, trial, energy)
        r = jax.lax.cond(valid, lambda: evaluate(trial).qp_residual,
                         lambda: jnp.full_like(residual, jnp.nan))
        return trial, r, k + 1

    # This is an initializer. Final acceptance always checks the entire
    # finite-eta CD equation, including its independent external slopes.
    def condition(state):
        _, residual, k = state
        return (k < max_evaluations) & (jnp.max(jnp.abs(residual)) >= tol)
    trial, residual, _ = jax.lax.while_loop(condition, step, (seed, evaluate(seed).qp_residual, 0))
    result = evaluate(trial)
    return trial, residual, result.qp_weight


@jax.jit
def _probe(context, indices, omega):
    """Sequential external-frequency probes share a single W(iw) projection."""
    energy, base, sign, freqs, wts, eta, iw, pair, data = context
    vertices = data["vertices"]
    p = indices[0]
    ctx = dict(mo_energy=energy, ef=.5*(pair[0].max()+pair[1].min()),
               occupation_sign=sign, eta=eta, freqs=freqs, wts=wts,
               wmn_p=iw[1:, p, :], wmn_static=iw[0, p, :], p_index=p,
               b_pm=vertices["b_pm"][:, p, :], b_mp=vertices["b_mp"][:, p, :],
               channels=((pair, vertices["b_ov"], 2.),), execution_plan=data["plan"])

    def equation(w):
        return w - base[p] - sigma_cd(w, ctx).real

    return jax.lax.map(lambda w: jax.jvp(equation, (w,), (jnp.ones_like(w),)), omega)


def direct_seed(energy, coeff, nocc, factors, fock, hcore, density, v_mf, guess, *,
                nw, eta, tol, max_memory, max_evaluations, max_shift, retarded_config,
                max_sweeps, half_width, points):
    from .evgw_seed import _repair
    n = len(energy)
    labels = tuple(range(n))
    reserve = pole_workspace_bytes(n, n, nocc*(n-nocc), np.shape(factors)[0], np.float64)
    reserve += 8*((32*points if max_shift is None else 0) + 2*n*n + 4*n*nw)
    workspace_bytes(max_memory, device=array_device(factors, coeff), resident_bytes=reserve)
    energy, coeff, factors, fock, hcore, density = (
        jnp.asarray(x, dtype=jnp.float64) for x in (energy, coeff, factors, fock, hcore, density))
    if v_mf is not None:
        v_mf = jnp.asarray(v_mf, dtype=jnp.float64)
    data = prepare_restricted(factors, coeff, energy, nocc=nocc, orbs=labels,
        g_orbitals=labels, screening_occupied=labels[:nocc], screening_virtual=labels[nocc:],
        nw=nw, fock=fock, hcore=hcore, density=density, v_mf=v_mf,
        max_memory=max_memory, reserved_bytes=reserve, retarded_config=retarded_config)
    if not bool(jnp.allclose(data["vertices"]["b_pm"], data["vertices"]["b_mp"],
                             rtol=0., atol=1.e-12)):
        raise ValueError("Require symmetric real RI vertices")
    inputs = dict(mo_energy=energy, mo_coeff=coeff, fock_matrix=fock, hcore_matrix=hcore,
                  density_matrix=density, _preparation=data)
    trial = jnp.asarray(guess)
    radius = np.inf if max_shift is None else max_shift
    for k in range(max_sweeps+1):
        trial, residual, z = _correct(inputs, trial, nocc=nocc, nw=nw, eta=eta,
            tol=tol, max_evaluations=max_evaluations, radius=radius)
        if not bool(jnp.all(jnp.isfinite(residual))):
            raise ArithmeticError("Invalid trial spectrum, max_shift exceeded or nonfinite residual")
        residual, z = np.asarray(residual), np.asarray(z)
        valid = np.isfinite(z) & (z > 0.)
        if valid.all() and np.max(abs(residual)) < tol:
            return np.asarray(trial)
        if max_shift is not None or k == max_sweeps:
            break
        lanes = np.flatnonzero(~valid | (abs(residual) > max(1.e-6, tol)))
        if not len(lanes):
            break
        freqs, wts = scaled_legendre_grid(nw)
        pair = trial[:nocc], trial[nocc:]
        iw = screen_restricted(data, pair, jnp.r_[0., freqs])
        sign = jnp.where(jnp.arange(n) < nocc, -1., 1.)
        ctx = trial, energy + data["delta_v"], sign, freqs, wts, eta, iw, pair, data
        repaired = _repair(ctx, np.asarray(trial), lanes, half_width, points, tol, _probe)
        del ctx, iw
        if np.array_equal(repaired, trial):
            break
        if np.max(repaired[:nocc]) >= np.min(repaired[nocc:]):
            raise ArithmeticError("Invalid repaired evGW occupation gap")
        trial = jnp.asarray(repaired)
    raise ArithmeticError("No converged positive-weight evGW seed in local search")
