"""Numerical branch selection and direct RI continuation for CD-evGW."""
from functools import partial
from numbers import Integral, Real

import jax
import jax.numpy as jnp
import numpy as np

from .._memory import DEFAULT_MAX_MEMORY_MB, workspace_bytes
from ..integrals.molecular.jk import build_j_from_df
from ._memory import full_gw_working_bytes
from .branches import _real_array
from .freq import scaled_legendre_grid
from .g0w0 import _exchange_mo, _mo_factors
from .poles import rpa_pole_expansion, screened_w_imag_poles, spin_retarded_resolvent
from .self_energy import sigma_cd


@partial(jax.jit, static_argnames=("nocc",))
def _screen(energy, nocc, factors, freqs, eta):
    """One W per coupled trial, shared by all fixed-G/W crossing probes."""
    ov = factors[:, :nocc, nocc:]
    poles, coupling = rpa_pole_expansion(energy, ov, factors)
    iw = screened_w_imag_poles(poles, coupling, jnp.r_[0., freqs])
    # The spin-resolved resolvent uses sqrt(2*d) for a single spin.
    # Fold two equal spin channels into one spatial transition panel.
    valid, (retarded,) = spin_retarded_resolvent(
        ((energy, jnp.sqrt(2.)*ov, 1.),), (dict(b_pm=factors, b_mp=factors),), eta)
    return valid, iw, retarded


@jax.jit
def _probe(context, indices, omega):
    """Residual and external-frequency slope with G/W held fixed."""
    energy, base, sign, factors, freqs, wts, eta, iw, retarded, ef = context

    def lane(w, p):
        ctx = dict(mo_energy=energy, ef=ef, occupation_sign=sign, eta=eta,
                   freqs=freqs, wts=wts, wmn_p=iw[1:, :, p], wmn_static=iw[0, :, p],
                   p_index=p, b_pm=factors[:, p, :], b_mp=factors[:, :, p],
                   channels=(), resolvent_data=retarded)
        return w - base[p] - sigma_cd(w, ctx).real

    return jax.jvp(lambda w: jax.vmap(lane)(w, indices), (omega,), (jnp.ones_like(omega),))


def _repair(context, trial, lanes, half_width, points, tol, probe_fn=_probe):
    """Select the strongest accepted upward crossing in each local scan."""
    from scipy.optimize import brentq

    updated = trial.copy()
    for p in lanes:
        def probe(w):
            return tuple(np.asarray(a) for a in probe_fn(context, np.full(len(w), p), w))

        grid = trial[p] + np.linspace(-half_width, half_width, points)
        # The finite-eta retarded term can jump as a G pole enters the
        # contour. Test the half-pole separately and bracket on each side.
        cuts = trial[(trial >= grid[0]) & (trial <= grid[-1])]
        extra = np.r_[np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf)]
        grid = np.unique(np.r_[grid, extra[(extra >= grid[0]) & (extra <= grid[-1])]])
        samples = [probe(grid[i:i+64]) for i in range(0, len(grid), 64)]
        values, slopes = (np.concatenate(parts) for parts in zip(*samples))
        hits = (values == 0.) & np.isfinite(slopes) & (slopes > 1e-10)
        candidates = [(1/slopes[i], grid[i]) for i in np.flatnonzero(hits)]
        boundary = np.isin(grid, cuts)
        crossing = (values[:-1] < 0.) & (values[1:] > 0.) & ~boundary[:-1] & ~boundary[1:]
        for i in np.flatnonzero(crossing):
            # Reuse both sampled endpoints and the final refinement slope.
            cache = {grid[j]: (values[j], slopes[j]) for j in (i, i+1)}

            def residual(x):
                if x not in cache:
                    value, slope = probe(np.array([x]))
                    cache[x] = (value[0], slope[0])
                return cache[x][0]

            if not (np.isfinite(values[i]) and np.isfinite(values[i+1])):
                continue
            x = brentq(residual, grid[i], grid[i+1], xtol=1e-14)
            error = residual(x)
            slope = cache[x][1]
            if abs(error) < tol and np.isfinite(slope) and slope > 1e-10:
                candidates.append((1/slope, x))
        if candidates:
            weight, best = max(candidates)
            if any(abs(x-best) > tol and abs(z-weight) <= 1e-6*max(1., weight)
                   for z, x in candidates):
                raise ArithmeticError(f"Ambiguous local evGW branch at orbital {p}")
            updated[p] = best
    return updated


def evgw_branch_seed(*, mo_energy, mo_coeff, nocc, df_factors, fock_matrix, hcore_matrix,
                     density_matrix, v_mf_matrix=None, nw=100, eta=1e-3, initial_guess=None,
                     previous=None, max_shift=.05, half_width=.115, points=1301,
                     max_sweeps=4, max_evaluations=160, tol=1e-10, max_transitions=256,
                     max_memory=DEFAULT_MAX_MEMORY_MB, backend="spectral", retarded_config=None):
    """Construct a numerical initial_guess for evgw_cd_restricted(update_w=True).

    Supply real symmetric AO RI factors and the full canonical reference.
    initial_guess may be an approximate spectrum, e.g. qsGW. previous tracks
    an accepted branch in matching orbital order without local reselection.
    All energies are Hartree. A finite scan cannot prove global maximal Z.
    Invoke outside transformations and recheck convergence with the native
    driver before differentiating. Only the native solution is an observable.
    The default spectral search runs on the CPU. With backend="direct"
    the numerical correction runs on the RI device without an RPA
    eigenbasis. Supply a matched previous spectrum for local continuation,
    or an initial_guess for coupled correction with optional lane repair.
    """

    arrays = (mo_energy, mo_coeff, df_factors, fock_matrix, hcore_matrix, density_matrix,
              v_mf_matrix, initial_guess, previous)
    controls = (nocc, nw, eta, max_shift, half_width, points, max_sweeps,
                max_evaluations, tol, max_transitions, max_memory)
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves((arrays, controls))):
        raise TypeError("evgw_branch_seed uses host-only selection outside JIT and AD")
    if not jax.config.x64_enabled:
        raise ValueError("evgw_branch_seed requires JAX float64")
    if initial_guess is not None and previous is not None:
        raise ValueError("Supply initial_guess or previous, never both")
    for key, value in (("nw", nw), ("points", points), ("max_evaluations", max_evaluations),
                       ("max_transitions", max_transitions), ("max_sweeps", max_sweeps)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if key == "max_sweeps" else 1):
            raise ValueError(f"Invalid {key}")
    for key, value in (("eta", eta), ("tol", tol), ("max_shift", max_shift), ("half_width", half_width)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    energy = _real_array("mo_energy", mo_energy)
    n = energy.size
    if (energy.ndim != 1 or isinstance(nocc, bool) or not isinstance(nocc, Integral)
            or not 0 < nocc < n or points < 2):
        raise ValueError("Require a spectrum with occupied and virtual levels, and points >= 2")
    if np.max(energy[:nocc]) >= np.min(energy[nocc:]):
        raise ValueError("Require a positive reference occupation gap")
    nt = nocc * (n-nocc)
    if backend not in ("spectral", "direct"):
        raise ValueError("backend must be 'spectral' or 'direct'")
    if backend == "spectral" and retarded_config is not None:
        raise ValueError("retarded_config requires the direct backend")
    if backend == "spectral" and nt > max_transitions:
        raise ValueError("evGW seed exceeds max_transitions")
    if np.ndim(mo_coeff) != 2 or np.shape(mo_coeff)[1] != n or np.ndim(df_factors) != 3:
        raise ValueError("Expected mo_coeff (nao,nmo) and df_factors (naux,nao,nao)")
    nao, q = np.shape(mo_coeff)[0], np.shape(df_factors)[0]
    if nao < n or not q or np.shape(df_factors)[1:] != (nao, nao):
        raise ValueError("Incompatible MO or auxiliary dimensions")
    if any(np.shape(x) != (nao, nao) for x in (fock_matrix, hcore_matrix, density_matrix)):
        raise ValueError("Expected square AO Fock, core and density matrices")
    if v_mf_matrix is not None and np.shape(v_mf_matrix) != (nao, nao):
        raise ValueError("Expected v_mf_matrix (nao,nao)")
    if any(np.iscomplexobj(x) for x in arrays if x is not None):
        raise ValueError("evGW branch seeds require real inputs")
    guess = previous if previous is not None else initial_guess
    guess = energy if guess is None else _real_array("seed", guess)
    if guess.shape != energy.shape:
        raise ValueError("Seed must have shape (nmo,)")
    if backend == "direct":
        from ._evgw_tracking import direct_seed
        if not np.all(np.isfinite(guess)) or np.max(guess[:nocc]) >= np.min(guess[nocc:]):
            raise ValueError("Direct seed requires a positive initial occupation gap")
        return direct_seed(mo_energy, mo_coeff, nocc, df_factors, fock_matrix, hcore_matrix,
                           density_matrix, v_mf_matrix, guess, nw=nw, eta=eta, tol=tol,
                           max_memory=max_memory, max_evaluations=max_evaluations,
                           max_sweeps=max_sweeps, half_width=half_width, points=points,
                           max_shift=max_shift if previous is not None else None,
                           retarded_config=retarded_config)
    from scipy.optimize import root
    # Bound the dense pole basis, projections, host/device copies and a scan tile.
    needed = full_gw_working_bytes(q, n, nw, transitions=nt)
    needed += 8*(6*q*nao**2 + 12*nao**2 + max(64, n)*n*(16*nt + 8*nw) + 32*points)
    cpu = jax.devices("cpu")[0]
    if needed > workspace_bytes(max_memory, device=cpu):
        raise ValueError("evGW branch seed workspace exceeds max_memory")
    with jax.default_device(cpu):
        coeff = jnp.asarray(_real_array("mo_coeff", mo_coeff))
        ao = jnp.asarray(_real_array("df_factors", df_factors))
        if v_mf_matrix is None:
            v_mf_matrix = (jnp.asarray(_real_array("fock_matrix", fock_matrix))
                           - _real_array("hcore_matrix", hcore_matrix)
                           - build_j_from_df(ao, _real_array("density_matrix", density_matrix)))
        v = jnp.asarray(_real_array("v_mf_matrix", v_mf_matrix))
        factors = _mo_factors(ao, coeff, max_memory=max_memory)
        if not np.allclose(factors, factors.swapaxes(1, 2), rtol=0., atol=1e-12):
            raise ValueError("Require symmetric real RI vertices")
        base = energy + jnp.diag(_exchange_mo(factors, nocc) - coeff.T @ v @ coeff)
        freqs, wts = scaled_legendre_grid(nw)
        sign = jnp.where(jnp.arange(n) < nocc, -1., 1.)

        def evaluate(e):
            if not np.all(np.isfinite(e)) or np.min(e[nocc:]) <= np.max(e[:nocc]):
                raise ArithmeticError("Invalid evGW trial spectrum or occupation gap")
            valid, iw, retarded = _screen(e, nocc, factors, freqs, eta)
            if not valid:
                raise ArithmeticError("Ill-conditioned evGW retarded resolvent")
            ef = .5 * (np.max(e[:nocc]) + np.min(e[nocc:]))
            context = e, base, sign, factors, freqs, wts, eta, iw, retarded, ef
            residual, slope = _probe(context, np.arange(n), e)
            return np.asarray(residual), np.asarray(slope), context

        trial = guess.copy()
        for k in range(max_sweeps+1):
            answer = root(lambda e: evaluate(e)[0], trial, method="hybr",
                          options=dict(xtol=1e-13, factor=.001 if k else .005, maxfev=max_evaluations))
            trial = answer.x
            residual, slope, context = evaluate(trial)
            valid = np.isfinite(slope) & (slope > 1e-10)
            if valid.all() and np.max(abs(residual)) < tol:
                if previous is not None and np.max(abs(trial-guess)) > max_shift:
                    raise ArithmeticError("evGW continuation exceeded max_shift")
                return trial
            if previous is not None or k == max_sweeps:
                break
            lanes = np.flatnonzero(~valid | (abs(residual) > max(1.e-6, tol)))
            trial = _repair(context, trial, lanes, half_width, points, tol)
    raise ArithmeticError("No converged positive-weight evGW seed in local search")
