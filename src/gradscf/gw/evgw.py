"""Eigenvalue-only self-consistent GW (evGW) -- Stage 3.

evGW re-injects the quasiparticle energies into both the Green's function
and the RPA screened interaction (orbitals and density frozen) until the
QP spectrum is self-consistent:

    e_{n+1} = G0W0[e_n]   (fixed-point iteration with optional damping)

The drivers re-evaluate the G0W0 machinery
(:func:`gradscf.gw.g0w0_cd_restricted` / ``_unrestricted`` /
:func:`gradscf.gw.pbc.krgw.g0w0_cd_gamma`) with the current QP spectrum
in G and W, retaining the original mean-field base in the Dyson equation.
The default outer loop is eager. ``differentiation`` opts into a compiled
primal and implicit outer root response; ``diff_mode`` alone controls only
the inner QP machinery and does not enable outer response.
Convergence certifies the on-shell residual of the chosen discrete CD
grid. Molecular static-W subtraction supplies the contour's own-pole limit;
frequency-grid accuracy still requires independent convergence checks.

References
----------
- M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986).
  DOI:10.1103/PhysRevB.34.5390
- M. Shishkin and G. Kresse, Phys. Rev. B 75, 235102 (2007).
  DOI:10.1103/PhysRevB.75.235102 (evGW convergence behavior)
- X. Blase, C. Attaccalite and V. Olevano, Phys. Rev. B 83, 115103 (2011).
  DOI:10.1103/PhysRevB.83.115103
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from numbers import Integral

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .g0w0 import (
    g0w0_cd_restricted,
    _prediction_rank,
    _validate_drpa_rank,
    _run_g0w0_numerics,
    _run_g0w0_residual,
    _prepare_unrestricted,
    _screen_unrestricted,
    _run_ugw_numerics,
    _run_ugw_residual,
)
from .types import GWResult
from .._memory import DEFAULT_MAX_MEMORY_MB
from ..scf.autodiff import SCFDifferentiationConfig
from ..solvers.nonlinear import NonlinearConfig, attach_root, solve_nonlinear
from .outer_response import linear_config, require_occupation_gap, require_valid, require_real
from ._continuation import check_steps, continuation_seed, path_width, stopped_trajectory


# Static algorithm and layout only. Molecular arrays stay dynamic.
_EV_STATIC = ("nocc", "orbs", "nw", "eta", "max_iter", "tol", "damping", "update_w",
              "max_memory", "reserved_bytes", "retarded_config", "ev_solver", "broadening",
              "diis_space", "diff_mode", "response_preconditioner", "differentiation", "_tracking_trial")


def _width_layout(broadening, eta, config, continuation_eta=None):
    if broadening == "cd":
        return config
    if broadening != "spectral":
        raise ValueError("broadening must be 'cd' or 'spectral'")
    if not 0 < float(eta) < float("inf") or continuation_eta is not None:
        raise ValueError("Spectral broadening requires a fixed finite positive eta")
    from ._retarded import RetardedBatch
    if config is not None and not isinstance(config, RetardedBatch):
        raise ValueError("Spectral broadening requires direct retarded screening")
    return config or RetardedBatch()


def _spectral_preparation(data, nw, eta, rank=None):
    """Keep a shared frequency grid away from the removable z = iν singularity."""
    from .freq import scaled_legendre_grid

    plan = data["plan"]
    if not plan.retarded_batch_size:
        raise ValueError("Spectral broadening needs a retarded batch in the prepared layout")
    nu, weights = data["grid"] if "grid" in data else scaled_legendre_grid(nw)
    # Changing the common Gauss-Legendre scale preserves the integral on
    # [0, infinity). Both the fixed W0 and moving W use this exact grid.
    near = jnp.min(jnp.abs(nu-eta)) < 0.1*eta/nw
    scale = jnp.where(near, 1.+1./nw, 1.)
    # Projected predictors must not restore a transition-square workspace.
    plan = replace(plan, spectral_width=True, spectral_frame=rank is None)
    return dict(data, plan=plan, grid=(nu*scale, weights*scale))


def _adaptive_driver(solve, *, _on_iteration=None, _progress=None, **inputs):
    if _progress is not None:
        raise ValueError("Adaptive evGW cannot resume or checkpoint an outer iteration")
    from .._memory import array_device, compiled_memory_mb, workspace_bytes
    device = array_device(*jax.tree.leaves(inputs["mo_energy"]))
    budget = compiled_memory_mb(inputs["max_memory"], device)
    inputs["max_memory"] = budget
    if "_preparation" in inputs:
        data = inputs["_preparation"]
        plan = data["plan"]
        budget = min(budget, plan.max_memory)
        workspace_bytes(budget, device=device, resident_bytes=plan.resident_bytes+plan.working_bytes)
        inputs["_preparation"] = dict(data, plan=replace(plan, max_memory=budget))
    result = solve(**inputs)
    if _on_iteration is not None and result.ev_iterations is not None:
        _on_iteration(residual_norm=jnp.max(jnp.abs(result.qp_residual)),
                      predictor_steps=result.ev_iterations.predictor_steps,
                      cd_steps=result.ev_iterations.cd_steps)
    return result


def _converged_result(result, computed, tol, converged):
    """Keep fixed-G/W branch validity separate from the coupled outer root."""
    branch = jnp.ones_like(computed)
    if result.qp_branch_valid is not None:
        branch = branch & result.qp_branch_valid
    if result.qp_weight is not None:
        branch = branch & jnp.isfinite(result.qp_weight) & (result.qp_weight > 0)
    branch = ~computed | branch
    require_valid(jnp.all(branch), jnp.max(jnp.abs(result.qp_residual)),
                  "evGW quasiparticle slope")
    mask = ~computed | ((jnp.abs(result.qp_residual) < tol) & branch)
    require_valid(jnp.all(mask), jnp.max(jnp.abs(result.qp_residual)), "evGW endpoint")
    return replace(result, converged=converged & jnp.all(mask),
                   converged_mask=mask,
                   qp_computed_mask=computed)


def _validate_solver(ev_solver, update_w, eta, diis_space, progress, differentiation,
                     response_preconditioner, continuation_steps=0):
    if ev_solver not in ("standard", "adaptive"):
        raise ValueError("ev_solver must be 'standard' or 'adaptive'")
    if ev_solver == "adaptive":
        if continuation_steps or diis_space or progress is not None:
            raise ValueError("Adaptive evGW uses its own predictor and secant history, without DIIS, continuation or restart")
        if not (0 < float(eta) < float("inf")):
            raise ValueError("Adaptive evGW requires finite positive eta")
    if type(update_w) is not bool:
        raise TypeError("update_w must be boolean")
    if type(response_preconditioner) is not bool:
        raise TypeError("response_preconditioner must be boolean")
    if response_preconditioner and differentiation is None:
        raise ValueError("response_preconditioner requires implicit differentiation")


def _minimum_slope(z, strength, computed):
    # The native Z uses unscaled correlation at fixed G/W. Scale the
    # self-energy derivative before inverting the partial slope.
    slope = (1-strength)+strength/jnp.where(computed, z, 1.)
    finite = jnp.isfinite(z) & jnp.isfinite(slope)
    # Sort a nonfinite computed level first and exclude frozen orbitals.
    rank = jnp.where(computed, jnp.where(finite, slope, -jnp.inf), jnp.inf)
    orbital = jnp.argmin(rank).astype(jnp.int32)
    return jnp.where(finite[orbital], slope[orbital], jnp.nan), orbital


def _continue_evgw(base, computed, nocc, residual, weight, inverse, *, steps, tol, max_iter,
                   damping, diis_space, memory):
    """Solve E - base - lambda Sigma_c(E) on the requested levels only."""
    from ..solvers.memory import plan_nonlinear
    from ..solvers.nonlinear.diis import diis_extrapolate

    history = ()
    if diis_space:
        cfg, _ = plan_nonlinear(base.size, base.dtype, NonlinearConfig(diis_space=diis_space),
                                memory["max_memory"], resident_bytes=memory["reserved_bytes"],
                                operator_min_bytes=memory["operator_min_bytes"],
                                device=getattr(base, "device", None))
        ring = jnp.zeros((cfg.diis_space, base.size), dtype=base.dtype)
        zero = jnp.array(0, dtype=jnp.int32)
        history = (ring, ring, zero, zero)

    def correct(seed, strength):
        def step(loop):
            energy, iteration, _, _, hist = loop
            valid = (jnp.all(jnp.isfinite(energy)) &
                     (jnp.max(energy[:nocc]) < jnp.min(energy[nocc:])))
            error = jax.lax.cond(valid, lambda: (1 - strength) * (energy - base)
                                 + strength * residual(energy),
                                 lambda: jnp.full_like(base, jnp.nan))
            norm = jnp.max(jnp.abs(error))
            done = norm < tol
            # Only the update drops smooth terms. Acceptance always checks
            # the full CD residual at the current strength.
            delta = jax.lax.cond(~done & jnp.isfinite(norm),
                                 lambda: inverse(energy, strength)(error),
                                 lambda: jnp.zeros_like(error))
            trial = energy - (1 - damping) * delta
            if diis_space:
                trial, *updated = diis_extrapolate(trial, error, *hist)
                hist = tuple(updated)
            trial = jnp.where(computed, trial, base)
            return jnp.where(done, energy, trial), iteration + 1, norm, done, hist

        state, _, norm, done, _ = jax.lax.while_loop(
            lambda loop: (loop[1] < max_iter) & ~loop[3] & jnp.isfinite(loop[2]),
            step, (seed, 0, jnp.array(0.), False, history))

        def check_slope():
            return _minimum_slope(weight(state), strength, computed)[0] > 1.e-10

        accepted = jax.lax.cond(done, check_slope, lambda: False)
        return state, accepted, norm

    # At lambda=0 the energy Jacobian is identity, so E'(0) = Sigma_c(base).
    return continuation_seed(base, correct, lambda x: -residual(x),
                             steps=steps, tol=tol, method="evGW")


def _evgw_loop(
    driver: Callable[..., GWResult],
    mo_energy_mf,
    *,
    max_iter: int = 20,
    tol: float = 1e-6,
    damping: float = 0.0,
    diis_space: int = 0,
    initial_guess=None,
    differentiation: SCFDifferentiationConfig | None = None,
    residual_driver: Callable[..., Array] | None = None,
    continuation_steps=0,
    continuation_method="coupling",
    continuation_eta=None,
    continuation_inverse=None,
    ev_solver="standard",
    drpa_rank=None,
    reuse_inverse=False,
    response_preconditioner=None,
    response_bytes=0,
    _tracking_trial=False,
    _on_iteration=None,
    _progress=None,
    **kwargs,
) -> GWResult:
    """Shared fixed-point iteration around a G0W0 driver.

    ``mo_energy_mf`` stays the fixed mean-field base of the QP equation;
    only the pole spectrum (``mo_energy_poles`` of the drivers) is iterated.
    Iterate the diagonal self-consistent residual
    F(E) = E - e_mf - Re Sigma(E; G[E], W[E]) - delta_v.
    Each driver evaluates F with G/W rebuilt at E; the returned result
    and the unscaled residual share that same spectrum. Fixed-G/W partial
    frequency derivatives at a pole are not used to precondition this map.
    """
    if not 0.0 <= damping < 1.0:
        raise ValueError("damping must be in [0, 1).")
    if max_iter < 1 or tol <= 0.0:
        raise ValueError("max_iter and tol must be positive.")
    if not isinstance(diis_space, Integral) or isinstance(diis_space, bool) or diis_space < 0:
        raise ValueError("diis_space must be a nonnegative integer.")
    e_old = jnp.asarray(mo_energy_mf, dtype=jnp.float64)
    plan = kwargs.get("_preparation", {}).get("plan")
    memory = ({} if plan is None else dict(max_memory=plan.max_memory,
        reserved_bytes=plan.resident_bytes + response_bytes, operator_min_bytes=plan.working_bytes))
    occupations = kwargs.get("nocc")
    selected = kwargs.get("orbs")
    selected = (jnp.arange(e_old.shape[-1]) if selected is None
                else jnp.asarray(tuple(selected), dtype=jnp.int32))
    computed = jnp.zeros_like(e_old, dtype=bool).at[..., selected].set(True)
    trace = None
    if continuation_steps:
        base = jnp.where(computed, e_old + kwargs["_preparation"]["delta_v"], e_old)
        require_occupation_gap(base, occupations, "evGW exchange anchor")
        def width(s):
            return path_width(kwargs["eta"], continuation_eta, s)

        def dyson(energy, s=1.):
            return residual_driver(mo_energy_poles=energy, **dict(kwargs, eta=width(s)))

        def weight(energy, s=1.):
            return driver(mo_energy_poles=energy, evaluate_only=True,
                          **dict(kwargs, eta=width(s))).qp_weight

        if continuation_method == "arclength":
            from ._arclength import arclength_seed

            def equation(x, strength):
                # Identity rows retain the frozen orbital boundary conditions.
                return jnp.where(computed, (1-strength)*(x-base)+strength*dyson(x, strength), x-base)

            initial_guess, trace = arclength_seed(
                base, equation, lambda x: -dyson(x, 0.), steps=continuation_steps,
                max_iter=max_iter, tol=tol, method="evGW",
                inverse=lambda x, s: continuation_inverse(x, s, width(s)),
                admissible=lambda x: jnp.max(x[:occupations]) < jnp.min(x[occupations:]),
                slope_check=lambda x, s: _minimum_slope(weight(x, s), s, computed), memory=memory)
        else:
            initial_guess = _continue_evgw(
                base, computed, occupations, dyson, weight, continuation_inverse,
                steps=continuation_steps, tol=tol, max_iter=max_iter,
                damping=damping, diis_space=diis_space, memory=memory)
    if initial_guess is not None:
        guess = jnp.asarray(initial_guess)
        if guess.shape != e_old.shape or jnp.iscomplexobj(guess):
            raise ValueError("initial_guess must be real and match the full mean-field spectrum.")
        require_valid(jnp.all(jnp.isfinite(guess)), jnp.max(jnp.abs(guess)), "evGW initial guess")
        # Numerical continuation cannot alter frozen levels or the MF base.
        e_old = jnp.where(computed, jax.lax.stop_gradient(guess), e_old)
    if occupations is not None:
        require_occupation_gap(e_old, occupations, "evGW")
    adaptive = ev_solver == "adaptive"
    if differentiation is not None or diis_space or adaptive:
        config = linear_config(differentiation or SCFDifferentiationConfig())

        def residual(energy):
            if occupations is not None:
                require_occupation_gap(energy, occupations, "evGW")
            if residual_driver is None:
                error = driver(mo_energy_poles=energy, evaluate_only=True, **kwargs).qp_residual
            else:
                error = residual_driver(mo_energy_poles=energy, **kwargs)
            # Unrequested levels follow the original MF spectrum. Their
            # equations must not be zero rows in the outer response Jacobian.
            return jnp.where(computed, error, energy - mo_energy_mf)

        def body(state):
            energy, iteration, _, _ = state
            error = residual(energy)
            norm = jnp.max(jnp.abs(error))
            done = jnp.isfinite(norm) & (norm < tol)
            energy = energy - jnp.where(done, 0., 1. - damping) * error
            return energy, iteration + 1, norm, done

        info = None
        if adaptive:
            from ._adaptive import adaptive_root
            energy, norm, done, inverse, info = adaptive_root(
                residual, e_old, mo_energy_mf, kwargs["_preparation"], orbs=kwargs["orbs"],
                green=kwargs.get("g_orbitals"), occupied=kwargs.get("screening_occupied"),
                virtual=kwargs.get("screening_virtual"), nocc=occupations,
                update_w=kwargs["screening_energy"] is None, eta=kwargs["eta"],
                max_iter=max_iter, tol=tol, damping=damping, warm_start=initial_guess is not None,
                drpa_rank=drpa_rank, tracking_trial=_tracking_trial)
            if _on_iteration is not None:
                _on_iteration(residual_norm=norm, predictor_steps=info.predictor_steps,
                              cd_steps=info.cd_steps)
        elif continuation_steps:
            # A further extrapolation can move the accepted endpoint away
            # from a repelling fixed point. Check it in the physical graph.
            energy = jax.lax.stop_gradient(e_old)
            norm = jnp.max(jnp.abs(residual(energy)))
            done = jnp.isfinite(norm) & (norm < tol)
        elif diis_space:
            # Keep the same physical residual; only the numerical trajectory
            # changes. The shared solver owns DIIS and implicit JVP/VJP.
            shape = e_old.shape
            solved = solve_nonlinear(lambda e: residual(e.reshape(shape)).reshape(-1),
                e_old.reshape(-1), update=lambda e, error: e-error,
                # Sum of QP levels is an iteration monitor, not a total energy.
                observable=jnp.sum,
                config=NonlinearConfig(maxiter=max_iter, residual_tol=tol, energy_tol=tol,
                                       diis_space=int(diis_space), damping=damping),
                linear_config=config, response_preconditioner=response_preconditioner, **memory)
            energy, norm = solved.solution.reshape(shape), solved.residual_norm
            done = solved.converged & (norm < tol)
        else:
            def numerical_forward(seed):
                return jax.lax.while_loop(
                    lambda state: (state[1] < max_iter) & ~state[3], body,
                    (seed, jnp.array(0), jnp.array(jnp.inf), jnp.array(False)))
            energy, _, norm, done = stopped_trajectory(numerical_forward, e_old)
        norm, done = jax.tree.map(jax.lax.stop_gradient, (norm, done))
        require_valid(done, norm, "evGW dRPA rank agreement" if isinstance(drpa_rank, tuple) else "evGW")
        if not diis_space or continuation_steps:
            if adaptive and reuse_inverse and inverse is not None:
                # Reuse the already available inverse for the full coupled
                # implicit response, including the transpose solve.
                apply = lambda v: (inverse @ v.ravel()).reshape(v.shape)
            else:
                apply = None if response_preconditioner is None else response_preconditioner(energy)
            energy = attach_root(residual, energy, config=config, converged=done,
                                 preconditioner=apply, **memory)
        result = driver(mo_energy_poles=energy, evaluate_only=True, **kwargs)
        return _converged_result(replace(result, continuation_trace=trace, ev_iterations=info), computed, tol, done)
    start = _progress.step if _progress is not None else 0
    if start:
        restored = _progress.take("spectrum", e_old.shape, e_old.dtype)
        if not bool(jnp.all(computed | (restored == e_old))):
            raise ValueError("Invalid evGW progress spectrum for frozen orbitals")
        e_old = restored
    for _ in range(start, int(max_iter)):
        if occupations is not None:
            require_occupation_gap(e_old, occupations, "evGW")
        if residual_driver is None:
            result = driver(mo_energy_poles=e_old, evaluate_only=True, **kwargs)
            residual = result.qp_residual
        else:
            residual = residual_driver(mo_energy_poles=e_old, **kwargs)
        delta = float(jnp.max(jnp.abs(residual)))
        if delta < tol and residual_driver is not None:
            result = driver(mo_energy_poles=e_old, evaluate_only=True, **kwargs)
            # Certify the returned state with the residual of the full graph.
            residual = result.qp_residual
            delta = float(jnp.max(jnp.abs(residual)))
        if _on_iteration is not None:
            _on_iteration(residual_norm=delta)
        if delta < tol:
            return _converged_result(replace(result, continuation_trace=trace), computed, tol, True)
        e_old = e_old - (1.0 - damping) * residual
        if _progress is not None:
            _progress.save(spectrum=e_old)
    raise ArithmeticError(
        f"evGW did not converge in {max_iter} iterations (last max|Dyson residual| = "
        f"{float(delta):.3e} > {tol}). Increase max_iter or damping; "
        "no fallback result is returned."
    )


def evgw_cd_restricted(
    *,
    mo_energy: Array,
    mo_coeff: Array,
    nocc: int,
    df_factors: Array | None = None,
    fock_matrix: Array,
    hcore_matrix: Array,
    density_matrix: Array,
    nw: int = 100,
    eta: float = 1e-3,
    orbs: Sequence[int] | None = None,
    diff_mode: str = "implicit",
    max_iter: int = 20,
    tol: float = 1e-6,
    damping: float = 0.0,
    diis_space: int = 0,
    initial_guess: Array | None = None,
    ev_solver: str = "standard",
    broadening: str = "cd",
    drpa_rank: int | tuple[int, ...] | None = None,
    continuation_steps: int = 0,
    continuation_method: str = "coupling",
    continuation_eta: float | None = None,
    update_w: bool = True,
    differentiation: SCFDifferentiationConfig | None = None,
    response_preconditioner: bool = False,
    g_orbitals: Sequence[int] | None = None,
    screening_occupied: Sequence[int] | None = None,
    screening_virtual: Sequence[int] | None = None,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
    reserved_bytes: int = 0,
    screening_config=None,
    retarded_config=None,
    iw_time_grid=None,
    v_mf_matrix=None,
    eri=None,
    eri_pair_matrix=None,
    direct_basis=None,
    _preparation=None,
    _on_iteration=None,
    _progress=None,
    _tracking_trial=False,
) -> GWResult:
    """Spin-restricted evGW with contour deformation.

    Parameters are those of :func:`gradscf.gw.g0w0_cd_restricted` plus the
    iteration controls ``max_iter`` / ``tol`` / ``damping``.  Note the evGW
    loop evaluates the requested orbitals; restricting ``orbs`` freezes the
    remaining energies at mean-field values. ``update_w=False`` implements
    evGW0 with the original spectrum in W throughout the iterations. W is
    built once per evGW0 call and reused across the outer iterations.
    Correlation windows are passed through unchanged to the shared CD driver.
    ``differentiation=SCFDifferentiationConfig(mode="implicit")`` enables
    JIT/JVP/VJP of the outer Dyson root, including G/W response. Cached W0
    retains its derivative with respect to the original inputs. The default
    eager path is unchanged. Unconverged roots raise; unresolved implicit
    linear solves return NaNs under the shared solver policy.
    ``diis_space>0`` selects the shared compiled DIIS iteration and its implicit
    outer response; zero preserves the original iteration. The existing
    max_iter/tol/damping controls still apply, with an additional tol gate on
    the change in the sum of QP levels (a convergence monitor, not total energy).
    ``initial_guess`` supplies numerical pole energies for local continuation;
    its shape is the full mean-field spectrum. Unrequested levels stay at MF.
    Its tangent is ignored, while the original MF/G/W inputs retain response.
    Neither an initial guess nor DIIS selects a global largest-weight branch.
    ``broadening="spectral"`` uses a single Lorentzian width on the
    self-energy poles. The default "cd" keeps the original CD convention.
    ``drpa_rank`` optionally projects only the adaptive RI predictor.
    An approximate initial spectrum can lead to a different converged branch.
    ``ev_solver="adaptive"`` builds a numerical multipole predictor,
    repairs weak or stalled rows, then uses coupled inverse secant updates
    on the complete CD equation. The response always uses that equation.
    With RI or four-center inputs, positive ``continuation_steps=N`` follows the exchange-only
    diagonal root to full correlation with adaptive increments of at most
    1/N and max_iter iterations per stage. The pole Jacobian accelerates
    corrections. Each converged stage requires positive fixed-G/W slopes
    at the current correlation strength. The original residual and response
    still define the result.
    Set ``continuation_method="arclength"`` to track the state and coupling
    jointly using bordered Newton–GMRES. Optional ``continuation_eta``
    sets the starting broadening in Ha on a linear path to ``eta``.
    The final unscaled equation and
    implicit derivative are unchanged. Both modes exclude ``initial_guess``
    and restart.
    response_preconditioner=True builds a numerical GMRES inverse from
    retarded residue derivatives in the chosen auxiliary or OV space.
    The tangent and adjoint solve still use the full CD residual.
    The fixed occupied/virtual labels require a finite positive occupation
    gap at every G/W evaluation; an inverted or closed gap is rejected.
    Final computed levels also require a finite positive fixed-G/W weight.
    This local frequency-slope check does not replace the coupled outer
    Jacobian or enumerate all quasiparticle branches.
    """
    require_real(mo_energy, mo_coeff, df_factors, fock_matrix, hcore_matrix, density_matrix)
    mo_energy = jnp.asarray(mo_energy, dtype=jnp.float64)
    mo_coeff = jnp.asarray(mo_coeff, dtype=jnp.float64)
    nocc = int(nocc)
    if not 0 < nocc < mo_energy.size:
        raise ValueError("Restricted GW requires occupied and virtual orbitals")
    retarded_config = _width_layout(broadening, eta, retarded_config, continuation_eta)
    _validate_solver(ev_solver, update_w, eta, diis_space, _progress, differentiation,
                     response_preconditioner, continuation_steps)
    _validate_drpa_rank(drpa_rank, solver=ev_solver, selected=df_factors is not None
                        or (_preparation is not None and "vertices" in _preparation))
    if (response_preconditioner or continuation_steps) and all(x is None for x in (
            df_factors, _preparation, eri, eri_pair_matrix, direct_basis)):
        raise ValueError("The pole preconditioner requires RI vertices or four-center integrals")
    check_steps(continuation_steps, continuation_method, continuation_eta)
    if continuation_steps:
        if initial_guess is not None or (_progress is not None and _progress.step):
            raise ValueError("evGW continuation cannot use initial_guess or resume a partial iteration.")
    from .g0w0 import _requested_orbitals, _window_indices
    from .integrals import prepare_restricted, screen_restricted
    from .conventional import prepare, screened
    from .freq import scaled_legendre_grid
    orbs = _requested_orbitals(orbs, mo_energy.shape[0])
    gi = _window_indices(g_orbitals, range(mo_energy.size), "g_orbitals")
    oi = _window_indices(screening_occupied, range(nocc), "screening_occupied")
    va = _window_indices(screening_virtual, range(nocc, mo_energy.size), "screening_virtual")
    if drpa_rank is not None and not (gi and oi and va):
        raise ValueError("drpa_rank requires nonempty G and screening windows")
    drpa_rank = _prediction_rank(drpa_rank, len(oi)*len(va))
    if _preparation is not None:
        sources = sum(x is not None for x in (eri, eri_pair_matrix, direct_basis))
        if "vertices" in _preparation:
            if df_factors is not None or sources:
                raise ValueError("Precomputed selected RI requires a single streamed integral source")
        elif "matrix" not in _preparation or df_factors is not None or sources != 1:
            raise ValueError("Precomputed transition vertices require one four-center source")
        data = _preparation
    elif df_factors is None:
        if iw_time_grid is not None:
            raise NotImplementedError("Imaginary-time screening requires selected molecular RI vertices")
        data = prepare(mo_coeff, mo_energy,
            source=dict(eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis),
            nocc=nocc, orbs=orbs, gi=gi, oi=oi, va=va, nw=nw,
            fock=fock_matrix, hcore=hcore_matrix, density=density_matrix,
            max_memory=max_memory, reserved_bytes=reserved_bytes,
            config=screening_config, v_mf=v_mf_matrix, retarded_config=retarded_config)
    else:
        if any(x is not None for x in (eri, eri_pair_matrix, direct_basis)):
            raise ValueError("Supply exactly one integral representation")
        data = prepare_restricted(df_factors, mo_coeff, mo_energy, nocc=nocc,
            orbs=orbs, g_orbitals=gi, screening_occupied=oi, screening_virtual=va,
            nw=nw, fock=fock_matrix, hcore=hcore_matrix, density=density_matrix,
            v_mf=v_mf_matrix, max_memory=max_memory, reserved_bytes=reserved_bytes,
            screening_config=screening_config, retarded_config=retarded_config)
    if broadening == "spectral":
        data = _spectral_preparation(data, nw, eta, drpa_rank)
    if not update_w:
        frequencies, _ = data["grid"] if "grid" in data else scaled_legendre_grid(nw)
        frequencies = jnp.concatenate((jnp.zeros(1), frequencies))
        pair = (mo_energy[jnp.asarray(oi, dtype=jnp.int32)],
                mo_energy[jnp.asarray(va, dtype=jnp.int32)])
        projected = (screen_restricted(data, pair, frequencies, iw_time_grid=iw_time_grid)
                     if "vertices" in data
                     else screened(data, (pair[1][None, :]-pair[0][:, None]).reshape(-1), frequencies))
        data = {**data, "projected": projected}
        if data["plan"].ri_panel_size and "vertices" in data and continuation_eta is None:
            # G moves but W0 (including its preconditioner) stays in the
            # reference frame. Preserve its parameter and geometry response.
            from ._ri_panel import prepare_ri_panel
            channels = ((pair, data["vertices"]["b_ov"], 2.),)
            data["fixed_ri"] = prepare_ri_panel(channels, 0. if data["plan"].spectral_width else eta)
    inverse = None
    response_bytes = 0
    if ev_solver == "adaptive" and response_preconditioner:
        response_bytes = mo_energy.size**2 * mo_energy.dtype.itemsize
    if (response_preconditioner and ev_solver != "adaptive") or continuation_steps:
        from ._pole_response import make_pole_inverse, pole_workspace_bytes
        from .._memory import array_device, workspace_bytes

        plan = data["plan"]
        transitions = len(oi)*len(va)
        if "vertices" in data:
            vertices = data["vertices"]
            size = vertices["b_ov"].shape[0]
        else:
            vertices = {k: data[k] for k in ("matrix", "left_r", "right")}
            size = transitions
        response_bytes = pole_workspace_bytes(
            mo_energy.size, len(orbs), transitions, size, mo_energy.dtype)
        if "matrix" in vertices and plan.screening_config.method == "direct":
            # Extra realified dense cotangent of the transition operator.
            response_bytes += 4*transitions**2*mo_energy.dtype.itemsize
        if continuation_steps:
            response_bytes += 6 * mo_energy.nbytes
        workspace_bytes(plan.max_memory,
                        resident_bytes=plan.resident_bytes + plan.working_bytes + response_bytes,
                        device=array_device(mo_energy))

        def inverse(energy, strength=1., width=eta):
            return make_pole_inverse(
                energy, vertices, targets=orbs, green=gi, occupied=oi, virtual=va,
                nocc=nocc, eta=width, plan=plan,
                fixed_screen=None if update_w else mo_energy, strength=strength)

    result = _evgw_loop(
        _run_g0w0_numerics,
        mo_energy,
        response_preconditioner=inverse if response_preconditioner else None,
        continuation_steps=continuation_steps, continuation_method=continuation_method,
        continuation_inverse=inverse, continuation_eta=continuation_eta, ev_solver=ev_solver,
        drpa_rank=drpa_rank,
        response_bytes=response_bytes, reuse_inverse=response_preconditioner,
        residual_driver=_run_g0w0_residual,
        _on_iteration=_on_iteration,
        _progress=_progress,
        _tracking_trial=_tracking_trial and iw_time_grid is None,
        mo_energy=mo_energy,
        mo_coeff=mo_coeff,
        nocc=int(nocc),
        df_factors=df_factors,
        fock_matrix=fock_matrix,
        hcore_matrix=hcore_matrix,
        density_matrix=density_matrix,
        nw=int(nw),
        eta=float(eta),
        orbs=orbs,
        diff_mode=diff_mode,
        max_iter=int(max_iter),
        tol=float(tol),
        damping=float(damping),
        diis_space=diis_space,
        initial_guess=initial_guess,
        differentiation=differentiation,
        screening_energy=None if update_w else mo_energy,
        _preparation=data, eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis,
        max_memory=max_memory, reserved_bytes=reserved_bytes,
        screening_config=screening_config, retarded_config=retarded_config,
        iw_time_grid=iw_time_grid, v_mf_matrix=v_mf_matrix,
        g_orbitals=gi,
        screening_occupied=oi,
        screening_virtual=va,
    )

    used = None
    if isinstance(drpa_rank, tuple):
        used = jnp.where(result.qp_computed_mask, result.ev_iterations.rank_used, -1)
    return replace(result, method="evgw" if update_w else "evgw0",
                   drpa_rank=drpa_rank, drpa_used=used)


def evgw_cd_unrestricted(
    *,
    mo_energy: tuple[Array, Array],
    mo_coeff: tuple[Array, Array],
    nocc: tuple[int, int],
    df_factors: Array | None = None,
    eri=None, eri_pair_matrix=None, direct_basis=None,
    fock_matrix: tuple[Array, Array] | None = None,
    hcore_matrix: Array | None = None,
    density_matrix: tuple[Array, Array] | None = None,
    nw: int = 100,
    eta: float = 1e-3,
    orbs: Sequence[int] | None = None,
    diff_mode: str = "implicit",
    max_iter: int = 20,
    tol: float = 1e-6,
    damping: float = 0.0,
    diis_space: int = 0,
    initial_guess=None,
    differentiation: SCFDifferentiationConfig | None = None,
    update_w: bool = True,
    ev_solver: str = "standard",
    broadening: str = "cd",
    response_preconditioner: bool = False,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
    reserved_bytes: int = 0,
    v_mf_matrix=None,
    retarded_config=None,
    _preparation=None,
    _on_iteration=None,
    _progress=None,
    _tracking_trial=False,
) -> GWResult:
    """Spin-unrestricted evGW; ``update_w=False`` keeps the initial W spectra.

    ``differentiation`` enables coupled alpha/beta outer implicit response,
    including the initial-spectrum dependence of W0. The fixed orbital
    vertices and, for evGW0, static and imaginary-axis W0 are shared across
    iterations. Real-axis residues follow the current poles.
    ``broadening="spectral"`` uses the same single-width pole convention
    as the restricted driver. The default is "cd".
    ``diis_space>0`` uses the same shared DIIS/implicit contract as the
    restricted driver, packing both spin spectra into one coupled residual.
    ``ev_solver="adaptive"`` uses one spin-summed spectrum and separate
    Green levels. It accepts RI or four-center inputs and can reuse the
    stopped inverse for implicit response with ``response_preconditioner=True``.
    ``initial_guess`` is an optional real (2,nmo) full numerical pole spectrum;
    the original MF base and unrequested levels are unchanged.
    """
    require_real(mo_energy, mo_coeff, df_factors, fock_matrix, hcore_matrix, density_matrix, v_mf_matrix)
    retarded_config = _width_layout(broadening, eta, retarded_config)
    _validate_solver(ev_solver, update_w, eta, diis_space, _progress, differentiation,
                     response_preconditioner)
    if response_preconditioner and ev_solver != "adaptive":
        raise ValueError("Unrestricted response_preconditioner requires adaptive evGW")
    inputs = _prepare_unrestricted(
        mo_energy=mo_energy, mo_coeff=mo_coeff, nocc=nocc, df_factors=df_factors,
        fock_matrix=fock_matrix, hcore_matrix=hcore_matrix, density_matrix=density_matrix,
        nw=int(nw), orbs=orbs, max_memory=max_memory, reserved_bytes=reserved_bytes,
        v_mf_matrix=v_mf_matrix, retarded_config=retarded_config, _preparation=_preparation,
        eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis)
    if broadening == "spectral":
        inputs["_preparation"] = _spectral_preparation(inputs["_preparation"], nw, eta)
    e0 = jnp.stack(inputs["mo_energy"])
    if not update_w:
        require_occupation_gap(e0, inputs["nocc"], "evGW0")
        preparation = inputs["_preparation"]
        if "matrix" in preparation:
            from ._spin_conventional import transition_gaps
            from .conventional import screened
            gap = transition_gaps(inputs["mo_energy"], inputs["nocc"])
            projected = screened(preparation, gap, jnp.concatenate((jnp.zeros(1), preparation["grid"][0])))
        else:
            projected = _screen_unrestricted(preparation, inputs["mo_energy"])
        inputs["_preparation"] = dict(preparation, projected=projected)
        plan = preparation["plan"]
        if plan is not None and plan.ri_panel_size and "vertices" in preparation:
            from ._ri_panel import prepare_ri_panel
            channels = tuple((e, v["b_ov"], 1.) for e, v in zip(
                inputs["mo_energy"], preparation["vertices"]))
            inputs["_preparation"]["fixed_ri"] = prepare_ri_panel(channels, 0. if plan.spectral_width else eta)

    result = _evgw_loop(
        _run_ugw_numerics,
        e0,
        residual_driver=_run_ugw_residual, ev_solver=ev_solver,
        reuse_inverse=response_preconditioner,
        response_bytes=e0.size**2*e0.dtype.itemsize if response_preconditioner else 0,
        _on_iteration=_on_iteration,
        _progress=_progress,
        _tracking_trial=_tracking_trial,
        **inputs,
        eta=float(eta),
        diff_mode=diff_mode,
        max_iter=int(max_iter),
        tol=float(tol),
        damping=float(damping),
        diis_space=diis_space,
        initial_guess=initial_guess,
        differentiation=differentiation,
        screening_energy=None if update_w else inputs["mo_energy"],
    )

    return replace(result, method="evgw" if update_w else "evgw0")


# Facades and external-parameter tracking share the same executables.
_compiled_ev = jax.jit(evgw_cd_restricted, static_argnames=(
    *_EV_STATIC, "g_orbitals", "screening_occupied", "screening_virtual",
    "screening_config", "drpa_rank", "continuation_steps", "continuation_method",
    "continuation_eta",
))
_compiled_uev = jax.jit(evgw_cd_unrestricted, static_argnames=_EV_STATIC)


__all__ = ["evgw_cd_restricted", "evgw_cd_unrestricted"]
