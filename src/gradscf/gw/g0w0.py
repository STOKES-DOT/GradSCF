"""G0W0 drivers (molecular, restricted and unrestricted) with CD self-energy.

Assembles the quasiparticle correction on top of a converged mean-field
(HF or DFT) calculation:

1. Low-rank factors are transformed to the MO basis,
   ``B_Q[m,n] = sum_pq B_Q[p,q] C[p,m] C[q,n]``.
2. The screened interaction ``W_mn(iw)`` is evaluated on the imaginary
   quadrature grid (RPA response summed over spin channels).
3. For each requested orbital the Dyson/QP equation

       w - e_p - [ Re Sigma_p(w) + v^x_pp - v^mf_pp ] = 0

   is solved as a nonlinear root with the contour-deformation self-energy
   (:mod:`gradscf.gw.self_energy`), where ``v^x`` is the exact-exchange
   potential and ``v^mf`` the mean-field potential minus Coulomb
   (v_xc for DFT, -K for HF).

The orbitals not requested keep their mean-field energies in the output
(by design; PySCF zero-fills them, which is a foot-gun).

References
----------
- L. Hedin, Phys. Rev. 139, A796 (1965). DOI:10.1103/PhysRev.139.A796
- M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986).
  DOI:10.1103/PhysRevB.34.5390
- X. Ren et al., New J. Phys. 14, 053020 (2012).
  DOI:10.1088/1367-2630/14/5/053020 (RI-G0W0)
- T. Zhu and G. K.-L. Chan, J. Chem. Theory Comput. 14, 4856 (2018)
  (contour-deformation G0W0, PySCF ``gw_cd`` convention).
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from collections.abc import Sequence
from math import isfinite
from numbers import Integral

import jax
import jax.numpy as jnp
from jax.lax import Precision
from jaxtyping import Array

from gradscf.integrals.molecular.jk import build_j_from_df, build_jk_from_df
from .freq import scaled_legendre_grid
from .polarizability import rho_response_iw
from .qp import (
    QPCandidates, QPScan, SecularPath, _cd_point, _df_dw_batch, qp_residual_batch, sigma_cd_batch,
    resolve_qp_method, solve_qp_batch, validate_qp_selection,
)
from .screened import screened_w_imag_axis
from .self_energy import _response_solve_one
from . import _wac
from .poles import (
    rpa_resolvent,
    screened_w_imag_resolvent,
)
from .types import GWResult
from ._graphical import GraphicalRoots, diagnostic_bytes, grid_options, grid_workspace
from .._memory import DEFAULT_MAX_MEMORY_MB, array_storage_bytes


def _graphical_batch(solver, coefficients, screening_config):
    """Use the device planner for dense GPU residue solves on the default path."""
    from .._memory import array_device
    from ._retarded import RetardedBatch

    if solver == "graphical" and screening_config is None:
        device = array_device(coefficients)
        if getattr(device, "platform", None) == "gpu":
            # A short G spectrum leaves much of a wide batch padded as
            # Newton lanes converge. Bound the width before memory planning.
            nmo = int(coefficients.shape[-1])
            return RetardedBatch(1 << min(5, max(0, nmo.bit_length()-1)))
    return None


def _validate_qp_controls(qp_solver, qp_policy, qp_scan, *, eta, method="g0w0",
                          linearized=False, evaluate_only=False, qp_initial=None):
    """Resolve a solver only for a nonlinear molecular G0W0 calculation."""
    validate_qp_selection(qp_policy, qp_scan)
    if method != "g0w0" or linearized or evaluate_only:
        if qp_solver is None and qp_policy == "nearest_on_shell" and qp_scan is None:
            return None
        if method != "g0w0":
            raise ValueError("qp_solver, qp_policy and qp_scan apply to G0W0, not outer iterations")
        raise ValueError("qp_solver, qp_policy and qp_scan require a nonlinear QP solve")

    solver = resolve_qp_method(qp_solver, qp_initial)
    if solver == "graphical":
        grid_options(qp_scan)
        # A traced width is checked by the grid validity mask on device.
        if (eta is None or jnp.ndim(eta) or jnp.iscomplexobj(eta)
                or (not isinstance(eta, jax.core.Tracer) and not 0 < float(eta) < float("inf"))):
            raise ValueError("graphical requires finite positive real eta")
    elif (solver == "secular" or isinstance(solver, SecularPath)) and qp_scan is not None:
        raise ValueError("secular selects its own anchor and cannot use qp_scan")
    if qp_initial is not None and solver != "newton":
        raise ValueError("Only newton accepts qp_initial for local continuation")
    return solver


def _validate_drpa_rank(rank, *, solver, selected, inputs=(), real_axis=None):
    """A static rank is meaningful only for the selected real RI predictor."""
    if rank is None:
        return
    ranks = rank if isinstance(rank, tuple) else (rank,)
    if (isinstance(rank, tuple) and len(rank) < 2
            or any(isinstance(r, bool) or not isinstance(r, Integral) or r < 1 for r in ranks)
            or any(a >= b for a, b in zip(ranks, ranks[1:]))):
        raise ValueError("drpa_rank must be a positive static integer or an increasing tuple of ranks")
    if solver not in ("graphical", "adaptive"):
        raise ValueError("drpa_rank requires graphical G0W0 or restricted adaptive evGW/evGW0")
    if not selected or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(inputs)):
        raise ValueError("drpa_rank requires real selected RI without full or resolvent screening")
    if getattr(real_axis, "method", None) == "gmres":
        raise ValueError("drpa_rank requires direct real-axis screening")


def _prediction_rank(rank, transitions):
    """Normalize the requested bound and disclose the branch-selection risk."""
    if isinstance(rank, tuple):
        if rank[-1] > transitions:
            raise ValueError("drpa_rank sequence exceeds the transition count")
        return tuple(map(int, rank))
    if rank is None or rank >= transitions:
        return None
    import warnings

    warnings.warn(
        f"Experimental dRPA prediction ({rank} of {transitions} modes). A converged CD "
        "residual does not guarantee the same quasiparticle branch as the full spectrum. "
        "Check rank convergence before using energies or gradients.",
        RuntimeWarning, stacklevel=3)
    return int(rank)


def _candidate_spectrum(candidates: QPCandidates, orbs, nmo: int) -> QPCandidates:
    """Restore original MO indices for the stopped, per-trial diagnostics."""
    if len(orbs) == nmo and all(i == orbital for i, orbital in enumerate(orbs)):
        return candidates
    indices = jnp.asarray(orbs)

    def expand(values):
        if values.dtype == jnp.bool_:
            fill = False
        elif jnp.issubdtype(values.dtype, jnp.integer):
            fill = -1
        else:
            fill = jnp.nan
        out = jnp.full((nmo, *values.shape[1:]), fill, dtype=values.dtype)
        return out.at[indices].set(values)

    return jax.tree.map(expand, candidates)


def _requested_orbitals(orbs, nmo):
    indices = tuple(range(nmo)) if orbs is None else tuple(orbs)
    if (
        not indices
        or any(
            not isinstance(p, Integral) or isinstance(p, bool) or not 0 <= p < nmo
            for p in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("orbs must contain distinct in-range integer orbital indices")
    return tuple(map(int, indices))


def _window_indices(indices, allowed, name):
    """Static original-MO indices; an empty correlation window is allowed."""
    allowed = tuple(allowed)
    selected = allowed if indices is None else tuple(indices)
    if any(not isinstance(i, Integral) or isinstance(i, bool) or i not in allowed
           for i in selected) or len(set(selected)) != len(selected):
        raise ValueError(f"{name} must contain distinct indices in {allowed}")
    return tuple(map(int, selected))


def _mo_factors(df_factors: Array, mo_coeff: Array, *, max_memory=DEFAULT_MAX_MEMORY_MB) -> Array:
    """Transform low-rank factors to the MO basis: B_Q[m,n] (naux,nmo,nmo)."""
    df_factors = jnp.asarray(df_factors)
    if df_factors.ndim == 2:
        from ..ao2mo.df import transform_df_factors
        return transform_df_factors(df_factors, mo_coeff, mo_coeff, max_memory=max_memory)
    return jnp.einsum(
        "Qpq,pm,qn->Qmn",
        jnp.asarray(df_factors),
        jnp.asarray(mo_coeff),
        jnp.asarray(mo_coeff),
        precision=Precision.HIGHEST,
    )


def build_screened_w_restricted(
    *, mo_energy, mo_coeff, nocc, df_factors, nw, eta,
    screening_occupied=None, screening_virtual=None,
):
    """Build dynamic and static W once for a fixed restricted spectrum."""
    energy = jnp.asarray(mo_energy, dtype=jnp.float64)
    coeff = jnp.asarray(mo_coeff, dtype=jnp.float64)
    factors = _mo_factors(df_factors, coeff)
    nmo = energy.shape[0]
    oi = _window_indices(screening_occupied, range(nocc), "screening_occupied")
    va = _window_indices(screening_virtual, range(nocc, nmo), "screening_virtual")
    oi_array = jnp.asarray(oi, dtype=jnp.int32)
    va_array = jnp.asarray(va, dtype=jnp.int32)
    b_ov = factors[:, oi_array[:, None], va_array[None, :]]
    pairs = (energy[oi_array], energy[va_array])
    freqs, _ = scaled_legendre_grid(nw)

    resolvent_data = rpa_resolvent(jnp.concatenate(pairs), b_ov, factors, eta=eta)
    return {
        "wmn": screened_w_imag_resolvent(resolvent_data, freqs),
        "wmn_static": screened_w_imag_resolvent(resolvent_data, jnp.zeros(1))[0],
        "resolvent_data": resolvent_data,
    }


def _exchange_mo(b_mn: Array, nocc: int) -> Array:
    """Exact-exchange potential in the MO basis: v^x[n,m] = -sum_i B[n,i] B[i,m]."""
    return -jnp.einsum(
        "Qni,Qim->nm", b_mn[:, :, :nocc], b_mn[:, :nocc, :], precision=Precision.HIGHEST
    )


def _qp_loop(
    *,
    mo_energy: Array,
    b_mn: Array,
    channels: tuple[tuple[Array, Array, float], ...],
    wmn: Array,
    freqs: Array,
    wts: Array,
    ef: Array,
    eta: float,
    delta_v: Array,
    nocc: int,
    orbs: Sequence[int],
    diff_mode: str,
    qp_solver: str | SecularPath | None = None,
    qp_policy: str = "nearest_on_shell",
    qp_scan: QPScan | None = None,
    conjugate: bool = False,
    del00: Array | None = None,
    delP0: Array | None = None,
    q0: dict | None = None,
    e_mf: Array | None = None,
    linearized: bool = False,
    evaluate_only: bool = False,
    g_orbitals=None,
    return_weight=False,
    return_diagnostics=False,
    wmn_static=None,
    del_w_static=None,
    resolvent_data=None,
    qp_initial=None,
    qp_tol=1e-6,
    prepared=None,
    execution_plan=None,
    spin_frame=None,
    fixed_ri=None, ri_inverse=None,
    wac=None, wac_frame=None, prediction=None,
    drpa_rank=None,
    transition=None,
    max_memory=DEFAULT_MAX_MEMORY_MB,
) -> tuple[Array, ...]:
    """Solve the QP equation for every orbital in ``orbs`` (one spin channel).

    Roots share nonlinear batch control; screening actions use the execution
    plan's bounded scheduling. ``mo_energy`` is the pole
    spectrum inside G0/W; ``e_mf`` is the base of the QP equation
    (defaults to ``mo_energy``; the two differ under evGW iterations).
    """
    mo_energy = jnp.asarray(mo_energy)
    if linearized and evaluate_only:
        raise ValueError("linearized and evaluate_only are mutually exclusive.")
    e_mf = mo_energy if e_mf is None else jnp.asarray(e_mf)
    orbs = [int(p) for p in orbs]
    shared = {
        "mo_energy": mo_energy,
        "channels": channels,
        "ef": ef,
        "eta": jnp.asarray(eta, dtype=jnp.float64),
        "freqs": freqs,
        "wts": wts,
        "conjugate": conjugate,
    }
    if transition is not None:
        shared["transition"] = transition
    if execution_plan is not None:
        if spin_frame is None and qp_solver == "graphical" and len(orbs) < e_mf.size:
            # The packed search and its restored MO-order output can coexist.
            extra = diagnostic_bytes(e_mf.size, grid_options(qp_scan)[2])
            execution_plan = replace(execution_plan, resident_bytes=execution_plan.resident_bytes+extra)
        shared["execution_plan"] = execution_plan
    if q0 is not None:
        shared["q0"] = q0
    if del_w_static is not None:
        shared["del_w_static"] = jnp.asarray(del_w_static)
    if resolvent_data is not None:
        shared["resolvent_data"] = resolvent_data
    stacked = prepared if prepared is not None else {
        "wmn_p": wmn[:, :, jnp.asarray(orbs)].transpose(2, 0, 1),  # (norb, nw, nmo)
        "b_pm": b_mn[:, jnp.asarray(orbs), :].transpose(1, 0, 2),  # (norb, naux, nmo)
        "b_mp": b_mn[:, :, jnp.asarray(orbs)].transpose(2, 0, 1),  # (norb, naux, nmo)
        "p_index": jnp.asarray(orbs),
    }
    if wmn_static is not None and prepared is None:
        stacked["wmn_static"] = wmn_static[:, jnp.asarray(orbs)].T
        shared["occupation_sign"] = jnp.where(jnp.arange(mo_energy.size) < nocc, -1., 1.)
    if conjugate:
        # Periodic factors are ordered (intermediate m, external p).
        # The two vertices must be the same pair, contracted as b^dagger W b.
        stacked["b_pm"] = stacked["b_mp"]
    if del00 is not None:
        stacked["del_w"] = del00[None, :] + delP0[jnp.asarray(orbs)]  # (norb, nw)
    if g_orbitals is not None:
        gi = jnp.asarray(g_orbitals, dtype=jnp.int32)
        shared["mo_energy"] = mo_energy[gi]
        shared["g_indices"] = gi
        if wmn_static is not None:
            shared["occupation_sign"] = shared["occupation_sign"][gi]
        if prepared is None:
            for key in ("wmn_p", "b_pm", "b_mp") + (("wmn_static",) if wmn_static is not None else ()):
                stacked[key] = stacked[key][..., gi]
    if prepared is not None and "wmn_static" in prepared:
        signs = jnp.where(jnp.arange(mo_energy.size) < nocc, -1., 1.)
        shared["occupation_sign"] = signs if g_orbitals is None else signs[gi]
    indices = jnp.asarray(orbs)
    e_base, dv = e_mf[indices], delta_v[indices]
    if spin_frame is not None:
        # The joint charge response has already planned both spin lanes.
        # A budget miss keeps both on the original CD path.
        shared.update(spin_frame)
    elif (execution_plan is not None
            and (qp_solver == "graphical" or execution_plan.ri_panel_size or execution_plan.spectral_frame)
            and (execution_plan.retarded_batch_size or execution_plan.real_axis_config is None
                 or getattr(execution_plan.real_axis_config, "method", None) == "direct")
            and resolvent_data is None and "wmn_static" in stacked and not conjugate and q0 is None):
        from ._shifted_cd import prepare_cd
        targets = None
        if isinstance(drpa_rank, tuple):
            targets = ((shared["mo_energy"], shared["occupation_sign"], e_base, e_base+dv),)
        shared, stacked = prepare_cd(shared, stacked, qp_scan,
                                     graphical=qp_solver == "graphical", fixed=fixed_ri, ri_inverse=ri_inverse,
                                     drpa_rank=drpa_rank, targets=targets)
    elif drpa_rank is not None:
        raise ValueError("drpa_rank requires direct real-axis screening")
    if wac_frame is not None:
        shared["wac"] = wac
        # The graphical retry loop slices target rows, never the G bath.
        stacked = dict(stacked, wac=wac_frame._replace(
            upper=jnp.broadcast_to(wac_frame.upper, (len(orbs), 1))))
    occupied = jnp.asarray([p < nocc for p in orbs])
    omega0 = mo_energy[indices]
    rank_used = None
    if "rank_grids" in shared:
        (grid, rank_used, checked), = shared.pop("rank_grids")
        shared["checked_grid"] = grid
        # The key is static under JIT. A projected-only sequence must never
        # trace a transition-square eigensolve, even inside a conditional.
        transitions = sum(b.shape[1]*b.shape[2] for _, b, _ in channels)
        can_rescue = len(drpa_rank) > 2 and drpa_rank[-1] == transitions
        shared["rescue_peak" if can_rescue else "checked_peak"] = checked
    if evaluate_only:
        roots = omega0
    elif linearized:
        # Linearize the Dyson equation at fixed G/W and active residue set:
        #   e_qp = w0 + Z [e_mf + Re Sigma(w0) + delta_v - w0]
        #   Z = 1/(1 - dSigma/dw)
        # evaluated at the current pole energies w0 = mo_energy[p].
        sig0, slope0 = _cd_point(omega0, shared, stacked)
        zfac = 1.0 / slope0
        roots = omega0 + zfac * (e_base + jnp.real(sig0) + dv - omega0)
    else:
        roots, done, diagnostics = solve_qp_batch(
            e_base, dv,
            shared,
            stacked,
            occupied=occupied,
            diff_mode=diff_mode,
            method=qp_solver,
            policy=qp_policy,
            root_scan=qp_scan,
            tol=qp_tol, max_memory=max_memory,
            initial_guess=None if qp_initial is None else jnp.asarray(qp_initial)[jnp.asarray(orbs)],
            prediction=prediction, return_diagnostics=True,
        )

    # Compute the same observables and status eagerly and under transforms.
    # In particular, sigma_qp is evaluated at the returned QP energies,
    # including when a linearized update moves away from its expansion point.
    on_shell = stacked
    if (evaluate_only and prepared is not None
            and execution_plan is not None and execution_plan.shared_own_poles
            and not conjugate and q0 is None and "wmn_static" in stacked
            and g_orbitals is not None and tuple(orbs) == tuple(g_orbitals)):
        # Only these frequencies are identically zero as the G spectrum
        # moves. Partial derivatives w.r.t. external omega below must still
        # use the original independent probes, including the finite eta.
        left = jnp.diagonal(stacked["b_pm"], axis1=0, axis2=2)
        right = jnp.diagonal(stacked["b_mp"], axis1=0, axis2=2)
        width = shared["eta"]
        spectral = execution_plan.spectral_width
        action = _response_solve_one(1j*width if spectral else 0., channels,
            0. if spectral else width, right.shape[0], jnp.complex128, False, right=right,
            config=execution_plan.real_axis_config)
        on_shell = dict(stacked, own_projection=jnp.sum(left * action, axis=0))
    nonlinear = not linearized and not evaluate_only
    if nonlinear:
        point = diagnostics.cd_point
        sig_roots = point[0] if point is not None else sigma_cd_batch(roots, shared, stacked)
    elif on_shell is stacked:
        sig_roots, slope = _cd_point(roots, shared, stacked)
    else:
        sig_roots = sigma_cd_batch(roots, shared, on_shell)
        slope = _df_dw_batch(roots, e_base, dv, shared, stacked)
    residual = roots - e_base - jnp.real(sig_roots) - dv
    if not nonlinear:
        done = jnp.isfinite(roots) & (jnp.abs(residual) < qp_tol)
        done &= jnp.isfinite(slope) & (slope > 1e-10)
        if linearized:
            done = done & jnp.isfinite(zfac)
    done &= jnp.isfinite(sig_roots)
    qp_energy = e_mf.copy()
    sigma_qp = jnp.zeros_like(qp_energy, dtype=jnp.complex128)
    converged_mask = jnp.ones_like(qp_energy, dtype=bool)
    qp_energy = qp_energy.at[jnp.asarray(orbs)].set(roots)
    sigma_qp = sigma_qp.at[jnp.asarray(orbs)].set(sig_roots)
    converged_mask = converged_mask.at[jnp.asarray(orbs)].set(done)
    qp_residual = jnp.zeros_like(qp_energy).at[jnp.asarray(orbs)].set(residual)
    result = (qp_energy, sigma_qp, converged_mask, jnp.all(done), qp_residual)
    if not return_weight and not return_diagnostics:
        return result
    if nonlinear:
        local_weight = diagnostics.weight
    else:
        valid_slope = jnp.isfinite(slope) & (jnp.abs(slope) > 1e-10)
        local_weight = jnp.where(valid_slope, 1/jnp.where(slope != 0, slope, 1.), jnp.nan)
    weights = jnp.full_like(qp_energy, jnp.nan).at[jnp.asarray(orbs)].set(local_weight)
    if not return_diagnostics:
        return (*result, weights)
    if nonlinear:
        local_on_shell, linear = diagnostics.on_shell, diagnostics.linearized
    else:
        equation = lambda w: qp_residual_batch(w, e_base, dv, shared, stacked)
        f0, slope0 = jax.jvp(equation, (e_base,), (jnp.ones_like(e_base),))
        local_on_shell = e_base-f0
        linear = jnp.where(jnp.isfinite(slope0) & (jnp.abs(slope0) > 1e-10),
                          e_base-f0/jnp.where(slope0 != 0, slope0, 1.), jnp.nan)
    on_shell = jnp.full_like(qp_energy, jnp.nan).at[jnp.asarray(orbs)].set(local_on_shell)
    linear = jnp.full_like(qp_energy, jnp.nan).at[jnp.asarray(orbs)].set(linear)
    count = jnp.zeros_like(qp_energy, dtype=jnp.int32)
    branch = jnp.zeros_like(qp_energy, dtype=bool)
    if nonlinear:
        count = count.at[jnp.asarray(orbs)].set(diagnostics.candidate_count)
        branch = branch.at[jnp.asarray(orbs)].set(diagnostics.branch_valid)
    else:
        branch = branch.at[jnp.asarray(orbs)].set(jnp.isfinite(slope) & (slope > 1e-10))
    details = dict(qp_on_shell=on_shell, qp_linearized=linear,
                   qp_candidate_count=count, qp_branch_valid=branch)
    # Gamma-point drivers use the same loop with conjugate vertices and
    # stack scalar diagnostics directly. Trial records are molecular only.
    if rank_used is not None:
        if diagnostics.drpa_retried is not None:
            rank_used = jnp.where(diagnostics.drpa_retried, transitions, rank_used)
        details["drpa_used"] = _candidate_spectrum(rank_used, orbs, e_mf.size)
    if nonlinear and not conjugate:
        details["qp_candidates"] = _candidate_spectrum(diagnostics.candidates, orbs, e_mf.size)
        if diagnostics.anchor is not None:
            key = "qp_graphical" if isinstance(diagnostics.anchor, GraphicalRoots) else "qp_anchor"
            details[key] = _candidate_spectrum(diagnostics.anchor, orbs, e_mf.size)
    return (*result, weights, details)


# Keep validated host inputs and memory planning outside this reusable
# numerical stage. The orbital lists have already been normalized to tuples.
_run_selected_qp_loop = jax.jit(
    _qp_loop,
    static_argnames=(
        "nocc", "orbs", "diff_mode", "qp_solver", "qp_policy", "qp_scan", "conjugate",
        "linearized", "evaluate_only", "g_orbitals", "return_weight", "return_diagnostics", "qp_tol",
        "max_memory", "drpa_rank", "wac",
    ),
)


def g0w0_cd_restricted(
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
    qp_solver: str | SecularPath | None = None,
    qp_policy: str = "nearest_on_shell",
    qp_scan: QPScan | None = None,
    wac: _wac.WAC | None = None,
    drpa_rank: int | tuple[int, ...] | None = None,
    mo_energy_poles: Array | None = None,
    linearized: bool = False,
    evaluate_only: bool = False,
    screening_energy: Array | None = None,
    g_orbitals: Sequence[int] | None = None,
    screening_occupied: Sequence[int] | None = None,
    screening_virtual: Sequence[int] | None = None,
    wmn_fixed: Array | None = None,
    wmn_static_fixed: Array | None = None,
    resolvent_expansion: bool = False,
    resolvent_data_fixed: dict | None = None,
    qp_initial: Array | None = None,
    qp_tol: float = 1e-6,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
    screening_config=None,
    retarded_config=None,
    iw_time_grid=None,
    v_mf_matrix=None,
    reserved_bytes: int = 0,
    _preparation=None,
    eri=None,
    eri_pair_matrix=None,
    direct_basis=None,
) -> GWResult:
    """Spin-restricted G0W0 with contour deformation.

    Parameters
    ----------
    mo_energy, mo_coeff:
        Mean-field orbital energies ``(nmo,)`` and coefficients
        ``(nao, nmo)``.  ``mo_energy`` is the base of the QP equation.
    mo_energy_poles:
        Optional separate pole spectrum for G0 and W (evGW iterations
        pass the current QP spectrum here while ``mo_energy`` stays at the
        mean-field values).
    nocc:
        Number of doubly occupied orbitals.
    df_factors:
        Metric-whitened Coulomb factors in dense ``(naux, nao, nao)`` or
        real symmetric lower-triangular ``(naux, nao*(nao+1)//2)`` storage
        in NumPy tril_indices order.
    eri, eri_pair_matrix, direct_basis:
        Alternative real four-center sources (full, packed, or native selected
        AO2MO). Supply exactly one source when df_factors is omitted. This
        conventional path does not build auxiliary or AO-pair spectral factors.
        It retains the full OV Coulomb cache within max_memory; native direct
        coordinates and JAX orbital/projection derivatives stay live. Native
        primitive-parameter derivative limits belong to the integral supplier.
    fock_matrix, hcore_matrix, density_matrix:
        Converged mean-field quantities (AO basis).  The mean-field
        potential is reconstructed as ``v^mf = F - h - J[D]`` which equals
        ``v_xc`` for DFT and ``-K`` for HF starting points.
    nw, eta:
        Imaginary-grid size and real-frequency W broadening. Static Wc(0)
        subtraction treats the imaginary Green denominator in its zero-eta
        limit, including the contour boundary at an intermediate G pole.
    orbs:
        Orbital indices for the self-energy correction; default all.
    diff_mode:
        ``"implicit"`` or ``"unrolled"``; see
        :func:`gradscf.gw.qp.solve_qp_orbital`.
    screening_energy:
        Independent spectrum in W. Defaults to the G pole spectrum; fixing it
        to mean-field energies implements W0 during evGW0 iterations.
    g_orbitals, screening_occupied, screening_virtual:
        Independent static windows in original MO numbering, defaulting to all
        valid orbitals. They restrict correlation sums, never mean-field J/K.
        Empty windows give zero correlation self-energy. The target ``orbs``
        window is independent. Selected direct screening prepares required
        vertices; full/cached RPA references keep full MO-pair data under
        their separate budget preflight.
    qp_solver:
        The default graphical solver ranks finite-width crossings and
        corrects the selected root in CD. It requires positive eta. A supplied
        qp_initial requests local Newton continuation. Explicit choices are
        graphical, newton, secular and SecularPath.
    drpa_rank:
        Positive rank or increasing tuple of ranks for real RI prediction.
        A tuple checks adjacent ranks and refines uncertain rows. Only an
        explicit final transition count permits a full-spectrum rescue.
        Omit for full screening. Branch agreement is a numerical check.
    qp_policy:
        Newton ranks converged candidates by distance to the on-shell energy
        ("nearest_on_shell", default) or by local Z ("largest_weight").
        Only tested roots enter the ranking. An explicit continuation
        target in ``qp_initial`` takes precedence.
    qp_scan:
        Optional ``QPScan`` to override the graphical grid or request an
        additional Newton search. Like ``qp_policy``, this is static under JIT.
    qp_initial:
        Optional real ``(nmo,)`` initial QP energies for a nonlinear solve.
        Selected entries seed the requested roots without altering G/W or the
        mean-field base. Implicit derivatives follow the selected root and do
        not differentiate this numerical seed. This is not a main-peak selector.
    qp_tol:
        Positive absolute root step/residual tolerance (Hartree). The default
        preserves the historical forward precision. Small displacement or
        spectral-residue derivatives can require a tighter converged root.
    linearized:
        Take one Newton update about the pole energies, with G/W fixed.
        The frequency derivative holds the active residue set fixed; this
        update is not an outer self-consistency solver.
    evaluate_only:
        Evaluate self-energy and Dyson residual at the supplied pole
        spectrum without solving or updating QP energies. Used by evGW;
        mutually exclusive with ``linearized``.
    max_memory:
        Known working arrays in decimal MB (shared default 60000), excluding
        arbitrary outer AD/model/compiler work. Selected outputs must fit.
    screening_config:
        Optional shared GMRES configuration. Omit for dense screening;
        explicit direct or cached-RPA combinations are rejected clearly.
    retarded_config:
        Optional matrix-free GMRES or RetardedBatch for dense panels of
        real-axis residues. The imaginary solver is configured independently.
    iw_time_grid:
        Optional fixed positive-frequency imaginary-time fit for the direct
        molecular RI path. The static and retarded CD conventions remain live.
    v_mf_matrix:
        Optional actual SCF F-h-J in AO form when GW uses another fit.
    reserved_bytes:
        Known caller-owned arrays outside this numerical argument payload.

    Returns
    -------
    :class:`gradscf.gw.types.GWResult`
    """
    _wac.check(wac, eta)
    if wac is not None and (resolvent_expansion or isinstance(qp_solver, SecularPath)):
        raise ValueError("CD-WAC requires direct CD at a fixed width")
    qp_solver = _validate_qp_controls(qp_solver, qp_policy, qp_scan, eta=eta,
                                      linearized=linearized, evaluate_only=evaluate_only,
                                      qp_initial=qp_initial)
    if not isfinite(qp_tol) or qp_tol <= 0:
        raise ValueError("qp_tol must be positive and finite")
    if qp_initial is not None:
        qp_initial = jnp.asarray(qp_initial)
        if qp_initial.shape != jnp.shape(mo_energy) or jnp.iscomplexobj(qp_initial):
            raise ValueError("qp_initial must be a real (nmo,) spectrum")
        if linearized or evaluate_only:
            raise ValueError("qp_initial requires a nonlinear QP solve")
    streamed = df_factors is None and _preparation is not None and "vertices" in _preparation
    full_screening = (resolvent_expansion or resolvent_data_fixed is not None
                      or wmn_fixed is not None or wmn_static_fixed is not None)
    _validate_drpa_rank(drpa_rank, solver=qp_solver,
                        selected=(df_factors is not None or streamed) and not full_screening,
                        real_axis=retarded_config if retarded_config is not None else screening_config,
                        inputs=(mo_coeff, mo_energy, df_factors, mo_energy_poles, screening_energy,
                                fock_matrix, hcore_matrix, density_matrix, v_mf_matrix))
    if df_factors is None and not streamed:
        if iw_time_grid is not None:
            raise NotImplementedError("Imaginary-time screening requires selected molecular RI vertices")
        if full_screening:
            raise NotImplementedError("Conventional four-center GW does not accept factor-based cached/resolvent screening")
        from .conventional import g0w0_conventional
        return g0w0_conventional(mo_energy=mo_energy, mo_coeff=mo_coeff, nocc=nocc,
            eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis,
            fock_matrix=fock_matrix, hcore_matrix=hcore_matrix, density_matrix=density_matrix,
            nw=nw, eta=eta, orbs=orbs, diff_mode=diff_mode, qp_solver=qp_solver,
            qp_policy=qp_policy, qp_scan=qp_scan,
            mo_energy_poles=mo_energy_poles, screening_energy=screening_energy,
            g_orbitals=g_orbitals, screening_occupied=screening_occupied,
            screening_virtual=screening_virtual, linearized=linearized,
            evaluate_only=evaluate_only, qp_initial=qp_initial, qp_tol=qp_tol,
            max_memory=max_memory, reserved_bytes=reserved_bytes,
            screening_config=screening_config, v_mf_matrix=v_mf_matrix,
            retarded_config=retarded_config, _preparation=_preparation, wac=wac)
    if any(x is not None for x in (eri, eri_pair_matrix, direct_basis)):
        raise ValueError("Supply exactly one integral representation")
    mo_energy = jnp.asarray(mo_energy, dtype=jnp.float64)
    mo_coeff = jnp.asarray(mo_coeff, dtype=jnp.float64)
    df_factors = None if streamed else jnp.asarray(df_factors)
    nocc = int(nocc)
    nmo = mo_energy.shape[0]
    if screening_config is not None:
        from ..solvers import LinearSolverConfig
        if not isinstance(screening_config, LinearSolverConfig):
            raise TypeError("screening_config must be a shared LinearSolverConfig")
        if screening_config.method != "gmres":
            raise ValueError("Explicit screening_config supports GMRES; omit it for dense screening")
        if full_screening:
            raise ValueError("GMRES screening requires selected vertices, not full cached/resolvent screening")
    orbs = _requested_orbitals(orbs,nmo)

    if not 0 < nocc < nmo:
        raise ValueError("Restricted GW requires occupied and virtual orbitals")
    gi = _window_indices(g_orbitals, range(nmo), "g_orbitals")
    oi = _window_indices(screening_occupied, range(nocc), "screening_occupied")
    va = _window_indices(screening_virtual, range(nocc, nmo), "screening_virtual")
    oi_array, va_array = jnp.asarray(oi, dtype=jnp.int32), jnp.asarray(va, dtype=jnp.int32)
    if drpa_rank is not None and not (gi and oi and va):
        raise ValueError("drpa_rank requires nonempty G and screening windows")
    drpa_rank = _prediction_rank(drpa_rank, len(oi)*len(va))
    if full_screening and isinstance(qp_solver, SecularPath):
        raise ValueError("SecularPath requires direct CD without a fixed resolvent")
    if streamed and full_screening:
        raise ValueError("Streamed selected RI requires the direct selected-window screening path")
    selected = not (full_screening or (not streamed and jnp.iscomplexobj(df_factors)))
    if wac is not None and not selected:
        raise ValueError("CD-WAC requires selected real molecular vertices")
    if (iw_time_grid is not None or retarded_config is not None) and not selected:
        raise ValueError("Separate CD screening requires the direct selected-window path")
    prepared = None
    if selected:
        if retarded_config is None and _preparation is None:
            retarded_config = _graphical_batch(qp_solver, mo_coeff, screening_config)
        from .integrals import prepare_restricted, screen_restricted
        data = _preparation if _preparation is not None else prepare_restricted(
            df_factors, mo_coeff, mo_energy, nocc=nocc, orbs=orbs, g_orbitals=gi,
            screening_occupied=oi, screening_virtual=va, nw=nw,
            fock=fock_matrix, hcore=hcore_matrix, density=density_matrix,
            v_mf=v_mf_matrix, max_memory=max_memory, reserved_bytes=reserved_bytes,
            screening_config=screening_config, retarded_config=retarded_config)
        vertices, plan = data["vertices"], data["plan"]
        b_mn, b_ov = None, vertices["b_ov"]
    else:
        from ._memory import full_gw_working_bytes, factor_promotion_bytes
        from .._memory import workspace_bytes, array_device
        available = workspace_bytes(max_memory, resident_bytes=reserved_bytes+
            array_storage_bytes(df_factors, mo_coeff, mo_energy, fock_matrix,
                                hcore_matrix, density_matrix, v_mf_matrix)+
            factor_promotion_bytes(df_factors, jnp.result_type(df_factors, mo_coeff)),
            device=array_device(df_factors, mo_coeff))
        needed = full_gw_working_bytes(df_factors.shape[0], nmo, nw,
            transitions=len(oi)*len(va) if resolvent_expansion or resolvent_data_fixed is not None else None,
            screening_size=len(oi)*len(va))
        if qp_solver == "graphical":
            _, points, keep = grid_options(qp_scan)
            needed += grid_workspace(points, len(oi)*len(va)*len(gi), len(orbs), keep)
            if len(orbs) < nmo:
                needed += diagnostic_bytes(nmo, keep)
        if qp_solver in ("secular", "graphical") and gi:
            from ._qp_anchor import anchor_workspace
            needed += anchor_workspace(len(oi)*len(va), df_factors.shape[0], len(gi))
        if needed > available:
            raise ValueError("Full/resolvent GW forward workspace exceeds max_memory; use selected direct/GMRES screening")
        b_mn = _mo_factors(df_factors, mo_coeff, max_memory=max_memory)
        b_ov = b_mn[:, oi_array[:, None], va_array[None, :]]

    if selected:
        delta_v = data["delta_v"]
    else:
        if v_mf_matrix is None:
            v_mf = jnp.asarray(fock_matrix)-jnp.asarray(hcore_matrix)-build_j_from_df(df_factors, density_matrix)
        else:
            v_mf = jnp.asarray(v_mf_matrix)
            if v_mf.shape != fock_matrix.shape:
                raise ValueError("v_mf_matrix must match the AO Fock matrix")
        delta_v = jnp.diag(_exchange_mo(b_mn, nocc)-mo_coeff.T @ v_mf @ mo_coeff)

    poles = (
        mo_energy
        if mo_energy_poles is None
        else jnp.asarray(mo_energy_poles, dtype=jnp.float64)
    )
    screen = poles if screening_energy is None else jnp.asarray(screening_energy, dtype=poles.dtype)
    if poles.shape != mo_energy.shape or screen.shape != mo_energy.shape:
        raise ValueError("G/W energy spectra must have shape (nmo,)")
    from .outer_response import require_occupation_gap
    require_occupation_gap(poles, nocc, 'G0W0 G')
    require_occupation_gap(screen, nocc, 'G0W0 W')
    screen_pairs = (screen[oi_array], screen[va_array])
    ef = 0.5 * (jnp.max(poles[:nocc]) + jnp.min(poles[nocc:]))
    freqs, wts = data["grid"] if selected and "grid" in data else scaled_legendre_grid(nw)

    def response_fn(omega):
        return rho_response_iw(omega, screen_pairs, b_ov, spin_factor=4.0)

    resolvent_data = resolvent_data_fixed
    if resolvent_expansion and resolvent_data is None:
        resolvent_data = rpa_resolvent(jnp.concatenate(screen_pairs), b_ov, b_mn, eta=eta)
    if selected:
        projected = data.get("projected")
        if projected is None:
            projected = screen_restricted(data, screen_pairs, jnp.concatenate([jnp.zeros(1), freqs]),
                                          iw_time_grid=iw_time_grid)
        prepared = dict(wmn_p=projected[1:].transpose(1, 0, 2),
            wmn_static=projected[0], b_pm=vertices["b_pm"].transpose(1, 0, 2),
            b_mp=vertices["b_mp"].transpose(1, 0, 2), p_index=jnp.asarray(orbs))
        wmn = wmn_static = None
    elif resolvent_data is not None:
        wmn = (screened_w_imag_resolvent(resolvent_data, freqs)
               if wmn_fixed is None else wmn_fixed)
        wmn_static = (screened_w_imag_resolvent(resolvent_data, jnp.zeros(1))[0]
                      if wmn_static_fixed is None else wmn_static_fixed)
    else:
        wmn = screened_w_imag_axis(b_mn, response_fn, freqs) if wmn_fixed is None else wmn_fixed
        wmn_static = (screened_w_imag_axis(b_mn, response_fn, jnp.zeros(1))[0]
                      if wmn_static_fixed is None else wmn_static_fixed)

    frame = None
    sampling = _wac.single_shot(wac, qp_solver, qp_initial)
    if sampling is not None:
        frame, = _wac.prepare(sampling, data, screen, nocc, eta, orbs,
                              green=gi, occupied=oi, virtual=va)
    solve_qp_loop = _run_selected_qp_loop if selected else _qp_loop
    qp_energy, sigma_qp, converged_mask, converged, residual, weight, diagnostics = solve_qp_loop(
        mo_energy=poles,
        b_mn=b_mn,
        channels=((screen_pairs, b_ov, 2.0),),
        wmn=wmn,
        freqs=freqs,
        wts=wts,
        ef=ef,
        eta=eta,
        delta_v=delta_v,
        nocc=nocc,
        orbs=orbs,
        diff_mode=diff_mode,
        qp_solver=qp_solver,
        qp_policy=qp_policy,
        qp_scan=qp_scan,
        e_mf=mo_energy,
        linearized=linearized,
        evaluate_only=evaluate_only,
        g_orbitals=gi,
        return_weight=True,
        return_diagnostics=True,
        wmn_static=wmn_static,
        resolvent_data=resolvent_data,
        qp_initial=qp_initial,
        qp_tol=float(qp_tol), max_memory=max_memory,
        prepared=prepared,
        execution_plan=plan if selected else None,
        fixed_ri=data.get("fixed_ri") if selected else None,
        ri_inverse=data.get("ri_inverse") if selected else None,
        wac=wac, wac_frame=frame,
        drpa_rank=drpa_rank,
    )
    return GWResult(
        mo_energy=qp_energy,
        mo_coeff=mo_coeff,
        converged=converged,
        sigma_qp=sigma_qp,
        converged_mask=converged_mask,
        nw=int(nw),
        qp_residual=residual,
        qp_computed_mask=jnp.zeros_like(qp_energy,dtype=bool).at[jnp.asarray(orbs)].set(not evaluate_only),
        screening_energy=screen,
        qp_weight=weight,
        g_orbitals=gi,
        screening_occupied=oi,
        screening_virtual=va,
        method="g0w0", wac=wac, drpa_rank=drpa_rank,
        **diagnostics,
    )


def g0w0_cd_unrestricted(
    *,
    mo_energy: tuple[Array, Array],
    mo_coeff: tuple[Array, Array],
    nocc: tuple[int, int],
    df_factors: Array | None = None,
    eri=None,
    eri_pair_matrix=None,
    direct_basis=None,
    fock_matrix: tuple[Array, Array] | None = None,
    hcore_matrix: Array | None = None,
    density_matrix: tuple[Array, Array] | None = None,
    nw: int = 100,
    eta: float = 1e-3,
    orbs: Sequence[int] | None = None,
    diff_mode: str = "implicit",
    qp_solver: str | SecularPath | None = None,
    qp_policy: str = "nearest_on_shell",
    qp_scan: QPScan | None = None,
    wac: _wac.WAC | None = None,
    drpa_rank: int | tuple[int, ...] | None = None,
    mo_energy_poles: tuple[Array, Array] | None = None,
    linearized: bool = False,
    evaluate_only: bool = False,
    screening_energy: tuple[Array, Array] | None = None,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
    screening_config=None,
    v_mf_matrix=None,
    reserved_bytes: int = 0,
    resolvent_expansion: bool = False,
    retarded_config=None,
    qp_tol: float = 1.e-6,
    qp_initial=None,
    _preparation=None,
) -> GWResult:
    """Spin-unrestricted G0W0 with contour deformation.

    Supply either df_factors or one of eri, eri_pair_matrix and direct_basis.
    The RPA response is summed over both spin channels (factor 2 each);
    the screened interaction ``W`` is shared, while the Green's function,
    exchange potential and Fermi estimate are spin-resolved.

    ``v^mf_sigma = F_sigma - h - J[D_total]`` requires the converged Fock
    matrices.  For an HF starting point the Fock matrices may be omitted:
    ``v^mf_sigma = -K_sigma`` is then rebuilt from ``density_matrix`` via
    the low-rank factors (exactly equivalent at the HF level).  For DFT
    starting points ``fock_matrix``, ``hcore_matrix`` and ``density_matrix``
    are all required.

    Parameters mirror :func:`g0w0_cd_restricted` with spin tuples
    ``(alpha, beta)``.  Returns :class:`GWResult` with stacked arrays of
    shape ``(2, nmo)`` / ``(2, nao, nmo)``. ``screening_energy`` optionally
    supplies independent alpha/beta spectra for W (evGW0); G still uses
    ``mo_energy_poles``. An empty or full spin contributes no particle-hole
    transitions to W. Its G poles still couple to the other spin's response.
    The optional resolvent_expansion requests a bounded shared retarded
    RPA model for complete ordered spin frames. Direct CD is the default.
    The default graphical solver requires finite positive eta and ranks
    the two spin spectra separately before correcting their CD roots.
    Eligible spin channels share one real dRPA frame and complex shifted
    operator. A RetardedBatch requests bounded real-axis solve panels.
    A real (2, nmo) qp_initial requests local Newton continuation. The
    step and residual tolerance qp_tol is in Hartree.
    """
    _wac.check(wac, eta)
    if wac is not None and (resolvent_expansion or isinstance(qp_solver, SecularPath)):
        raise ValueError("CD-WAC requires direct CD at a fixed width")
    qp_solver = _validate_qp_controls(qp_solver, qp_policy, qp_scan, eta=eta,
                                      linearized=linearized, evaluate_only=evaluate_only,
                                      qp_initial=qp_initial)
    if not isfinite(qp_tol) or qp_tol <= 0.:
        raise ValueError("qp_tol must be positive and finite")
    if qp_initial is not None:
        qp_initial = jnp.asarray(qp_initial)
        if qp_initial.shape != (2, jnp.size(mo_energy[0])) or jnp.iscomplexobj(qp_initial):
            raise ValueError("qp_initial must be a real (2, nmo) spin spectrum")
        if linearized or evaluate_only:
            raise ValueError("qp_initial requires a nonlinear QP solve")
    _validate_drpa_rank(drpa_rank, solver=qp_solver,
                        selected=df_factors is not None and not resolvent_expansion,
                        real_axis=retarded_config if retarded_config is not None else screening_config,
                        inputs=(mo_coeff, mo_energy, df_factors, mo_energy_poles, screening_energy,
                                fock_matrix, hcore_matrix, density_matrix, v_mf_matrix))
    if drpa_rank is not None:
        t = sum(no*(jnp.size(mo_energy[0])-no) for no in nocc)
        if not t:
            raise ValueError("drpa_rank requires a nonempty spin-summed screening space")
        drpa_rank = _prediction_rank(drpa_rank, t)
    if df_factors is None and resolvent_expansion:
        raise ValueError("The CPU factor resolvent requires df_factors")
    if retarded_config is not None:
        resolvent_expansion = False
    else:
        retarded_config = _graphical_batch(qp_solver, mo_coeff[0], screening_config)
    inputs = _prepare_unrestricted(
        mo_energy=mo_energy, mo_coeff=mo_coeff, nocc=nocc, df_factors=df_factors,
        fock_matrix=fock_matrix, hcore_matrix=hcore_matrix, density_matrix=density_matrix,
        nw=nw, orbs=orbs, max_memory=max_memory, reserved_bytes=reserved_bytes,
        screening_config=screening_config, v_mf_matrix=v_mf_matrix,
        retarded_config=retarded_config, _preparation=_preparation,
        eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis)
    if resolvent_expansion:
        from ._memory import cpu_resolvent_inputs, spin_resolvent_fits

        nmo = inputs["mo_energy"][0].size
        transitions = sum(no*(nmo-no) for no in inputs["nocc"])
        plan = inputs["_preparation"]["plan"]
        if qp_solver == "graphical" and plan is not None:
            from ._qp_anchor import anchor_workspace
            # The real searches and CPU retarded resolvent can coexist.
            # This plan copy is only used for the fast-path eligibility test.
            _, points, keep = grid_options(qp_scan)
            search = (anchor_workspace(transitions, df_factors.shape[0], nmo)
                      + grid_workspace(points, transitions*nmo, nmo, keep))
            plan = replace(plan, working_bytes=plan.working_bytes+2*search)
        arrays = (mo_energy, mo_coeff, df_factors, fock_matrix, hcore_matrix, density_matrix,
                  v_mf_matrix, mo_energy_poles, screening_energy, eta if isinstance(eta, jax.Array) else None)
        resolvent_expansion = (
            plan is not None and screening_config is None and inputs["orbs"] == tuple(range(nmo))
            and cpu_resolvent_inputs(arrays, jax.config.jax_default_device, allow_traced=True)
            and spin_resolvent_fits(plan, nmo, df_factors.shape[0], transitions))
    return _run_ugw_numerics(
        **inputs, resolvent_expansion=resolvent_expansion, eta=eta, diff_mode=diff_mode, wac=wac,
        drpa_rank=drpa_rank,
        qp_solver=qp_solver, qp_policy=qp_policy, qp_scan=qp_scan,
        qp_tol=qp_tol, qp_initial=qp_initial,
        mo_energy_poles=mo_energy_poles, screening_energy=screening_energy,
        linearized=linearized, evaluate_only=evaluate_only)


def _prepare_unrestricted(*, mo_energy, mo_coeff, nocc, df_factors, fock_matrix,
                          hcore_matrix, density_matrix, nw, orbs, max_memory,
                          reserved_bytes, screening_config=None, v_mf_matrix=None,
                          retarded_config=None, _preparation=None,
                          eri=None, eri_pair_matrix=None, direct_basis=None):
    """Plan on the input device and transform each fixed orbital frame once."""
    source = dict(eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis)
    if sum(x is not None for x in (df_factors, *source.values())) != 1:
        raise ValueError("Supply exactly one UGW Coulomb source")
    if df_factors is not None:
        df_factors = jnp.asarray(df_factors)
    if retarded_config is not None and df_factors is not None:
        from ._retarded import RetardedBatch
        if not isinstance(retarded_config, RetardedBatch):
            raise TypeError("UGW retarded_config must be a RetardedBatch or None")
        if jnp.iscomplexobj(df_factors):
            raise NotImplementedError("Batched UGW requires real molecular factors")
    if screening_config is not None:
        from ..solvers import LinearSolverConfig
        if not isinstance(screening_config, LinearSolverConfig):
            raise TypeError("screening_config must be a shared LinearSolverConfig")
        if screening_config.method != "gmres":
            raise ValueError("Explicit screening_config supports GMRES; omit it for dense screening")
    if df_factors is None and any(jnp.iscomplexobj(x) for x in (*mo_energy, *mo_coeff)):
        raise NotImplementedError("Conventional UGW requires real collinear orbitals")
    e_a, e_b = (jnp.asarray(e, dtype=jnp.float64) for e in mo_energy)
    c_a, c_b = (jnp.asarray(c, dtype=jnp.float64) for c in mo_coeff)
    nocc_a, nocc_b = int(nocc[0]), int(nocc[1])
    nmo = e_a.shape[0]
    if not nmo or not (0 <= nocc_a <= nmo and 0 <= nocc_b <= nmo):
        raise ValueError("Each UGW occupation count must lie between zero and nmo")
    orbs = _requested_orbitals(orbs,nmo)

    inputs = dict(mo_energy=(e_a, e_b), mo_coeff=(c_a, c_b),
                  nocc=(nocc_a, nocc_b), orbs=orbs, nw=None if nw is None else int(nw))
    if df_factors is None:
        from ._spin_conventional import prepare
        if _preparation is None:
            data = prepare(inputs, source, fock=fock_matrix, hcore=hcore_matrix,
                density=density_matrix, v_mf=v_mf_matrix, max_memory=max_memory,
                reserved_bytes=reserved_bytes, config=screening_config,
                retarded_config=retarded_config)
        else:
            data = {k: v for k, v in _preparation.items() if k != "projected"}
            t = sum(n*(nmo-n) for n in inputs["nocc"])
            if ("matrix" not in data or data["matrix"].shape != (t, t)
                    or data["right"].shape != (2*len(orbs), t, nmo)
                    or (nw is not None and data["grid"][0].size != nw) or data["plan"].max_memory > max_memory):
                raise ValueError("Incompatible four-center UGW preparation")
        return dict(inputs, _preparation=data)
    if _preparation is not None:
        # Private, call-local reuse of a fixed orbital frame. Imaginary
        # screening must still follow the actual W energies supplied here.
        plan = _preparation["plan"]
        if plan is None or plan.max_memory > max_memory:
            raise ValueError("UGW preparation requires a compatible real-factor memory plan")
        if nw is not None and _preparation["grid"][0].size != nw:
            raise ValueError("UGW preparation does not match nw")
        for vertex, no in zip(_preparation["vertices"], inputs["nocc"], strict=True):
            if (vertex["b_ov"].shape != (df_factors.shape[0], no, nmo-no)
                    or vertex["b_pm"].shape != (df_factors.shape[0], len(orbs), nmo)):
                raise ValueError("UGW preparation does not match orbital dimensions")
        fixed = {key: value for key, value in _preparation.items() if key != "projected"}
        return dict(inputs, _preparation=fixed)

    selected = not jnp.iscomplexobj(df_factors)
    if selected:
        from ._memory import plan_gw
        from .integrals import prepare_selected_factors
        reserved = reserved_bytes+array_storage_bytes(*jax.tree.leaves(
            (mo_energy, fock_matrix, hcore_matrix, density_matrix, v_mf_matrix)))
        plan = plan_gw(df_factors, c_a, nocc=max(nocc_a, nocc_b),
            n_targets=2*len(orbs), n_g=nmo, spin_channels=2,
            screening_shape=(1, nocc_a*(nmo-nocc_a)+nocc_b*(nmo-nocc_b)), nw=nw,
            max_memory=max_memory, reserved_bytes=reserved+array_storage_bytes(c_b)+
                2*df_factors.shape[0]*len(orbs)*nmo*jnp.result_type(df_factors, c_a).itemsize,
            screening_config=screening_config, retarded_config=retarded_config)
        def prepare(c, no, extra):
            return prepare_selected_factors(df_factors, c, nocc=no, orbs=orbs,
                g_orbitals=tuple(range(nmo)), screening_occupied=tuple(range(no)),
                screening_virtual=tuple(range(no, nmo)), max_memory=max_memory,
                reserved_bytes=reserved+extra)
        vertices_a = prepare(c_a, nocc_a, array_storage_bytes(c_b))
        vertices_b = prepare(c_b, nocc_b, array_storage_bytes(c_a, *vertices_a.values()))
        exchange_a, exchange_b = vertices_a["exchange"], vertices_b["exchange"]
    else:
        if screening_config is not None:
            raise NotImplementedError("Unrestricted screened-action planning requires real molecular factors")
        b_a, b_b = _mo_factors(df_factors, c_a), _mo_factors(df_factors, c_b)
        plan = None
        vertices_a = dict(b_mn=b_a, b_ov=b_a[:, :nocc_a, nocc_a:])
        vertices_b = dict(b_mn=b_b, b_ov=b_b[:, :nocc_b, nocc_b:])
        exchange_a = jnp.diag(_exchange_mo(b_a, nocc_a))[jnp.asarray(orbs)]
        exchange_b = jnp.diag(_exchange_mo(b_b, nocc_b))[jnp.asarray(orbs)]

    if v_mf_matrix is not None:
        potential_a, potential_b = map(jnp.asarray, v_mf_matrix)
    elif fock_matrix is None:
        if density_matrix is None:
            raise ValueError("Unrestricted G0W0 needs Fock matrices or HF spin densities")
        _, k_a = build_jk_from_df(df_factors, jnp.asarray(density_matrix[0]))
        _, k_b = build_jk_from_df(df_factors, jnp.asarray(density_matrix[1]))
        potential_a, potential_b = -k_a, -k_b
    else:
        if hcore_matrix is None or density_matrix is None:
            raise ValueError("fock_matrix, hcore_matrix and density_matrix must be provided together")
        dm_tot = jnp.asarray(density_matrix[0])+jnp.asarray(density_matrix[1])
        j_tot = build_j_from_df(df_factors, dm_tot)
        potential_a = jnp.asarray(fock_matrix[0])-jnp.asarray(hcore_matrix)-j_tot
        potential_b = jnp.asarray(fock_matrix[1])-jnp.asarray(hcore_matrix)-j_tot
    def correction(c, exchange, potential):
        columns = c[:, jnp.asarray(orbs)]
        delta = exchange-jnp.einsum("mp,mn,np->p", columns, potential, columns, precision="highest")
        return jnp.zeros(nmo, dtype=delta.dtype).at[jnp.asarray(orbs)].set(delta)
    delta_v_a = correction(c_a, exchange_a, potential_a)
    delta_v_b = correction(c_b, exchange_b, potential_b)

    return dict(inputs, _preparation=dict(
                    plan=plan, vertices=(vertices_a, vertices_b),
                    delta_v=(delta_v_a, delta_v_b), grid=None if nw is None else scaled_legendre_grid(nw)))


def _spin_response(omega, channels):
    return sum(rho_response_iw(omega, energy, ov, spin_factor=2.)
               for energy, ov, _ in channels)


@jax.jit
def _screen_unrestricted(preparation, spectra):
    """One dielectric per frequency serves both frames, including static W."""
    from .screened import screened_w_selected

    vertices = preparation["vertices"]
    channels = tuple((e, v["b_ov"], 2.) for e, v in zip(spectra, vertices))
    joint = jnp.concatenate([v["b_mp"] for v in vertices], axis=1)
    freqs, _ = preparation["grid"]
    return screened_w_selected(joint, lambda w: _spin_response(w, channels),
        jnp.concatenate((jnp.zeros(1), freqs)), preparation["plan"], channels=channels)


def _ugw_numerics(*, mo_energy, mo_coeff, nocc, nw, orbs, _preparation, eta,
                  diff_mode, qp_solver=None, qp_policy="nearest_on_shell", qp_scan=None,
                  qp_tol=1.e-6, qp_initial=None, mo_energy_poles=None,
                  screening_energy=None, linearized=False, evaluate_only=False,
                  resolvent_expansion=False, drpa_rank=None, wac=None):
    """Apply the coupled two-spin CD model to dynamic G and W spectra."""
    from .outer_response import require_occupation_gap

    e_a, e_b = mo_energy
    p_a, p_b = (
        (e_a, e_b)
        if mo_energy_poles is None
        else (jnp.asarray(p, dtype=jnp.float64) for p in mo_energy_poles)
    )
    s_a, s_b = ((p_a, p_b) if screening_energy is None else
                tuple(jnp.asarray(e, dtype=jnp.float64) for e in screening_energy))
    if any(e.shape != e_a.shape for e in (e_b, p_a, p_b, s_a, s_b)):
        raise ValueError('Unrestricted G/W spectra must have the same (nmo,) shape.')
    poles, spectra = (p_a, p_b), (s_a, s_b)
    for spin, occupied in enumerate(nocc):
        require_occupation_gap(poles[spin], occupied, "Unrestricted G0W0")
        if screening_energy is not None:
            require_occupation_gap(spectra[spin], occupied, "Unrestricted G0W0")

    plan = _preparation["plan"]
    freqs, wts = _preparation["grid"]
    vertices = _preparation.get("vertices")
    projected = _preparation.get("projected")
    transition = None
    if vertices is None:
        from ._spin_conventional import transition_gaps
        from .conventional import screened
        channels = ()
        gap = transition_gaps(spectra, nocc)
        transition = dict(matrix=_preparation["matrix"], gap=gap)
        if projected is None:
            projected = screened(_preparation, gap, jnp.concatenate((jnp.zeros(1), freqs)))
    else:
        channels = tuple((e, v["b_ov"], 1.) for e, v in zip(spectra, vertices))
        if plan is not None and projected is None:
            projected = _screen_unrestricted(_preparation, spectra)

    sampling = _wac.single_shot(wac, qp_solver, qp_initial)
    wac_frames = _wac.prepare(sampling, _preparation, spectra, nocc, eta, orbs)

    def spin_rows(spin):
        block = slice(spin*len(orbs), (spin+1)*len(orbs))
        values = projected[:, block]
        if vertices is None:
            return dict(wmn_p=values[1:].transpose(1, 0, 2), wmn_static=values[0],
                        c_left=_preparation["left_r"][block], c_right=_preparation["right"][block],
                        p_index=jnp.asarray(orbs))
        v = vertices[spin]
        return dict(wmn_p=values[1:].transpose(1, 0, 2), wmn_static=values[0],
                    b_pm=v["b_pm"].transpose(1, 0, 2), b_mp=v["b_mp"].transpose(1, 0, 2),
                    p_index=jnp.asarray(orbs))

    rows = (spin_rows(0), spin_rows(1)) if plan is not None else (None, None)

    def solve_spin(spin, model, prepared, frame):
        v = vertices[spin] if vertices is not None else {}
        energy, occupied = poles[spin], nocc[spin]
        # The contour uses only the side of the Fermi boundary. A one-sided
        # spectrum has no midgap. The extended-real endpoints give exactly
        # the same signs as the fixed labels used in static subtraction.
        if occupied == 0 or occupied == energy.size:
            ef = jnp.asarray(-jnp.inf if occupied == 0 else jnp.inf, energy.dtype)
        else:
            ef = 0.5 * (jnp.max(energy[:occupied]) + jnp.min(energy[occupied:]))
        wmn = static = None
        if plan is None:
            def response(omega):
                return _spin_response(omega, channels)
            wmn = screened_w_imag_axis(v["b_mn"], response, freqs)
            static = screened_w_imag_axis(v["b_mn"], response, jnp.zeros(1))[0]
        return _qp_loop(
            mo_energy=energy, b_mn=v.get("b_mn"), channels=channels,
            wmn=wmn, freqs=freqs, wts=wts, ef=ef, eta=eta,
            delta_v=_preparation["delta_v"][spin], nocc=occupied, orbs=orbs,
            diff_mode=diff_mode, qp_solver=qp_solver, qp_policy=qp_policy, qp_scan=qp_scan,
            wmn_static=static, spin_frame=frame, qp_tol=qp_tol, transition=transition,
            wac=wac, wac_frame=wac_frames[spin],
            drpa_rank=drpa_rank,
            qp_initial=None if qp_initial is None else qp_initial[spin],
            prepared=prepared, execution_plan=plan, e_mf=mo_energy[spin], resolvent_data=model,
            linearized=linearized, evaluate_only=evaluate_only, return_diagnostics=True)

    def solve_pair(models=(None, None)):
        prepared, frame = rows, None
        if qp_solver == "graphical" and models[0] is not None:
            from ._shifted_cd import spin_graphical_frame
            basis = spin_graphical_frame(channels)
            models = tuple(dict(model, factorization=basis) for model in models)
        elif (models[0] is None and plan is not None
                and (qp_solver == "graphical" or plan.ri_panel_size or plan.spectral_frame)
                and (plan.retarded_batch_size or plan.real_axis_config is None
                     or getattr(plan.real_axis_config, "method", None) == "direct")):
            from ._shifted_cd import prepare_cd
            # Only W depends on both spins. Keep G, occupations, self-energy
            # rows, anchors and Newton convergence decisions spin-specific.
            joint = plan
            if qp_solver == "graphical" and len(orbs) < e_a.size:
                extra = 2*diagnostic_bytes(e_a.size, grid_options(qp_scan)[2])
                joint = replace(plan, resident_bytes=plan.resident_bytes+extra)
            targets = None
            if isinstance(drpa_rank, tuple):
                targets = []
                for spin, energy in enumerate(poles):
                    index = rows[spin]["p_index"]
                    center = mo_energy[spin][index]
                    sign = jnp.where(jnp.arange(energy.size) < nocc[spin], -1., 1.)
                    targets.append((energy, sign, center, center+_preparation["delta_v"][spin][index]))
            context, prepared = prepare_cd(
                dict(channels=channels, eta=eta, execution_plan=joint, transition=transition),
                rows, qp_scan, graphical=qp_solver == "graphical", fixed=_preparation.get("fixed_ri"),
                ri_inverse=_preparation.get("ri_inverse"),
                drpa_rank=drpa_rank, targets=targets)
            keys = ("execution_plan", "shifted", "ri_panel", "anchor_frame", "reduced")
            frame = {key: context[key] for key in keys if key in context}
        elif drpa_rank is not None:
            raise ValueError("drpa_rank requires direct real-axis screening")
        frames = (frame, frame)
        if isinstance(drpa_rank, tuple):
            frames = tuple(dict(frame, rank_grids=(grid,)) for grid in context["rank_grids"])
        return jax.tree.map(lambda a, b: jnp.stack((a, b)),
                            solve_spin(0, models[0], prepared[0], frames[0]),
                            solve_spin(1, models[1], prepared[1], frames[1]))

    if resolvent_expansion:
        from .poles import spin_retarded_resolvent
        valid, models = spin_retarded_resolvent(channels, vertices, eta)
        values = jax.lax.cond(valid, lambda: solve_pair(models), solve_pair)
    else:
        values = solve_pair()
    qp, sigma, mask, converged, residual, weight, diagnostics = values
    return GWResult(
        mo_energy=qp, mo_coeff=jnp.stack(mo_coeff), converged=jnp.all(converged),
        sigma_qp=sigma, converged_mask=mask, nw=nw, qp_residual=residual,
        qp_computed_mask=jnp.zeros_like(qp, dtype=bool).at[:, jnp.asarray(orbs)].set(not evaluate_only),
        screening_energy=jnp.stack(spectra), qp_weight=weight, method="g0w0", wac=wac,
        drpa_rank=drpa_rank, **diagnostics)


_UGW_STATIC_ARGS = ("wac", "nocc", "nw", "orbs", "diff_mode", "qp_solver", "qp_policy", "drpa_rank",
                    "qp_scan", "qp_tol", "linearized", "evaluate_only", "resolvent_expansion")
_run_ugw_numerics = jax.jit(_ugw_numerics, static_argnames=_UGW_STATIC_ARGS)


@partial(jax.jit, static_argnames=_UGW_STATIC_ARGS)
def _run_ugw_residual(**kwargs):
    """Drop slope and diagnostic work for intermediate evGW iterations."""
    return _ugw_numerics(evaluate_only=True, **kwargs).qp_residual


__all__ = ["g0w0_cd_restricted", "g0w0_cd_unrestricted"]


# Shared by the facade and fixed-orbital outer methods. Physical preparation
# remains a dynamic PyTree; only the declared algorithm/layout is static.
_G0W0_STATIC_ARGS = (
    *_UGW_STATIC_ARGS,
    "g_orbitals", "screening_occupied", "screening_virtual", "qp_tol",
    "max_memory", "screening_config", "retarded_config", "reserved_bytes",
)
_run_g0w0_numerics = jax.jit(g0w0_cd_restricted, static_argnames=_G0W0_STATIC_ARGS)


@partial(jax.jit, static_argnames=_G0W0_STATIC_ARGS)
def _run_g0w0_residual(**kwargs):
    """Compile the on-shell residual without returning final-state diagnostics."""
    return g0w0_cd_restricted(evaluate_only=True, **kwargs).qp_residual
