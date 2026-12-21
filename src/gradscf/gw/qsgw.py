"""Quasiparticle self-consistent GW (qsGW) -- Stage 4 (molecular, restricted).

qsGW replaces the dynamical self-energy by a static, Hermitian effective
potential and iterates orbitals + energies to self-consistency:

    v^qsGW_mn = (Re Sigma^c_mn(e_m) + Re Sigma^c_mn(e_n))/2  [mode A]
    F^qsGW     = h + J[rho] + Sigma^x + v^qsGW     [effective Fock]
    (C, e)     = eig(F^qsGW)  ->  rho -> iterate

Unlike G0W0/evGW there is no Dyson root search: the quasiparticle
energies are the eigenvalues of the effective Fock, and the whole
mean-field potential v^mf (v_xc or -K) is replaced by Sigma^x + v^qsGW.

The off-diagonal self-energy uses streamed contour-deformation row/column
products without a frequency-by-MO-cubed W cache. The endpoint average
is the mode-A mapping of Kotani et al., PRB 76, 165106 (2007), Eq. (10).
This driver supports real molecular orbitals; Re is the Hermitian part
of the self-energy (elementwise real part for these symmetric matrices).

References
----------
- S. V. Faleev, M. van Schilfgaarde and T. Kotani, "All-electron
  self-consistent GW approximation: Application to Si, MnO, and NiO",
  Phys. Rev. Lett. 93, 126406 (2004). DOI:10.1103/PhysRevLett.93.126406
- M. van Schilfgaarde, T. Kotani and S. V. Faleev, "Quasiparticle
  self-consistent GW theory", Phys. Rev. B 74, 245125 (2006).
  DOI:10.1103/PhysRevB.74.245125
- T. Kotani, M. van Schilfgaarde and S. V. Faleev, "Quasiparticle
  self-consistent GW method: a basis for the independent-particle
  approximation", Phys. Rev. B 76, 165106 (2007).
  DOI:10.1103/PhysRevB.76.165106
"""

from __future__ import annotations

from functools import partial
from math import isfinite
from numbers import Integral

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..scf.autodiff import SCFDifferentiationConfig
from .._memory import (DEFAULT_MAX_MEMORY_MB, array_device, array_storage_bytes,
                       validate_memory_mb, validate_reserved_bytes)
from ..ao2mo import transform_df_factors
from ..solvers import LinearSolverConfig, solve_linear
from ..solvers.memory import plan_nonlinear
from ..solvers.nonlinear import NonlinearConfig, attach_root
from ..solvers.nonlinear.diis import diis_extrapolate
from .outer_response import linear_config, require_occupation_gap, require_valid
from ._continuation import check_steps, continuation_seed, path_width, stopped_trajectory
from gradscf.integrals.molecular.jk import build_j_from_df, build_jk_from_df
from .freq import scaled_legendre_grid
from .g0w0 import _exchange_mo
from ._memory import factor_promotion_bytes, plan_qsgw
from ._pole_response import make_pole_inverse, pole_workspace_bytes
from ._retarded import RetardedBatch, contract_poles
from . import _qs_conventional as four_center
from .polarizability import rho_response_iw
from .screened import _shared_correlation, screened_action
from .self_energy import _response_solve_one, _static_residue_weights
from .types import GWResult


def _static_self_energy(
    *,
    b_mn: Array,
    b_ov: Array,
    mo_energy: Array,
    nocc: int,
    ef: Array,
    freqs: Array,
    wts: Array,
    eta: float,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
    reserved_bytes: int = 0,
    screening_config: LinearSolverConfig | None = None,
    retarded_config: LinearSolverConfig | RetardedBatch | None = None,
    wac=None,
) -> Array:
    """Mode-A endpoint products without frequency or endpoint W cubes.

    Imaginary screening is factored once per frequency. Large RHS sets
    reuse one checked auxiliary correlation matrix for the current frequency.
    Static subtraction is collected algebraically in one zero-frequency
    sweep; retarded residues retain their finite-eta and half-pole convention.
    The two ordered raw-factor vertices are never identified or symmetrized.
    """
    b_mn, b_ov, mo_energy, freqs, wts = map(jnp.asarray, (b_mn, b_ov, mo_energy, freqs, wts))
    dtype = jnp.result_type(b_mn, mo_energy, freqs, wts, jnp.float64)
    plan = plan_qsgw(b_mn, b_ov, nw=len(freqs), max_memory=max_memory,
                    reserved_bytes=reserved_bytes, screening_config=screening_config,
                    retarded_config=retarded_config, dtype=dtype)
    if wac is not None:
        from ._qs_wac import reserve
        plan = reserve(plan, wac, b_mn.shape[0], mo_energy.size, array_device(b_mn))
    return _static_self_energy_kernel(b_mn, b_ov, mo_energy, ef, freqs, wts, eta,
                                      nocc=int(nocc), plan=plan, wac=wac)


@partial(jax.jit, static_argnames=("nocc", "plan", "conventional", "wac"))
def _static_self_energy_kernel(b_mn, b_ov, mo_energy, ef, freqs, wts, eta, *, nocc, plan,
                               conventional=False, wac=None):
    """One reusable compiled contraction; every physical input remains dynamic."""
    nmo = mo_energy.shape[0]
    dtype = jnp.result_type(b_mn, mo_energy, freqs, wts, jnp.float64)
    width = plan.rhs_batch
    naux = b_mn.shape[0]
    direct = LinearSolverConfig(method="direct", rtol=1e-11, atol=1e-13, max_dense=max(1, naux))
    imaginary_channels = ((mo_energy, b_ov, 4.0),)
    channels = ((mo_energy, b_ov, 2.0),)
    if conventional:
        transition = four_center.transition_data(mo_energy, b_mn, nocc)
    sign = jnp.where(jnp.arange(nmo) < nocc, -1., 1.)
    residue_weights = jax.vmap(lambda omega: _static_residue_weights(omega, mo_energy, ef, sign))(mo_energy)
    differences = mo_energy[:, None]-mo_energy[None, :]

    # One dense auxiliary matrix solve fits the existing direct sweep
    # budget. Keep iterative and conventional screening on their own plans.
    iw_bytes = (8*naux*naux + 4*b_ov.size)*dtype.itemsize
    share_iw = (plan.imaginary_working_bytes or 0) >= iw_bytes

    def sweep(matrix, frequency, weights):
        cholesky = wc = None
        if conventional:
            gap = transition["gap"]
            dielectric = transition["matrix"] + jnp.diag((gap**2+frequency**2)/(4*gap))
            cholesky = (jnp.linalg.cholesky(dielectric)
                        if plan.screening_config.method == "direct" else None)
        elif plan.screening_config is None:
            pi = rho_response_iw(frequency, mo_energy, b_ov)
            dielectric = jnp.eye(naux, dtype=pi.dtype)-pi
            cholesky = jnp.linalg.cholesky(dielectric)
            if share_iw:
                wc = _shared_correlation(pi, dielectric, cholesky, direct, nmo*nmo)
        def at_pole(q, matrix):
            left = b_mn[:, :, q]
            def block(matrix, start, count):
                right = jax.lax.dynamic_slice(b_mn, (0, q, start), (naux, 1, count))[:, 0, :]
                if conventional:
                    solved = solve_linear(dielectric, -right, config=plan.screening_config,
                                          cholesky=cholesky).solution
                elif wc is not None:
                    solved = jnp.dot(wc, right, precision='highest')
                elif plan.screening_config is None:
                    solved = solve_linear(dielectric, jnp.dot(pi, right, precision='highest'),
                                          config=direct, cholesky=cholesky).solution
                else:
                    solved = screened_action(frequency, imaginary_channels, right, config=plan.screening_config)
                columns = jax.lax.dynamic_slice_in_dim(weights[:, q], start, count)
                product = jnp.dot(left.T, solved, precision='highest') * .5 * (weights[:, q, None]+columns[None, :])
                previous = jax.lax.dynamic_slice_in_dim(matrix, start, count, axis=1)
                return jax.lax.dynamic_update_slice_in_dim(matrix, previous+product, start, axis=1)
            def step(index, value):
                return block(value, index*width, width)
            count, tail = divmod(nmo, width)
            matrix = jax.lax.fori_loop(0, count, jax.checkpoint(step), matrix)
            return block(matrix, count*width, tail) if tail else matrix
        return jax.lax.fori_loop(0, nmo, jax.checkpoint(at_pole), matrix), cholesky

    def integrate(carry, quadrature):
        matrix, summed_weights = carry
        frequency, weight = quadrature
        kernel = weight*differences/(differences**2+frequency**2)
        matrix, _ = sweep(matrix, frequency, -kernel/jnp.pi)
        return (matrix, summed_weights+kernel), None
    zeros = jnp.zeros((nmo, nmo), dtype=dtype)
    (matrix, summed_weights), _ = jax.lax.scan(jax.checkpoint(integrate), (zeros, zeros), (freqs, wts))
    static_weights = summed_weights/jnp.pi+.5*sign[None, :]-residue_weights
    matrix, static_cholesky = sweep(matrix, jnp.asarray(0., dtype=dtype), static_weights)

    def real_action(frequency, rhs):
        if conventional:
            return four_center.real_action(frequency, rhs, transition, eta, plan)
        return _response_solve_one(frequency, channels, eta, naux, jnp.complex128,
                                   False, right=rhs, config=plan.real_axis_config)

    # All own poles use one finite-eta retarded solve. Its dielectric
    # differs from the real zero-frequency matrix used for subtraction.
    own = jax.checkpoint(real_action)(jnp.asarray(0., dtype=dtype),
                                      jnp.diagonal(b_mn, axis1=1, axis2=2)).real

    def right(p, q):
        return jnp.stack((b_mn[:, p, q], b_mn[:, q, p]), axis=1)

    def contract(_, q, solved):
        # The real vertices give a complex symmetric dielectric. Its two
        # ordered actions provide both mode-A terms for this endpoint.
        return .5 * (jnp.dot(solved[:, 0].real, b_mn[:, q, :], precision='highest')
                     + jnp.dot(b_mn[:, :, q].T, solved[:, 1].real, precision='highest'))

    def own_row(p):
        return residue_weights[p, p] * contract(p, p, jnp.stack((own[:, p], own[:, p]), axis=1))

    def exact(p, q):
        solved = real_action(jnp.abs(mo_energy[q]-mo_energy[p]), right(p, q))
        return contract(p, q, solved)

    def endpoint(p):
        def at_pole(q, row):
            weight = residue_weights[p, q]
            contribution = jax.lax.cond((weight != 0) & (q != p), lambda: weight * exact(p, q),
                                        lambda: jnp.zeros(nmo, dtype=dtype))
            return row+contribution
        return jax.lax.fori_loop(0, nmo, jax.checkpoint(at_pole), own_row(p))

    indices = jnp.arange(nmo)
    ri_width = (plan.ri_panel_size if not conventional and plan.screening_config is None
                and plan.real_axis_config is None else 0)
    if wac is not None and nmo > 2:
        from ._qs_wac import residue
        matrix += jax.lax.map(jax.checkpoint(own_row), indices)
        matrix += residue(b_mn, jnp.abs(differences), residue_weights, eta, plan,
                          wac, real_action, exact)
    elif plan.retarded_batch_size or ri_width:
        # Exclude the already shared diagonal. Cap the number of length-nmo
        # output rows so a generous budget still cannot build a pole cube.
        panel = min(nmo, ri_width or plan.retarded_batch_size)
        weights = residue_weights.at[indices, indices].set(0.)
        # Re-gather the two cheap MO slices in reverse, keeping the
        # shared finite-width own-pole solve outside the checkpoint.
        matrix += jax.lax.map(jax.checkpoint(own_row), indices, batch_size=panel)
        action = None
        if conventional:
            def action(w, b):
                return four_center.retarded_action(w, b, transition, eta, plan.screening_config)
        elif ri_width:
            from ._ri_panel import choose_panel, prepare_ri_panel, ri_action
            # Reuse the static factor once per moving orbital frame. Only
            # the preconditioner is frozen. Both ordered RHS stay live.
            state = prepare_ri_panel(channels, eta, cholesky=static_cholesky)
            state = choose_panel(state, plan, nmo*nmo)

            def action(w, b):
                return ri_action(state, w, b)
        matrix += contract_poles(jnp.abs(differences.T), weights, channels, eta, panel, right,
                                 contract, action=action)
    else:
        matrix += jax.lax.map(jax.checkpoint(endpoint), indices)
    return .5*(matrix+matrix.T)


def _raise_qsgw_failure(iterations, residuals, min_gap, tol, tol_density, *,
                        converged=False, gap_ok=True, gap_threshold=None):
    """Report the last undamped updates and the final candidate's orbital gap."""
    if converged and gap_ok:  # A batched conditional can call both branches.
        return
    reason = "qsGW did not converge" if not converged else "qsGW response rejected after convergence"
    if not isfinite(min_gap) or (gap_threshold is not None and not isfinite(gap_threshold)):
        reason += ", nonfinite candidate orbital spectrum (separation unavailable)"
    elif not gap_ok:
        reason += ", insufficient orbital separation (isolated orbital spectrum required)"
    fock, energy, density = residuals
    threshold = "" if gap_threshold is None else f", gap_threshold={float(gap_threshold):.3e} Ha"
    raise ArithmeticError(
        f"{reason} (iterations={int(iterations)}, fock_residual={float(fock):.3e} Ha, "
        f"undamped energy_residual={float(energy):.3e} Ha, density_residual={float(density):.3e}, "
        f"tol={float(tol):.3e} Ha, tol_density={float(tol_density):.3e}, "
        f"final min_gap={float(min_gap):.3e} Ha{threshold})."
    )


def qsgw_cd_restricted(
    *,
    mo_energy: Array,
    mo_coeff: Array,
    nocc: int,
    df_factors: Array | None = None,
    hcore_matrix: Array,
    eri: Array | None = None,
    eri_pair_matrix: Array | None = None,
    direct_basis=None,
    nw: int = 100,
    eta: float = 1e-3,
    max_iter: int = 20,
    tol: float = 1e-6,
    tol_density: float = 1e-5,
    damping: float = 0.0,
    diis_space: int = 0,
    continuation_steps: int = 0,
    continuation_method: str = "coupling",
    continuation_eta: float | None = None,
    differentiation: SCFDifferentiationConfig | None = None,
    response_preconditioner: bool = False,
    max_memory: float = DEFAULT_MAX_MEMORY_MB,
    reserved_bytes: int = 0,
    screening_config: LinearSolverConfig | None = None,
    retarded_config: LinearSolverConfig | RetardedBatch | None = None,
    wac=None,
    _on_iteration=None,
    _progress=None,
) -> GWResult:
    """Spin-restricted qsGW with contour deformation.

    Parameters
    ----------
    mo_energy, mo_coeff:
        Real mean-field starting orbitals/energies (HF or DFT).
    nocc:
        Number of doubly occupied orbitals.
    df_factors, eri, eri_pair_matrix, direct_basis:
        Supply exactly one representation. The four-center path accepts
        real chemists' AO ERIs, an s4 pair matrix or a native direct basis.
        Only (ia|pq) vertices and the OV Coulomb matrix are retained per
        orbital update. The fixed-frame Fock root is shared with RI.
    hcore_matrix:
        One-electron core Hamiltonian (AO).
    nw, eta:
        Imaginary-grid size and broadening.
    max_iter, tol, tol_density, damping:
        Outer self-consistency controls. By default ``damping`` mixes eigenvalues.
        ``tol`` bounds the undamped energy update and the largest entry of
        ``F_MO - diag(energy)`` (Ha). ``tol_density`` bounds the density change.
    diis_space:
        A positive history length enables effective Hamiltonian mixing in the
        fixed reference MO frame. Damping then acts on the full matrix.
        A single slot gives plain matrix damping. Zero keeps spectral damping.
    continuation_steps:
        Positive N follows the exchange-only self-consistent Fock root to
        full mode-A correlation with adaptive steps of at most 1/N. Each
        corrector has its own max_iter and DIIS history. The endpoint is
        verified and differentiated with the original qsGW residual.
    continuation_method:
        "coupling" uses the outer iteration at prescribed strengths.
        "arclength" uses bordered Newton–GMRES on the packed Fock state
        and coupling after the exchange-only reference has converged.
    continuation_eta:
        Optional starting width in Ha on the arclength path to the target eta.
    response_preconditioner:
        With implicit differentiation, precondition the coupled Fock response
        using a retarded energy block and one occupied-virtual HF update.
        The full CD residual and both convergence checks stay unchanged.
        Additional working storage scales as O(naux * nmo**2 + nmo**2).
    max_memory, reserved_bytes, screening_config, retarded_config:
        Shared decimal-MB working budget, caller-owned resident bytes, and
        optional shared GMRES screening configuration. For real-axis
        endpoint terms, retarded_config can select matrix-free GMRES or
        bounded dense panels via RetardedBatch(size=...). Eligible large
        RI calculations share the static Cholesky preconditioner across
        non-own transfers. The diagonal half-poles always share one
        separate zero-frequency retarded solve.

    wac:
        Optional CD-WAC configuration for non-own mode-A residues. Every
        change of orbital frame rebuilds the screened samples. With
        ``verify=True``, at most ``steps`` preliminary iterations use the
        fit before the original CD map verifies and corrects the endpoint
        with fresh DIIS history. The first preliminary map must agree with
        CD to the Fock tolerance or the entire solve stays on CD. These
        steps count against ``max_iter``. Coupling continuation instead
        supplies a fitted seed, then the endpoint is checked on CD.
        With ``verify=False`` the fitted map defines the root and response.

    Returns
    -------
    :class:`gradscf.gw.types.GWResult` with updated ``mo_coeff``.

    Notes
    -----
    The Hartree term is rebuilt from the qsGW density each iteration; the
    starting spectrum is only an iteration guess. By default the driver is
    eager. ``differentiation=SCFDifferentiationConfig(mode="implicit")``
    enables JIT/JVP/VJP through the converged symmetric effective Fock root,
    including orbital, density, and screening response. The input coefficients
    define an S-orthonormal frame and its spanned subspace; its matrix elements
    retain their input dependence. All orbital eigenvalues must be isolated
    by more than ``1e-8 * (1 + max(abs(energy)))`` Ha in this response path.
    This isolation test applies to the final candidate spectrum, independently
    of the last undamped Fock, energy and density updates. An error reports
    which checks failed. No eigenvector-gap regularization is used.
    Failed response solves return NaNs under the shared linear-solver policy.
    Both evaluation paths require occupied and virtual orbitals and a finite
    positive occupation gap. The returned ``screening_energy`` records the
    final independent-particle spectrum in the returned orbital frame.
    Convergence on a chosen discrete CD grid is separate from basis/grid accuracy.
    """
    source = dict(eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis)
    if sum(x is not None for x in (df_factors, *source.values())) != 1:
        raise ValueError("Supply exactly one of df_factors, eri, eri_pair_matrix or direct_basis")
    inputs = jax.tree.leaves((mo_energy, mo_coeff, df_factors, hcore_matrix, source))
    if differentiation is None and any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(inputs)):
        raise NotImplementedError("qsGW default evaluation is eager; supply differentiation for implicit AD/JIT.")
    if any(jnp.iscomplexobj(x) for x in inputs):
        raise NotImplementedError("qsGW currently supports real molecular inputs only.")
    if max_iter < 1 or tol <= 0.0 or tol_density <= 0.0:
        raise ValueError("max_iter, tol and tol_density must be positive.")
    if not isinstance(diis_space, Integral) or isinstance(diis_space, bool) or diis_space < 0:
        raise ValueError("diis_space must be a nonnegative integer.")
    check_steps(continuation_steps, continuation_method, continuation_eta)
    if continuation_steps and _progress is not None and _progress.step:
        raise ValueError("qsGW continuation cannot resume a partial outer iteration.")
    if not isinstance(response_preconditioner, bool):
        raise TypeError("response_preconditioner must be a bool")
    if response_preconditioner and differentiation is None:
        raise ValueError("response_preconditioner requires implicit differentiation")
    max_memory = validate_memory_mb(max_memory)
    reserved_bytes = validate_reserved_bytes(reserved_bytes)
    mo_energy = jnp.asarray(mo_energy, dtype=jnp.float64)
    coeff = jnp.asarray(mo_coeff, dtype=jnp.float64)
    hcore = jnp.asarray(hcore_matrix, dtype=jnp.float64)
    if df_factors is not None:
        df_factors = jnp.asarray(df_factors)
        reserved_bytes += factor_promotion_bytes(df_factors, coeff.dtype)
        source = None
    else:
        for name in ("eri", "eri_pair_matrix"):
            if source[name] is not None:
                value = jnp.asarray(source[name])
                if value.dtype != coeff.dtype:
                    reserved_bytes += value.nbytes
                source[name] = value.astype(coeff.dtype)
    nocc = int(nocc)
    if not 0 < nocc < mo_energy.size:
        raise ValueError('Restricted qsGW requires occupied and virtual orbitals.')
    require_occupation_gap(mo_energy, nocc, "qsGW")
    if not 0.0 <= damping < 1.0:
        raise ValueError("damping must be in [0, 1).")

    if wac is not None:
        from ._wac import check
        check(wac, eta)
        if wac.verify and _progress is not None:
            raise ValueError("Verified qsGW CD-WAC cannot resume or checkpoint its preliminary steps")

    if source is not None or differentiation is not None or diis_space or continuation_steps or wac is not None:
        return _fixed_frame_qsgw(mo_energy=mo_energy, coeff=coeff, nocc=nocc, source=source,
            df_factors=df_factors, hcore=hcore, nw=int(nw), eta=float(eta),
            max_iter=int(max_iter), tol=float(tol), tol_density=float(tol_density),
            diis_space=int(diis_space), on_iteration=_on_iteration, progress=_progress,
            continuation_steps=int(continuation_steps), continuation_method=continuation_method,
            continuation_eta=continuation_eta,
            response_preconditioner=response_preconditioner,
            damping=float(damping), config=differentiation, max_memory=max_memory,
            reserved_bytes=reserved_bytes, screening_config=screening_config,
            retarded_config=retarded_config, wac=wac)

    freqs, wts = scaled_legendre_grid(nw)
    initial_coeff = coeff
    energy = mo_energy
    last_delta = None
    start = _progress.step if _progress is not None else 0
    if start:
        energy = _progress.take("spectrum", energy.shape, energy.dtype)
        coeff = _progress.take("coefficients", coeff.shape, coeff.dtype)
    for _ in range(start, int(max_iter)):
        require_occupation_gap(energy, nocc, "qsGW")
        b_mn = transform_df_factors(df_factors, coeff, coeff, max_memory=max_memory,
            reserved_bytes=reserved_bytes+array_storage_bytes(mo_energy, hcore, initial_coeff, energy))
        b_ov = b_mn[:, :nocc, nocc:]
        occ_coeff = coeff[:, :nocc]
        density = 2.0 * occ_coeff @ occ_coeff.T
        j_mat = build_j_from_df(df_factors, density)
        vx_mo = _exchange_mo(b_mn, nocc)

        ef = 0.5 * (energy[nocc - 1] + energy[nocc])
        v_qsgw = _static_self_energy(
            b_mn=b_mn, b_ov=b_ov, mo_energy=energy, nocc=nocc, ef=ef,
            freqs=freqs, wts=wts, eta=float(eta),
            max_memory=max_memory, screening_config=screening_config, retarded_config=retarded_config,
            reserved_bytes=reserved_bytes+array_storage_bytes(df_factors, mo_energy, hcore,
                initial_coeff, coeff, energy, density, j_mat, vx_mo),
        )
        # Release the previous frame before allocating the next AO2MO output.
        del b_mn, b_ov
        fock_mo = coeff.T @ (hcore + j_mat) @ coeff + vx_mo + v_qsgw
        fock_mo = 0.5 * (fock_mo + fock_mo.T)
        d_fock = float(jnp.max(jnp.abs(fock_mo - jnp.diag(energy))))
        new_energy, rotation = jnp.linalg.eigh(fock_mo)
        new_coeff = coeff @ rotation
        # Damping can make the accepted step arbitrarily small even when
        # the actual fixed-point energy residual is still large.
        d_energy = float(jnp.max(jnp.abs(new_energy - energy)))
        if damping > 0.0:
            # Mix the Fock eigenvalues; orbitals follow the new rotation.
            new_energy = (1.0 - damping) * new_energy + damping * energy
        new_density = 2.0 * new_coeff[:, :nocc] @ new_coeff[:, :nocc].T
        d_density = float(jnp.max(jnp.abs(new_density - density)))
        last_delta = (d_fock, d_energy, d_density)
        if _on_iteration is not None:
            _on_iteration(residual_norm=d_fock, energy_change=d_energy, density_change=d_density)
        if d_energy < tol and d_density < tol_density and d_fock < tol:
            # Return the state whose effective Fock was actually evaluated
            # and checked, not an unchecked next iterate.
            return GWResult(
                mo_energy=energy,
                mo_coeff=coeff,
                converged=True,
                sigma_qp=None,
                nw=int(nw),
                screening_energy=energy,
                method="qsgw",
            )
        energy, coeff = new_energy, new_coeff
        if _progress is not None:
            _progress.save(spectrum=energy, coefficients=coeff)
    _raise_qsgw_failure(max_iter, last_delta, jnp.min(jnp.diff(jnp.sort(energy))), tol, tol_density)


@jax.jit
def _mix_fock(state, mapped, damping, metric, history):
    """Extrapolate packed matrix trials against the same undamped map errors."""
    error = mapped - state
    trial = state + (1 - damping) * error
    mixed, *updated = diis_extrapolate(trial, metric * error, *history)
    return mixed, tuple(updated)


def _fock_preconditioner(energy, rotation, b_frame, inverse, nocc, rows, cols, unpack,
                         hf_action=None):
    """Approximate inverse in packed coordinates of the initial MO frame.

    The diagonal of a trial Fock perturbation in the final frame shifts the
    poles. Its occupied-virtual block induces the first-order density and
    hence a static J - K/2 correction. The two channels have disjoint inputs.
    """
    energy, rotation, b_frame = jax.tree.map(jax.lax.stop_gradient,
                                             (energy, rotation, b_frame))
    response = 2 / (energy[:nocc, None] - energy[None, nocc:])

    def apply(vector):
        trial = rotation.T @ unpack(vector) @ rotation
        shifts = jnp.diag(trial)
        correction = (rotation * (inverse(shifts) - shifts)) @ rotation.T
        ov = rotation[:, :nocc] @ (response * trial[:nocc, nocc:]) @ rotation[:, nocc:].T
        if hf_action is None:
            j, k = build_jk_from_df(b_frame, ov + ov.T)
            hf = j - .5*k
        else:
            hf = hf_action(ov + ov.T)
        return vector + (correction + hf)[rows, cols]
    return apply


def _fixed_frame_qsgw(*, mo_energy, coeff, nocc, df_factors, source, hcore, nw, eta,
                      diis_space, on_iteration, progress, response_preconditioner,
                      continuation_steps, continuation_method, continuation_eta,
                      max_iter, tol, tol_density, damping, config, max_memory,
                      reserved_bytes, screening_config, retarded_config, wac=None):
    """Gauge-free symmetric Fock root in the starting orthonormal MO frame.

    The input C0 defines the fixed metric/subspace (C0.T S C0 = I). All
    matrix elements and the output AO density retain C0's parameter response.
    Eigenvectors are differentiated only at isolated orbital eigenvalues;
    degenerate orbital manifolds require a separate spectral-block response.
    """
    response_config = linear_config(config) if config is not None else None
    nmo = mo_energy.size
    rows, cols = jnp.triu_indices(nmo)
    b_frame = None
    if source is None:
        b_frame = transform_df_factors(df_factors, coeff, coeff, max_memory=max_memory,
            reserved_bytes=reserved_bytes+array_storage_bytes(mo_energy, hcore))
    h_frame = coeff.T @ hcore @ coeff
    freqs, wts = scaled_legendre_grid(nw)
    resident = reserved_bytes+array_storage_bytes(df_factors, mo_energy, coeff, hcore,
        b_frame, h_frame, rows, cols, freqs, wts)+8*nmo*nmo*mo_energy.dtype.itemsize
    if source is not None:
        resident += array_storage_bytes(*jax.tree.leaves(source)) + 8*hcore.nbytes
    if continuation_steps:
        resident += 4 * rows.size * mo_energy.dtype.itemsize
    if diis_space:
        controls, history_bytes = plan_nonlinear(
            rows.size, mo_energy.dtype, NonlinearConfig(diis_space=diis_space),
            max_memory, resident_bytes=resident, device=getattr(mo_energy, "device", None))
        diis_space = controls.diis_space
        resident += history_bytes
        # Match the Frobenius inner product while storing only the upper triangle.
        metric = jnp.where(rows == cols, 1., jnp.sqrt(2.))
    if response_preconditioner or continuation_method == "arclength":
        t = nocc*(nmo-nocc)
        resident += pole_workspace_bytes(
            nmo, nmo, t, b_frame.shape[0] if source is None else 0, mo_energy.dtype)
        resident += b_frame.nbytes if source is None else 4*t*t*mo_energy.dtype.itemsize
    if source is None:
        plan = plan_qsgw(b_frame, b_frame[:, :nocc, nocc:], nw=nw, max_memory=max_memory,
                         reserved_bytes=resident, screening_config=screening_config,
                         retarded_config=retarded_config)
    else:
        plan = four_center.transition_plan(coeff, nocc, nw=nw, max_memory=max_memory,
            resident=resident, screening_config=screening_config, retarded_config=retarded_config)

        def hf_action(density):
            return four_center.hf_potential(source, coeff, density, max_memory=max_memory,
                                            resident=plan.resident_bytes)

        def transform(rotation):
            return four_center.vertices(source, coeff @ rotation, nocc, max_memory=max_memory,
                resident=resident, response=config is not None or continuation_method == "arclength")

    if wac is not None:
        from ._qs_wac import reserve
        q = b_frame.shape[0] if source is None else nocc*(nmo-nocc)
        plan = reserve(plan, wac, q, nmo, array_device(mo_energy))
    verified = wac is not None and wac.verify
    endpoint = None if verified else wac
    # Coupling continuation already provides an independent numerical seed.
    # A two-level closed shell has only the exactly evaluated own poles.
    trials = min(wac.steps, max_iter//2) if verified and nmo > 2 and not continuation_steps else 0

    def unpack(state):
        matrix = jnp.zeros((nmo, nmo), dtype=state.dtype).at[rows, cols].set(state, unique_indices=True)
        return matrix.at[cols, rows].set(state, unique_indices=True)

    def pole_inverse(energy, rotation, strength):
        if source is None:
            b = transform_df_factors(jax.lax.stop_gradient(b_frame), rotation, rotation,
                                     max_memory=max_memory, reserved_bytes=resident-b_frame.nbytes)
            vertices = dict(b_ov=b[:, :nocc, nocc:], b_pm=b, b_mp=b.swapaxes(1, 2))
        else:
            b = transform(rotation)
            vertices = dict(matrix=b[:, :nocc, nocc:].reshape(b.shape[0], -1),
                            left_r=b.transpose(1, 0, 2), right=b.transpose(2, 0, 1))
        orbitals = tuple(range(nmo))
        inverse = make_pole_inverse(energy, vertices, targets=orbitals, green=orbitals,
            occupied=orbitals[:nocc], virtual=orbitals[nocc:], nocc=nocc, plan=plan,
            eta=path_width(eta, continuation_eta, strength),
            strength=strength)
        # Linearize packed/native JK once so JAX can transpose the tiled
        # contractions inside the implicit solver's preconditioner.
        static_response = None if source is None else jax.linearize(hf_action, jnp.zeros_like(h_frame))[1]
        return _fock_preconditioner(energy, rotation, b_frame, inverse, nocc, rows, cols, unpack,
                                    hf_action=static_response)

    def mapping(state, strength=None, *, anchor=False, width=None, fit=wac):
        fock = unpack(state)
        energy, rotation = jnp.linalg.eigh(fock)
        if strength is None:
            require_occupation_gap(energy, nocc, "qsGW")
        if source is None:
            b_mn = transform_df_factors(b_frame, rotation, rotation, max_memory=max_memory,
                                        reserved_bytes=resident-array_storage_bytes(b_frame))
        density = 2 * rotation[:, :nocc] @ rotation[:, :nocc].T

        def correlation():
            if source is not None:
                panel = transform(rotation)
                return _static_self_energy_kernel(panel, panel[:, :nocc, nocc:], energy,
                    .5*(energy[nocc-1]+energy[nocc]), freqs, wts, eta if width is None else width,
                    nocc=nocc, plan=plan, conventional=True, wac=fit)
            return _static_self_energy(
                b_mn=b_mn, b_ov=b_mn[:, :nocc, nocc:], mo_energy=energy, nocc=nocc,
                ef=.5 * (energy[nocc - 1] + energy[nocc]), freqs=freqs, wts=wts,
                eta=eta if width is None else width,
                max_memory=max_memory, reserved_bytes=resident, screening_config=screening_config,
                retarded_config=retarded_config, wac=fit)

        if strength is None:
            static = correlation()
        else:
            gap = jnp.all(jnp.isfinite(energy)) & (energy[nocc] > energy[nocc - 1])
            # Keep dF/dlambda at zero for the augmented equations. The HF
            # anchor and fixed-strength iterations only require the value.
            active = gap & (strength > 0) if anchor else gap
            static = jax.lax.cond(active, lambda: strength * correlation(),
                                  lambda: jnp.where(gap, jnp.zeros_like(fock), jnp.nan))
        if source is None:
            new_fock = h_frame + build_j_from_df(b_frame, density)
            new_fock = new_fock + rotation @ (_exchange_mo(b_mn, nocc) + static) @ rotation.T
        else:
            new_fock = h_frame + hf_action(density) + rotation @ static @ rotation.T
        return .5 * (new_fock + new_fock.T), energy, rotation, density

    def residual(state):
        return state - mapping(state, fit=endpoint)[0][rows, cols]

    def first_map(state):
        # High-energy fits can miss poles despite exact interpolation of
        # the nodes. Reuse the checked CD map on rejection, including its
        # original iteration count and DIIS history.
        fit, energy, rotation, density = mapping(state, fit=wac)
        checked = mapping(state, fit=None)[0]
        trust = jnp.linalg.norm(fit-checked) <= tol
        return (jnp.where(trust, fit, checked), energy, rotation, density), trust

    def body(loop, strength=None, *, fit=endpoint, first=None):
        state, iteration, _, _, history = loop
        if first is None:
            first = mapping(state, strength, anchor=True, fit=fit)
        new_fock, energy, rotation, density = first
        new_energy, new_rotation = jnp.linalg.eigh(new_fock)
        new_density = 2 * new_rotation[:, :nocc] @ new_rotation[:, :nocc].T
        fock_error = jnp.max(jnp.abs(rotation.T @ new_fock @ rotation - jnp.diag(energy)))
        energy_error = jnp.max(jnp.abs(new_energy - energy))
        density_error = jnp.max(jnp.abs(coeff @ (new_density - density) @ coeff.T))
        done = (fock_error < tol) & (energy_error < tol) & (density_error < tol_density)
        if diis_space:
            mixed, history = _mix_fock(state, new_fock[rows, cols], damping, metric, history)
        else:
            mixed = new_rotation @ jnp.diag((1 - damping) * new_energy + damping * energy) @ new_rotation.T
            mixed = mixed[rows, cols]
        if verified and fit is not None and strength is None:
            # A failed provisional update must not poison the CD restart.
            trial = jnp.linalg.eigvalsh(unpack(mixed))
            done |= ~jnp.all(jnp.isfinite(trial)) | (trial[nocc] <= trial[nocc-1])
        residuals = (fock_error, energy_error, density_error)
        return jnp.where(done, state, mixed), iteration + 1, residuals, done, history

    initial = jnp.diag(mo_energy)[rows, cols]
    history = ()
    if diis_space:
        ring = jnp.zeros((diis_space, initial.size), dtype=initial.dtype)
        zero = jnp.array(0, dtype=jnp.int32)
        history = (ring, ring, zero, zero)
    trace = None
    if continuation_steps:
        def correct(seed, strength):
            state, _, errors, done, _ = jax.lax.while_loop(
                lambda loop: (loop[1] < max_iter) & ~loop[3] & jnp.isfinite(loop[2][0]),
                lambda loop: body(loop, strength, fit=wac),
                (seed, 0, (jnp.array(0.),) * 3, False, history))
            return state, done, errors[0]

        # First-order predictor at frozen HF density. The corrector always
        # rebuilds J, exchange, G and W in the rotating orbital frame.
        if continuation_method == "arclength":
            from ._arclength import arclength_seed

            hf, ok, error = stopped_trajectory(lambda x: correct(x, 0.), initial)
            require_valid(ok, error, "qsGW exchange anchor")

            def equation(x, strength):
                width = path_width(eta, continuation_eta, strength)
                return x - mapping(x, strength, width=width)[0][rows, cols]

            def isolated(x):
                e = jnp.linalg.eigvalsh(unpack(x))
                return jnp.min(jnp.diff(e)) > 1.e-8*(1+jnp.max(jnp.abs(e)))

            def precondition(x, strength):
                e, u = jnp.linalg.eigh(unpack(x))
                return pole_inverse(e, u, strength)

            # Off-diagonal packed entries occur twice in the Frobenius norm.
            initial, trace = arclength_seed(
                hf, equation, lambda x: mapping(x, width=continuation_eta)[0][rows, cols]-x,
                steps=continuation_steps,
                max_iter=max_iter, tol=min(tol, tol_density)/nmo, method="qsGW",
                inverse=precondition, admissible=isolated,
                metric=jnp.where(rows == cols, 1., 2.),
                memory=dict(max_memory=max_memory, reserved_bytes=plan.resident_bytes,
                            operator_min_bytes=plan.working_bytes))
        else:
            initial = continuation_seed(initial, correct, lambda x: mapping(x)[0][rows, cols]-x,
                                        steps=continuation_steps, tol=tol, method="qsGW",
                                        solve_anchor=True)
    if config is None:
        start = progress.step if progress is not None else 0
        if start:
            initial = progress.take("fock", initial.shape, initial.dtype)
            if diis_space:
                history = (progress.take("diis_trial", ring.shape, ring.dtype),
                           progress.take("diis_error", ring.shape, ring.dtype),
                           jnp.int32(start % diis_space), jnp.int32(min(start, diis_space)))
        empty_history = history
        state = (initial, start, None, False, history)
        for step in range(start, max_iter):
            first = None
            if trials and step == 0:
                first, trusted = first_map(initial)
                if not trusted:
                    trials = 0
            state = body(state, fit=wac if step < trials else endpoint, first=first)
            seed, _, errors, done, history = state
            if on_iteration is not None:
                on_iteration(residual_norm=errors[0], energy_change=errors[1],
                             density_change=errors[2])
            if step < trials:
                if done or step + 1 == trials:
                    trials = step + 1
                    state = (seed, trials, errors, False, empty_history)
                continue
            if done:
                energy, rotation = jnp.linalg.eigh(unpack(seed))
                return GWResult(mo_energy=energy, mo_coeff=coeff @ rotation, converged=True,
                                nw=nw, screening_energy=energy, method="qsgw", wac=wac,
                                continuation_trace=trace)
            if progress is not None:
                require_occupation_gap(jnp.linalg.eigvalsh(unpack(seed)), nocc, "qsGW")
                records = dict(diis_trial=history[0], diis_error=history[1]) if diis_space else {}
                progress.save(fock=seed, **records)
        _raise_qsgw_failure(max_iter, errors, jnp.min(jnp.diff(jnp.linalg.eigvalsh(unpack(seed)))),
                            tol, tol_density)

    def numerical_forward(seed):
        count = jnp.array(0)
        startup = ((jnp.array(jnp.inf),) * 3, jnp.array(False), history)
        state = (seed, count, *startup)
        if trials:
            first, trusted = first_map(seed)
            state = body(state, first=first)

            def predict(state):
                guess, step, *_ = jax.lax.while_loop(
                    lambda loop: (loop[1] < trials) & ~loop[3],
                    lambda loop: body(loop, fit=wac), state)
                return guess, step, *startup

            state = jax.lax.cond(trusted, predict, lambda s: s, state)
        return jax.lax.while_loop(
            lambda loop: (loop[1] < max_iter) & ~loop[3], body, state)[:4]
    seed, iterations, residuals, done = stopped_trajectory(numerical_forward, initial)
    energies, rotation = jnp.linalg.eigh(unpack(seed))
    min_gap = jnp.min(jnp.diff(energies))
    gap_threshold = 1e-8 * (1 + jnp.max(jnp.abs(energies)))
    gap_ok = min_gap > gap_threshold
    valid = done & gap_ok
    # The final candidate can be a mixed update if the iteration limit was
    # reached. Its isolation check is independent of the undamped residuals.
    def fail():
        jax.debug.callback(_raise_qsgw_failure, iterations, residuals, min_gap, tol,
                           tol_density, converged=done, gap_ok=gap_ok, gap_threshold=gap_threshold)
    jax.lax.cond(valid, lambda: None, fail)
    preconditioner = None
    if response_preconditioner:
        preconditioner = pole_inverse(energies, rotation, 1.)
    state = attach_root(residual, seed, config=response_config, converged=valid,
        preconditioner=preconditioner,
        max_memory=max_memory, reserved_bytes=resident,
        operator_min_bytes=plan.working_bytes+plan.resident_bytes-resident)
    energy, rotation = jnp.linalg.eigh(unpack(state))
    return GWResult(mo_energy=energy, mo_coeff=coeff @ rotation, converged=done,
                    sigma_qp=None, nw=nw, screening_energy=energy, method="qsgw", wac=wac,
                    continuation_trace=trace)


__all__ = ["qsgw_cd_restricted"]
