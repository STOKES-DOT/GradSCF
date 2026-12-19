"""Finite-temperature, real restricted matrix scGW on Matsubara axes.

The iterated state is the full static Fock matrix and frequency-dependent
correlation self-energy, in a fixed orthonormal orbital basis. Each Dyson
G determines the density, Pi=2GG, Wc=(1-Pi)^-1 Pi and Sigma_c=-G Wc. The
chemical potential is solved from that same interacting G, not from pole
occupations. Reference subtraction and frequency grids are implemented in
:mod:`gradscf.gw.matsubara`.

This is a finite-grid imaginary-axis implementation. It returns matrix G
and Sigma, densities, internal energies, and residuals; quasiparticle poles
require a separate analytic-continuation calculation and are not returned.
The default solver is eager. An opt-in implicit response path compiles the
primal loop and differentiates the joint matrix/particle-number residual,
not the iterations. Inner kernels and response require resolvable reference
spectra; see SCGW.md for charge-conditioning and derivative limits.

References: Yeh et al., Phys. Rev. B 106, 235104 (2022);
Caruso et al., Phys. Rev. B 88, 075105 (2013); Galitskii and Migdal,
Sov. Phys. JETP 7, 96 (1958).
"""

from dataclasses import dataclass
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from gradscf.integrals.molecular.jk import build_jk_from_df, build_jk_from_eri_pair_matrix
from ..scf._pytree import pytree_dataclass
from ..scf.autodiff import SCFDifferentiationConfig
from .g0w0 import _mo_factors
from .matsubara import MatsubaraGrid, _canonical_gw_matsubara_step, dyson_green_and_density, matsubara_grid
from .sparse_ir import SparseIRGrid


@pytree_dataclass(static_fields=("nw", "beta"))
@dataclass(frozen=True)
class SCGWResult:
    """Converged imaginary-axis state; energies in Ha, beta in Ha^-1.

    ``mo_energy`` is None: no QP poles are inferred from Matsubara data.
    ``mo_coeff`` is the fixed AO expansion of the orthonormal basis used by
    ``green_iw``, ``self_energy_iw``, ``fock_mo``, and ``density_mo``. Full
    off-diagonal G carries the orbital response in that fixed basis.
    ``density_matrix`` is the spin-summed AO density; ``density_mo`` is its
    representation in the orthonormal basis. ``static_mo_*`` diagonalize
    the static Fock only and must not be interpreted as QP poles/orbitals.

    ``correlation_energy`` is the dynamical Sigma_c G contribution to the
    Galitskii-Migdal internal energy, not total_energy minus an HF energy.
    ``fixed_point_residual`` bounds unmixed Fock/Sigma/moment updates
    (the moment is expressed as Sigma at the lowest frequency), in Ha.
    The returned Fock/Sigma are the ones used in the returned Dyson G.
    The ``mapped_*`` fields are rebuilt from that same G; their difference
    from the Dyson inputs is bounded by the convergence residual. The GM
    energy is the GW functional of this returned G. The uniform grid uses
    the analytic-tail bosonic sum. The sparse-IR grid uses a fermionic
    coefficient contraction.

    With fixed phonons, fock_mo includes DW and self_energy_iw/sigma_moment
    include Fan. total_energy is None because no coupled energy functional
    is supplied. electronic_energy excludes nuclear repulsion and all EP/
    phonon contributions; correlation_energy remains electronic GW only.
    """

    mo_energy: jnp.ndarray | None
    mo_coeff: jnp.ndarray
    chemical_potential: jnp.ndarray
    correlation_energy: jnp.ndarray
    total_energy: jnp.ndarray | None
    density_matrix: jnp.ndarray
    density_mo: jnp.ndarray
    green_iw: jnp.ndarray
    self_energy_iw: jnp.ndarray
    sigma_moment: jnp.ndarray
    fock_mo: jnp.ndarray
    mapped_fock_mo: jnp.ndarray
    mapped_self_energy_iw: jnp.ndarray
    static_mo_energy: jnp.ndarray
    static_mo_coeff: jnp.ndarray
    fixed_point_residual: jnp.ndarray
    particle_number_error: jnp.ndarray
    grid: MatsubaraGrid | SparseIRGrid
    converged: bool | jnp.ndarray
    nw: int
    n_iter: int | jnp.ndarray
    beta: float
    electronic_energy: jnp.ndarray | None = None
    phonon_self_energy_iw: jnp.ndarray | None = None
    phonon_sigma_moment: jnp.ndarray | None = None
    debye_waller: jnp.ndarray | None = None


def _scgw_jk(b, density, grid):
    if b.ndim == 2:
        return build_jk_from_eri_pair_matrix(b, density)
    if isinstance(grid, SparseIRGrid):
        from ._scgw_tiles import build_jk

        return build_jk(b, density, auxiliary_block=grid.auxiliary_block)
    return build_jk_from_df(b, density)


def _scgw_initial_fock(hcore, b, nocc, grid):
    density = jnp.diag(jnp.where(jnp.arange(hcore.shape[0]) < nocc, 2.0, 0.0))
    coulomb, exchange = _scgw_jk(b, density, grid)
    return hcore + coulomb - .5 * exchange


def _scgw_dyson(fock, sigma, mu, grid, reference):
    if isinstance(grid, SparseIRGrid):
        from ._scgw_ir import _dyson_green_and_density

        return _dyson_green_and_density(fock, sigma, mu, grid, reference)
    return dyson_green_and_density(fock, sigma, mu, grid)


def _scgw_step(green, fock, mu, b, hcore, density, grid, moment, phonons=None):
    """One physical map shared by eager iteration and its implicit residual."""
    if isinstance(grid, SparseIRGrid):
        from ._scgw_ir import _sparse_gw_step

        step = _sparse_gw_step(green, mu, b, grid)
    else:
        step = _canonical_gw_matsubara_step(green, fock, mu, b, grid, moment)
    jmat, kmat = _scgw_jk(b, density, grid)
    step['fock'] = hcore + jmat - .5 * kmat
    step['coulomb'], step['exchange'] = jmat, kmat
    if phonons is not None:
        from .ep_coupling import fan_self_energy, debye_waller
        ep = fan_self_energy(step['green_tau'], fock, mu, phonons, grid)
        dw = debye_waller(phonons, grid.beta)
        step['sigma_iw'] = step['sigma_iw'] + ep['sigma_iw']
        step['sigma_moment'] = step['sigma_moment'] + ep['sigma_moment']
        step['fock'] = step['fock'] + dw
        step.update(phonon_self_energy_iw=ep['sigma_iw'],
                    phonon_sigma_moment=ep['sigma_moment'], debye_waller=dw)
    return step


def _solve_chemical_potential(fock, sigma, guess, grid, target, particle_tol, reference=None,
                              *, return_count=False):
    """Bracketed number solve with density from the interacting Dyson G."""
    def evaluate(mu):
        green, density = _scgw_dyson(fock, sigma, mu, grid, reference)
        count = float(2 * jnp.trace(density))
        if not np.isfinite(count):
            raise ArithmeticError("Nonfinite scGW density during the chemical-potential solve.")
        return count, green, density

    mu = guess
    count, green, density = evaluate(mu)
    if abs(count-target) >= particle_tol:
        # Keep the single original Dyson evaluation when the initial guess succeeds.
        from .scgw_response import _chemical_potential
        mu, valid = _chemical_potential(fock, sigma, jnp.asarray(guess), grid, target,
                                       particle_tol, reference)
        if not bool(valid):
            refine = "refine the IR cutoff and bandwidth" if reference is not None else "increase nw"
            raise ArithmeticError(f"scGW chemical potential failed the bracket/particle-number check; {refine}.")
        count, green, density = evaluate(mu)
        mu = float(mu)
    return (mu, green, density, count) if return_count else (mu, green, density)


def _assemble_scgw_result(*, coeff, hcore, b, nuclear_repulsion, fock, sigma, moment,
                          mu, grid, nocc, n_iter, converged, phonons=None, reference=None):
    """Recompute all observables from one state, retaining explicit input AD."""
    green, per_spin_density = _scgw_dyson(fock, sigma, mu, grid, reference)
    density = 2 * per_spin_density
    step = _scgw_step(green, fock, mu, b, hcore, density, grid, moment, phonons)
    jmat, kmat = step['coulomb'], step['exchange']
    new_fock = step['fock']
    residual = jnp.maximum(jnp.max(jnp.abs(new_fock - fock)), jnp.max(jnp.abs(step["sigma_iw"] - sigma)))
    residual = jnp.maximum(residual, jnp.max(jnp.abs(step["sigma_moment"] - moment)) / (jnp.pi / grid.beta))
    ec = step["correlation_energy"]
    e_one = jnp.einsum("ij,ji->", density, hcore)
    e_h = 0.5 * jnp.einsum("ij,ji->", density, jmat)
    e_x = -0.25 * jnp.einsum("ij,ji->", density, kmat)
    static_energy, static_rotation = jnp.linalg.eigh(fock)
    return SCGWResult(
        mo_energy=None, mo_coeff=coeff, chemical_potential=jnp.asarray(mu),
        correlation_energy=ec,
        total_energy=(e_one + e_h + e_x + ec + nuclear_repulsion) if phonons is None else None,
        density_matrix=coeff @ density @ coeff.T, density_mo=density,
        green_iw=green.samples if isinstance(grid, SparseIRGrid) else green,
        self_energy_iw=sigma, sigma_moment=moment, fock_mo=fock,
        mapped_fock_mo=new_fock, mapped_self_energy_iw=step["sigma_iw"],
        static_mo_energy=static_energy, static_mo_coeff=coeff @ static_rotation,
        fixed_point_residual=jax.lax.stop_gradient(residual), particle_number_error=jnp.trace(density) - 2 * nocc,
        grid=grid, converged=converged, nw=grid.nw, n_iter=n_iter, beta=grid.beta,
        electronic_energy=e_one + e_h + e_x + ec,
        phonon_self_energy_iw=step.get('phonon_self_energy_iw'),
        phonon_sigma_moment=step.get('phonon_sigma_moment'),
        debye_waller=step.get('debye_waller'),
    )


def scgw_matsubara_restricted(
    *,
    mo_energy: Array,
    mo_coeff: Array,
    nocc: int,
    df_factors: Array | None = None,
    eri: Array | None = None,
    eri_pair_matrix: Array | None = None,
    direct_basis=None,
    hcore_matrix: Array,
    nuclear_repulsion: float = 0.0,
    nw: int | None = None,
    beta: float | None = None,
    grid: SparseIRGrid | None = None,
    max_memory: float | None = None,
    reserved_bytes: int = 0,
    max_iter: int = 50,
    tol: float = 1e-6,
    mixing: float = 0.5,
    particle_tol: float = 1e-9,
    differentiation: SCFDifferentiationConfig | None = None,
    charge_response_tol: float = 1e-10,
    phonons=None,
    _on_iteration=None,
    _progress=None,
) -> SCGWResult:
    """Solve the restricted matrix scGW equations at finite inverse temperature.

    Inputs use the molecular GW conventions. mo_coeff must span an
    orthonormal basis (C.T S C=I). Supply hcore and a single AO interaction:
    DF factors, a four-index ERI tensor, packed ERIs, or a direct basis.
    The latter three transform to bare four-center MO integrals. Screening
    uses the full symmetric MO product space on both frequency grids.
    The input spectrum initializes mu; the occupied orbitals initialize
    density. Both G and the self-energy subsequently have full matrices.

    beta is in Ha^-1. For the uniform grid, nw counts positive fermionic
    frequencies (2*nw total); both controls default to 100. An explicit
    SparseIRGrid specifies beta and the fermionic sample count. Refine its
    frequency cutoff and basis tolerance independently at fixed beta.
    max_memory bounds sparse-IR and four-center forward estimates in decimal
    MB, with reserved_bytes for caller-owned resident arrays. XLA runtime
    and differentiation workspaces have separate lifetimes.
    mixing applies to full Fock, Sigma(iw), and its high-frequency moment.
    Convergence uses unmixed residuals (Ha) and particle_tol (electrons).
    Results are finite-temperature internal energies, not free energies.

    differentiation optionally supplies SCFDifferentiationConfig(mode="implicit")
    to enable JIT, JVP and VJP with respect to real symmetric physical inputs.
    beta/nw/nocc and solver controls remain static. A failed response solve
    returns NaNs. charge_response_tol is the minimum resolved self-consistent
    positive charge susceptibility (electrons/Ha) for a stable finite-T branch;
    negative or unresolved charge response returns NaNs. mu is differentiated,
    never frozen.

    phonons optionally supplies ep_coupling.PhononModel in the fixed initial
    orthonormal MO frame (not AO). Mode energies, linear and quadratic vertices
    stay fixed during iteration but retain external-parameter response. Fan
    self-energy and tail moments join the dynamical state; Debye-Waller joins
    the static Fock. Mean nuclear positions and the phonon propagator are fixed.
    With phonons supplied, total_energy is None: no coupled energy functional
    is claimed. electronic_energy reports only the electronic Hamiltonian
    part, excluding nuclear repulsion, electron-phonon and phonon energies.
    """
    source = dict(eri=eri, eri_pair_matrix=eri_pair_matrix, direct_basis=direct_basis)
    if sum(x is not None for x in (df_factors, *source.values())) != 1:
        raise ValueError("Supply exactly one of df_factors, eri, eri_pair_matrix or direct_basis")
    physical = (mo_energy, mo_coeff, df_factors, hcore_matrix, nuclear_repulsion, phonons, source)
    if isinstance(beta, jax.core.Tracer) or (differentiation is None and any(
        isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(physical)
    )):
        raise NotImplementedError(
            "scGW default evaluation is eager; supply differentiation for implicit AD. beta must remain static."
        )
    if any(jnp.iscomplexobj(x) for x in jax.tree_util.tree_leaves(physical)):
        raise NotImplementedError("scGW currently supports real restricted molecular inputs only.")
    if max_iter < 1 or not np.isfinite(tol) or tol <= 0 or not np.isfinite(particle_tol) or particle_tol <= 0:
        raise ValueError("max_iter, tol and particle_tol must be positive and finite.")
    if not 0.0 < mixing <= 1.0:
        raise ValueError("mixing must be in (0, 1].")
    if grid is None:
        grid = matsubara_grid(nw=100 if nw is None else nw, beta=100.0 if beta is None else beta)
    elif not isinstance(grid, SparseIRGrid):
        raise TypeError("scGW grid must be a SparseIRGrid")
    elif ((beta is not None and beta != grid.beta) or (nw is not None and nw != grid.nw)):
        raise ValueError("Explicit beta and nw must match the sparse-IR grid")
    if isinstance(grid, SparseIRGrid) and phonons is not None:
        raise NotImplementedError("Sparse-IR scGW currently supports electronic GW only")
    if (df_factors is not None and (max_memory is not None or reserved_bytes != 0)
            and not isinstance(grid, SparseIRGrid)):
        raise ValueError("scGW memory controls require a sparse-IR grid")
    coeff = jnp.asarray(mo_coeff, dtype=jnp.float64)
    energy = jnp.asarray(mo_energy, dtype=jnp.float64)
    nocc = int(nocc)
    if energy.ndim != 1 or coeff.ndim != 2 or coeff.shape[1] != energy.size:
        raise ValueError("mo_energy and mo_coeff shapes must describe the same orbital basis.")
    if not 0 < nocc < energy.size:
        raise ValueError("scGW requires both occupied and virtual orbitals: 0 < nocc < nmo.")
    if phonons is not None:
        from .ep_coupling import validate_model
        validate_model(phonons, norb=energy.size)
    hcore_ao = jnp.asarray(hcore_matrix, dtype=jnp.float64)
    hcore = coeff.T @ hcore_ao @ coeff
    # Physical real Hamiltonians and pair vertices are symmetric. This also
    # defines the symmetric-matrix tangent convention for response inputs.
    hcore = 0.5 * (hcore + hcore.T)
    if df_factors is None:
        from ._scgw_conventional import prepare
        b = prepare(coeff, source, grid, max_memory=max_memory, reserved_bytes=reserved_bytes,
                    other=(energy, hcore_ao, hcore, phonons))
    elif isinstance(grid, SparseIRGrid):
        from .._memory import array_storage_bytes, validate_reserved_bytes
        from ._scgw_ir import _check_forward_memory
        from ._scgw_tiles import transform_mo_factors

        factors = df_factors if hasattr(df_factors, "shape") else jnp.asarray(df_factors)
        reserved = validate_reserved_bytes(reserved_bytes) + array_storage_bytes(energy)
        for original, converted in ((mo_coeff, coeff), (hcore_matrix, hcore_ao)):
            if hasattr(original, "dtype") and original.dtype != converted.dtype:
                reserved += array_storage_bytes(original)
        # The host input or lower-precision factor array can remain live
        # while creating its double-precision device copy.
        if isinstance(factors, np.ndarray) or factors.dtype != jnp.float64:
            reserved += factors.size * jnp.dtype(jnp.float64).itemsize
        _check_forward_memory(factors, coeff, hcore_ao, grid, max_memory, reserved_bytes=reserved)
        b = transform_mo_factors(jnp.asarray(factors, dtype=jnp.float64), coeff,
                                 auxiliary_block=grid.auxiliary_block)
    else:
        b = _mo_factors(jnp.asarray(df_factors, dtype=jnp.float64), coeff)
        b = .5 * (b + b.swapaxes(-1, -2))
    fock = _scgw_initial_fock(hcore, b, nocc, grid)
    reference = jnp.diag(fock) if isinstance(grid, SparseIRGrid) else None
    if differentiation is not None:
        from .scgw_response import implicit_scgw
        return implicit_scgw(
            coeff=coeff, energy_guess=energy, hcore=hcore, b=b, nocc=nocc,
            nuclear_repulsion=nuclear_repulsion, grid=grid, max_iter=int(max_iter),
            tol=float(tol), mixing=float(mixing), particle_tol=float(particle_tol),
            config=differentiation, charge_response_tol=charge_response_tol,
            phonons=phonons, initial_fock=fock, reference=reference,
        )
    start = _progress.step if _progress is not None else 0
    sigma_shape = (2 * grid.nw, energy.size, energy.size)
    if start:
        # Keep the initial-frame IR reference above. Restore only the mixed Dyson state.
        fock = _progress.take("fock", fock.shape, fock.dtype)
        sigma = _progress.take("self_energy", sigma_shape, jnp.complex128)
        moment = _progress.take("moment", fock.shape, fock.dtype)
        mu = float(_progress.take("mu", (), jnp.float64))
    else:
        sigma = jnp.zeros(sigma_shape, dtype=jnp.complex128)
        moment = jnp.zeros_like(fock)
        mu = float(0.5 * (energy[nocc - 1] + energy[nocc]))
    last_residual = np.inf

    for iteration in range(start + 1, int(max_iter) + 1):
        mu, green, per_spin_density, count = _solve_chemical_potential(
            fock, sigma, mu, grid, 2 * nocc, particle_tol, reference, return_count=True
        )
        density = 2 * per_spin_density
        step = _scgw_step(green, fock, mu, b, hcore, density, grid, moment, phonons)
        new_sigma = step["sigma_iw"]
        new_moment = step["sigma_moment"]
        new_fock = step['fock']
        residual = jnp.maximum(jnp.max(jnp.abs(new_fock - fock)), jnp.max(jnp.abs(new_sigma - sigma)))
        # The tail moment is part of the state: scale to its contribution
        # at the lowest Matsubara frequency so the residual is in Ha.
        residual = jnp.maximum(residual, jnp.max(jnp.abs(new_moment - moment)) / (jnp.pi / grid.beta))
        last_residual = float(residual)
        if _on_iteration is not None:
            _on_iteration(residual_norm=last_residual, chemical_potential=mu,
                          particle_number_error=count - 2 * nocc)
        if not np.isfinite(last_residual):
            raise ArithmeticError("Nonfinite scGW update; check dielectric stability and grid resolution.")
        if last_residual < tol:
            return _assemble_scgw_result(
                coeff=coeff, hcore=hcore, b=b, nuclear_repulsion=nuclear_repulsion,
                fock=fock, sigma=sigma, moment=moment, mu=mu, grid=grid,
                nocc=nocc, n_iter=iteration, converged=True,
                phonons=phonons, reference=reference,
            )
        fock = (1 - mixing) * fock + mixing * new_fock
        sigma = (1 - mixing) * sigma + mixing * new_sigma
        moment = (1 - mixing) * moment + mixing * new_moment
        if _progress is not None:
            _progress.save(fock=fock, self_energy=sigma, moment=moment, mu=mu)
    raise ArithmeticError(
        f"scGW did not converge in {max_iter} iterations "
        f"(unmixed matrix/tail residual {last_residual:.3e} Ha > {tol}). "
        "Increase max_iter, adjust mixing, and check nw/beta convergence."
    )


def scgw_cd_restricted(*, eta: float | None = None, **kwargs) -> SCGWResult:
    """Deprecated spelling of scgw_matsubara_restricted.

    The previous implementation was a pole approximation, not matrix scGW.
    This compatibility entry uses finite-temperature Matsubara grids; nw
    now counts positive fermionic frequencies and beta is explicit. No QP
    poles are returned. A supplied real-axis eta is rejected, not ignored.
    """
    if eta is not None:
        raise ValueError("eta is a real-frequency CD parameter; remove it when using Matsubara scGW.")
    warnings.warn(
        "scgw_cd_restricted now delegates to finite-temperature Matsubara scGW; "
        "use scgw_matsubara_restricted with explicit beta. mo_energy is None without analytic continuation.",
        DeprecationWarning, stacklevel=2,
    )
    return scgw_matsubara_restricted(**kwargs)


__all__ = ["scgw_matsubara_restricted", "scgw_cd_restricted", "SCGWResult"]
