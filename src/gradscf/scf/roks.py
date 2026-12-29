"""Restricted open-shell SCF with common spatial orbitals and Roothaan Fock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..dft.xc import hybrid_coeff, parse_recipe, xc_type
from ..integrals.molecular.host_ri import as_df_factors
from .core import _build_density_from_occ, _contains_jax_tracer, _host_float_unless_traced
from .core import _diagonalize_fock, _orthogonalizer, _validate_density_matrix
from .facade import _BaseKS, _DefaultJK
from gradscf.scf.inputs.assembly import build_uks_integral_inputs
from gradscf.io._hooks import recorded
from ..solvers.scf import SCFHistory
from ..solvers.scf.iterate import observe_cycle
from ..solvers.scf.metrics import convergence_reached
from ..solvers.nonlinear.diis import DIIS_SPACE as _PYSCF_LIKE_DIIS_SPACE, diis_extrapolate as _diis_extrapolate
from .rks import RKSResult
from .iteration import (
    _HistoryFields,
    _spin_program,
    apply_level_shift as _apply_level_shift,
    orthonormal_diis_error as _orthonormal_diis_error,
)
from .uks import UKSConfig, _prepare_spin_grid, _raw_fock_and_energy_for_state


@dataclass(frozen=True)
class ROKSConfig(UKSConfig):
    """Real restricted open-shell SCF with full, fitted or direct J/K."""

    conv_tol_grad: float = 1e-7

    def __post_init__(self):
        super().__post_init__()
        if self.jk_backend not in ("full", "df", "direct"):
            raise ValueError("ROKS requires full, df or direct J/K.")
        if self.only_dfj and self.jk_backend != "df":
            raise ValueError("only_dfj requires jk_backend='df'.")


@dataclass(frozen=True)
class ROKSResult(RKSResult):
    """Common orbitals, 0/1/2 occupations, and spin-resolved ROKS matrices."""

    density_matrix_alpha: Array
    density_matrix_beta: Array
    fock_matrix_alpha: Array
    fock_matrix_beta: Array
    mo_energy_alpha: Array
    mo_energy_beta: Array
    orbital_gradient_norm: float


@dataclass(frozen=True)
class _RecordedROKSResult(ROKSResult, _HistoryFields):
    """ROKS result with scalar diagnostics from the common-orbital scan."""


def roothaan_fock(fock_alpha: Array, fock_beta: Array,
                  density_major: Array, density_minor: Array, overlap: Array) -> Array:
    """Effective Fock for closed/open/virtual subspaces (majority spin first).

    The diagonal blocks use (Fa+Fb)/2; closed-open, open-virtual, and
    closed-virtual couplings use Fb, Fa, and (Fa+Fb)/2, respectively.
    """

    closed = density_minor @ overlap
    occupied = density_major @ overlap
    opened = occupied - closed
    virtual = jnp.eye(overlap.shape[0], dtype=overlap.dtype) - occupied
    average = (fock_alpha + fock_beta) * 0.5
    diagonal = sum(p.T @ average @ p for p in (closed, opened, virtual))
    cross = (opened.T @ fock_beta @ closed + opened.T @ fock_alpha @ virtual
             + virtual.T @ average @ closed)
    return diagonal + cross + cross.T


def _ro_occupations(energy: Array, majority_energy: Array, ncore: int, nopen: int) -> Array:
    # PySCF ordering: closed orbitals by effective energy, open orbitals by
    # majority-spin energy among the remaining orbitals.
    closed = jnp.argsort(energy)[:ncore]
    occ = jnp.zeros_like(energy).at[closed].set(2.0)
    opened = jnp.argsort(jnp.where(occ == 2, jnp.inf, majority_energy))[:nopen]
    return occ.at[opened].set(1.0)


def _ro_spin_occ(occ: Array, alpha_major: bool) -> Array:
    major = (occ > 0).astype(occ.dtype)
    minor = (occ == 2).astype(occ.dtype)
    return jnp.stack((major, minor) if alpha_major else (minor, major))


def _ro_gradient(coeff: Array, occ_spin: Array, fock_spin: Array) -> Array:
    fmo = jax.vmap(lambda f: coeff.T @ f @ coeff)(fock_spin)
    rotations = (1 - occ_spin[:, :, None]) * occ_spin[:, None, :]
    return jnp.linalg.norm(jnp.sum(rotations * fmo, axis=0))


class _ROIteration(NamedTuple):
    coeff: Array
    occ: Array
    density: Array
    energy: Array
    xc_energy: Array
    fock_spin: Array
    fock: Array
    fock_last: Array
    fock_hist: Array
    err_hist: Array
    head: Array
    count: Array
    cycles: Array
    converged: Array
    gradient: Array


def run_roks_from_integrals(
    *, overlap: Array, hcore: Array, eri: Array | None = None, nalpha: int, nbeta: int,
    nuclear_repulsion: float | Array, ao: Array, ao_deriv1: Array, grid_weights: Array,
    init_density_alpha: Array | None = None, init_density_beta: Array | None = None,
    init_mo_coeff: Array | None = None, config: ROKSConfig | None = None,
    grid_ao: Any | None = None, direct_basis: Any | None = None,
    df_factors: Array | None = None,
) -> ROKSResult:
    """Solve high-spin, common-orbital ROKS using real AO integrals.

    This is the restricted open-shell KS convention used by PySCF, not a
    multiplet-sum excited-singlet ROKS method. Electron counts are static.
    """

    cfg = ROKSConfig() if config is None else config
    recipe = parse_recipe(cfg.xc_spec)
    recipe.require_complete_support()
    if recipe.exact_exchange.omega is not None:
        raise NotImplementedError("ROKS range-separated exchange operators are not implemented.")
    s, h = map(jnp.asarray, (overlap, hcore))
    nao = h.shape[0]
    if any(not isinstance(n, int) or n < 0 or n > nao for n in (nalpha, nbeta)) or nalpha + nbeta == 0:
        raise ValueError("Invalid occupation counts for restricted open-shell SCF.")
    if cfg.max_cycle < 1 or cfg.conv_tol < 0 or min(cfg.conv_tol_density, cfg.conv_tol_grad) <= 0:
        raise ValueError("ROKS requires positive max_cycle, density/gradient tolerances, and nonnegative conv_tol.")
    if cfg.convergence_metric not in ("energy_and_residual", "energy"):
        raise ValueError("ROKS requires energy_and_residual or energy convergence.")
    if cfg.jk_backend == "df":
        if df_factors is None:
            raise ValueError("ROKS jk_backend='df' requires df_factors.")
        df_factors = as_df_factors(df_factors)
        if (df_factors.shape[1:] not in {(nao, nao), (nao*(nao+1)//2,)}
                or df_factors.shape[0] == 0 or jnp.issubdtype(df_factors.dtype, jnp.complexfloating)):
            raise ValueError("ROKS df_factors must be real, nonempty dense or packed AO factors.")
    else:
        df_factors = None
    if cfg.jk_backend == "direct" or cfg.only_dfj:
        if not callable(getattr(direct_basis, "get_jk", None)):
            raise ValueError("ROKS direct exchange requires a direct_basis J/K provider.")
    else:
        direct_basis = None
    if cfg.jk_backend == "full":
        if eri is None or not jnp.size(eri):
            raise ValueError("Full-integral ROKS requires an ERI array.")
        eri = jnp.asarray(eri)
    else:
        eri = None
    if any(jnp.iscomplexobj(a) for a in (s, h, eri, init_density_alpha, init_density_beta, init_mo_coeff)):
        raise ValueError("ROKS currently supports real orbitals and integrals only.")
    kind = xc_type(cfg.xc_spec)
    if kind not in {"HF", "LDA", "GGA"}:
        raise NotImplementedError("ROKS supports HF, LDA, and GGA/global hybrids only.")
    fraction = hybrid_coeff(cfg.xc_spec)
    alpha = jnp.asarray(fraction, dtype=h.dtype)
    enuc = jnp.asarray(nuclear_repulsion, dtype=h.dtype)
    ao, deriv, weights = map(jnp.asarray, (ao, ao_deriv1, grid_weights))
    x = _orthogonalizer(s, cfg.orthogonalization_eps)
    if (init_density_alpha is None) != (init_density_beta is None):
        raise ValueError("Provide both alpha and beta initial densities, or neither.")
    grid_ao = _prepare_spin_grid(
        grid_ao, cfg, kind, h, direct_basis,
        (s, eri, ao, deriv, init_density_alpha, init_density_beta, init_mo_coeff),
        with_k=abs(fraction) > 1e-14, density_dtype=h.dtype, df_factors=df_factors,
    )
    (coeff, occ, dm, energy, exc, fs, fock, cycles, converged, gradient, diagnostics) = _run_roks_iterations(
        h=h, s=s, x=x, eri=eri, direct_basis=direct_basis, df_factors=df_factors, cfg=cfg, kind=kind,
        alpha=alpha, enuc=enuc, ao=ao, deriv=deriv, weights=weights, grid_ao=grid_ao,
        nalpha=nalpha, nbeta=nbeta, init_density_alpha=init_density_alpha,
        init_density_beta=init_density_beta, init_mo_coeff=init_mo_coeff,
    )
    traced = _contains_jax_tracer((converged, cycles))
    # Unshifted orbital energies are evaluated in the returned common orbitals.
    eps = jnp.diag(coeff.T @ fock @ coeff)
    eps_spin = jax.vmap(lambda f: jnp.diag(coeff.T @ f @ coeff))(fs)
    result_type = _RecordedROKSResult if cfg.record_history else ROKSResult
    return result_type(
        **diagnostics,
        converged=converged if traced else bool(converged),
        cycles=cycles if traced else int(cycles),
        total_energy=_host_float_unless_traced(energy),
        electronic_energy=_host_float_unless_traced(energy - enuc),
        nuclear_repulsion=_host_float_unless_traced(enuc),
        xc_energy=_host_float_unless_traced(exc),
        exact_exchange_fraction=float(fraction),
        mo_energy=eps, mo_coeff=coeff, mo_occ=occ,
        density_matrix=dm.sum(axis=0), fock_matrix=fock,
        overlap_matrix=s, hcore_matrix=h,
        density_matrix_alpha=dm[0], density_matrix_beta=dm[1],
        fock_matrix_alpha=fs[0], fock_matrix_beta=fs[1],
        mo_energy_alpha=eps_spin[0], mo_energy_beta=eps_spin[1],
        orbital_gradient_norm=_host_float_unless_traced(gradient),
    )


@_spin_program("cfg", "kind", "nalpha", "nbeta")
def _run_roks_iterations(
    *, h, s, x, eri, direct_basis, df_factors, cfg, kind, alpha, enuc, ao, deriv, weights, grid_ao,
    nalpha, nbeta, init_density_alpha, init_density_beta, init_mo_coeff,
):
    if direct_basis is not None:
        from ..integrals.backends.native.jk import _prepare_direct_basis
        direct_basis = _prepare_direct_basis(direct_basis)
    nao = h.shape[0]
    alpha_major = nalpha >= nbeta
    ncore, nopen = min(nalpha, nbeta), abs(nalpha - nbeta)

    def evaluate(density, coeff=None, spin_occ=(None, None)):
        energy, exc, fa, fb = _raw_fock_and_energy_for_state(
            density_a=density[0], density_b=density[1], ao=ao, ao_deriv1=deriv,
            weights=weights, h=h, eri=eri, df_factors=df_factors, enuc=enuc,
            mo_coeff_a=coeff, mo_coeff_b=coeff, mo_occ_a=spin_occ[0], mo_occ_b=spin_occ[1],
            nocc_a=nalpha, nocc_b=nbeta,
            alpha=alpha, cfg=cfg, xc_kind=kind,
            grid_ao=grid_ao, direct_basis=direct_basis,
        )
        fs = jnp.stack([fa, fb])
        major, minor = (0, 1) if alpha_major else (1, 0)
        effective = roothaan_fock(fs[major], fs[minor], density[major], density[minor], s)
        return energy, exc, fs, effective

    def fill(energy, coeff, fs):
        major_fock = fs[0 if alpha_major else 1]
        majority_energy = jnp.diag(coeff.T @ major_fock @ coeff)
        occ = _ro_occupations(energy, majority_energy, ncore, nopen)
        spin_occ = _ro_spin_occ(occ, alpha_major)
        dm = jax.vmap(lambda o: _build_density_from_occ(coeff, o))(spin_occ)
        return occ, spin_occ, dm

    initial_fock = h
    initial_spin_fock = jnp.stack([h, h])
    if init_density_alpha is not None:
        initial = jnp.stack([
            _validate_density_matrix(dm, nao=nao, dtype=h.dtype, label=label, method="ROKS")
            for dm, label in ((init_density_alpha, "init_density_alpha"),
                              (init_density_beta, "init_density_beta"))
        ])
        _, _, initial_spin_fock, initial_fock = evaluate(initial)
    if init_mo_coeff is None:
        energy0, coeff0 = _diagonalize_fock(initial_fock, x)
    else:
        coeff0 = jnp.asarray(init_mo_coeff)
        if coeff0.shape != (nao, nao):
            raise ValueError("init_mo_coeff must have shape (nao, nao).")
        energy0 = jnp.diag(coeff0.T @ initial_fock @ coeff0)
    occ0, spin_occ0, dm0 = fill(energy0, coeff0, initial_spin_fock)
    e0, exc0, fs0, f0 = evaluate(dm0, coeff0, spin_occ0)
    state = _ROIteration(
        coeff0, occ0, dm0, e0, exc0, fs0, f0, f0,
        jnp.zeros((_PYSCF_LIKE_DIIS_SPACE, nao, nao), dtype=h.dtype),
        jnp.zeros((_PYSCF_LIKE_DIIS_SPACE, nao * nao), dtype=h.dtype),
        jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32),
        jnp.asarray(0, jnp.int32), jnp.asarray(False),
        _ro_gradient(coeff0, spin_occ0, fs0),
    )

    def advance(old):
        f = jnp.where(old.cycles < 2, (1 - cfg.damping) * old.fock + cfg.damping * old.fock_last,
                      old.fock)
        f, fh, eh, head, count = _diis_extrapolate(
            f, _orthonormal_diis_error(f, old.density.sum(axis=0), s, x),
            old.fock_hist, old.err_hist, old.head, old.count,
        )
        shifted = f
        if not isinstance(cfg.level_shift, (int, float)) or cfg.level_shift != 0.:
            shifted = _apply_level_shift(f, s, old.density.sum(axis=0), jnp.asarray(cfg.level_shift))
        eps, coeff = _diagonalize_fock(shifted, x)
        occ, spin_occ, density = fill(eps, coeff, old.fock_spin)
        energy, exc, fs, effective = evaluate(density, coeff, spin_occ)
        gradient = _ro_gradient(coeff, spin_occ, fs)
        delta_dm = jnp.sqrt(jnp.mean((density - old.density) ** 2))
        converged = convergence_reached(
            energy - old.energy, delta_dm, gradient, conv_tol=cfg.conv_tol,
            conv_tol_density=cfg.conv_tol_density, conv_tol_grad=cfg.conv_tol_grad,
            energy_only=cfg.convergence_metric == "energy", has_prior_cycle=old.cycles > 0,
        )
        current = _ROIteration(coeff, occ, density, energy, exc, fs, effective, f,
                               fh, eh, head, count, old.cycles + 1, converged, gradient)
        observe_cycle(cfg.cycle_observer, current.cycles, delta_dm, gradient)
        return current, delta_dm if cfg.record_history else None

    def step(old, _):
        pad = jnp.zeros_like(old.energy) if cfg.record_history else None
        current, rms = jax.lax.cond(old.converged, lambda x: (x, pad), advance, old)
        if not cfg.record_history:
            return current, None
        return current, SCFHistory(rms, jnp.abs(current.energy - old.energy), current.gradient,
                                   current.converged, (), current.energy)

    final, history = jax.lax.scan(step, state, xs=None, length=cfg.max_cycle)
    diagnostics = (dict(history=history, advance_evaluations=final.cycles,
                        fresh_evaluations=jnp.zeros_like(final.cycles)) if cfg.record_history else {})
    return (final.coeff, final.occ, final.density, final.energy, final.xc_energy,
            final.fock_spin, final.fock, final.cycles, final.converged, final.gradient, diagnostics)


@dataclass
class ROKS(_BaseKS):
    """PySCF-style restricted open-shell ground-state facade."""

    conv_tol_grad: float = 1e-7
    scf_result: ROKSResult | None = None
    jk_backend: Literal["full", "df", "direct"] = _DefaultJK("full")
    direct_scf_tol: float = 0.
    direct_scf_workers: int = 1

    auxbasis: str | None = None
    only_dfj: bool = False
    df_tol: float = 1e-10
    df_max_rank: int | None = None

    def _config(self) -> ROKSConfig:
        return ROKSConfig(xc_spec=self.xc, df_max_rank=self.df_max_rank, **self._molecular_controls())

    @recorded("scf")
    def kernel(self) -> Any:
        self._configure_jax_cache()
        self._reset_scf_result()
        cfg = self._config()
        with self._preparation_inputs(self._spec(), cfg) as (spec, mol, init_guess):
            inputs = build_uks_integral_inputs(
                atom=spec, basis=mol.basis, config=cfg, xc_spec=self.xc,
                unit=mol.unit, charge=mol.charge, spin=mol.spin, cart=mol.cart,
                grids_level=self.grids_level, max_l=self.max_l,
                integral_backend=self.integral_backend, grid_ao_backend=self.grid_ao_backend,
                libcint_geometry_grad_policy=self.geometry_grad_policy,
                init_guess=init_guess, chkfile=None, init_guess_sap_basis=self.sap_basis,
                init_guess_chkfile_project=self.init_guess_chkfile_project, verbose=mol.verbose,
            )
            kwargs = dict(overlap=inputs.overlap, hcore=inputs.hcore, eri=inputs.eri,
                          ao=inputs.ao, ao_deriv1=inputs.ao_deriv1, grid_weights=inputs.grid_weights,
                          grid_ao=inputs.grid_ao, direct_basis=inputs.direct_basis,
                          df_factors=inputs.df_factors,
                          nuclear_repulsion=inputs.nuclear_repulsion,
                          init_density_alpha=inputs.init_density_alpha,
                          init_density_beta=inputs.init_density_beta)
            result = run_roks_from_integrals(**kwargs, nalpha=inputs.nalpha, nbeta=inputs.nbeta, config=cfg)
        self.scf_result = result
        self._sync_from_scf_result(result)
        self._scf_inputs = inputs
        self._cached_scf_key = self._scf_signature()
        return self.e_tot

    def make_rdm1(self) -> Array:
        if self.mo_coeff is None or self.mo_occ is None:
            raise RuntimeError("Run restricted open-shell SCF before make_rdm1().")
        occ = _ro_spin_occ(jnp.asarray(self.mo_occ), self.mol.spin >= 0)
        return jax.vmap(lambda o: _build_density_from_occ(self.mo_coeff, o))(occ)

    def TDA(self, **kwargs: Any) -> Any:
        raise NotImplementedError("TDA for restricted open-shell references is not implemented.")

    def _ensure_reference(self) -> Any:
        raise NotImplementedError("Response for restricted open-shell references is not implemented.")

    def TDDFT(self, **kwargs: Any) -> Any:
        raise NotImplementedError("TDDFT for restricted open-shell references is not implemented.")
