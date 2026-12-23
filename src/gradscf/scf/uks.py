from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
from jax.lax import Precision
from jaxtyping import Array

from .._memory import DEFAULT_MAX_MEMORY_MB, validate_memory_mb
from ..integrals.molecular.host_ri import HostRIFactors, as_df_factors
from ..integrals.molecular.jk import _density_exchange, _sum_packed_df, build_j_from_df
from ..tools.features import (
    MoleculeLikeState,
    _spin_density_and_gradient,
    _spin_density_fields,
    _spin_tau,
    molecule_grid_view,
)
from .core import (
    _build_density_from_occ,
    _contains_jax_tracer,
    _host_float_unless_traced,
    _validate_density_matrix,
)
from .execution import ExecutionPlan
from .energy import XCContribution, unrestricted_energy, unrestricted_fock
from .rsh import local_xc_spec, validate_rsh_inputs
from .iteration import _HistoryFields, _spin_program, orthonormal_diis_error, run_unrestricted_scf
from ..solvers.scf import orbital_orthogonalizer
from .rks import (
    _build_jk,
    _df_jk_with_orbital_hint,
    _diagonalize_fock,
    _orthogonalizer,
    _vxc_matrix_from_grid_potential,
)
from ..dft.xc import (
    hybrid_coeff,
    parse_xc,
    xc_type,
)
from ..dft.xc.evaluate import (
    point_energy as _point_unrestricted_xc_energy,
    grid_energy as _point_unrestricted_xc_energy_kernel,
    grid_value_and_grad as _point_unrestricted_xc_value_and_grad_kernel,
    grid_hessian as _point_unrestricted_xc_hessian_kernel,
)


@dataclass(frozen=True)
class UKSConfig:
    """Configuration for unrestricted Kohn-Sham SCF iterations."""

    xc_spec: str = "pbe"
    max_cycle: int = 80
    conv_tol: float = 1e-10
    conv_tol_density: float = 1e-8
    conv_tol_grad: float = 1e-7
    convergence_metric: Literal["energy_and_residual", "energy"] = "energy_and_residual"
    damping: float = 0.0
    level_shift: float = 0.0
    orthogonalization_eps: float = 1e-10
    density_floor: float = 1e-12
    potential_clip: float | None = None
    jk_backend: Literal["full", "df", "direct"] = "full"
    df_tol: float = 1e-10
    df_max_rank: int | None = None
    auxbasis: str | None = None
    only_dfj: bool = False
    direct_scf_tol: float = 0.0
    direct_scf_workers: int = 1
    grid_block_size: int = 0
    grid_max_memory: float | None = None
    grid_screen_tol: float = 0.
    max_memory: float = field(default=DEFAULT_MAX_MEMORY_MB, kw_only=True)
    execution_plan: ExecutionPlan | None = field(default=None, kw_only=True)
    record_history: bool = field(default=False, kw_only=True)
    _numerical_seed: bool = field(default=False, kw_only=True, repr=False)
    cycle_observer: Callable | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        if not 0 <= self.grid_screen_tol < float('inf'):
            raise ValueError("grid_screen_tol must be finite and nonnegative.")
        object.__setattr__(self, "max_memory", validate_memory_mb(self.max_memory))
        if self.grid_max_memory is not None:
            object.__setattr__(self, "grid_max_memory",
                               validate_memory_mb(self.grid_max_memory, name="grid_max_memory"))


@dataclass(frozen=True)
class UKSResult:
    """Unrestricted Kohn-Sham result object."""

    converged: bool
    total_energy: float
    electronic_energy: float
    nuclear_repulsion: float
    xc_energy: float
    exact_exchange_fraction: float
    mo_energy_alpha: Array
    mo_energy_beta: Array
    mo_coeff_alpha: Array
    mo_coeff_beta: Array
    mo_occ_alpha: Array
    mo_occ_beta: Array
    density_matrix_alpha: Array
    density_matrix_beta: Array
    fock_matrix_alpha: Array
    fock_matrix_beta: Array
    overlap_matrix: Array
    hcore_matrix: Array
    cycles: int
    range_separated_coefficients: tuple[float, float, float] | None = None
    dispersion_energy: Array | float | None = None

    @property
    def fock_matrix(self) -> Array:
        """Spin-stacked Fock for consumers of the raw or reference state."""
        return jnp.stack([self.fock_matrix_alpha, self.fock_matrix_beta])


@dataclass(frozen=True)
class _RecordedUKSResult(UKSResult, _HistoryFields):
    """UKS result with chronological diagnostics, even when selecting the best RMS state."""


def _default_spin_mo_occ(nao: int, nelec: int, dtype) -> Array:
    return jnp.zeros((nao,), dtype=dtype).at[:nelec].set(1.0)


def _validate_spin_occ(mo_occ: Array, *, nao: int, nelec: int, label: str) -> Array:
    occ = jnp.asarray(mo_occ)
    if occ.ndim != 1 or int(occ.shape[0]) != nao:
        raise ValueError(f"{label} occupations must be a 1D vector with length nao.")
    if not _contains_jax_tracer(occ):
        if float(jnp.min(occ)) < -1e-8 or float(jnp.max(occ)) > 1.0 + 1e-8:
            raise ValueError(f"{label} occupations must lie in [0, 1].")
        if abs(float(jnp.sum(occ)) - float(nelec)) > 1e-6:
            raise ValueError(f"{label} occupations must sum to the requested electron count.")
    return occ


def _unrestricted_xc_energy_and_potential_on_grid(
    *,
    ao: Array,
    ao_deriv1: Array | None,
    weights: Array,
    density_a: Array,
    density_b: Array,
    xc_spec: str,
    density_floor: float,
    potential_clip: float | None,
    xc_kind: str,
    compute_potential: bool = True,
    return_tau: bool = False,
    mo_coeff_a: Array | None = None,
    mo_coeff_b: Array | None = None,
    mo_occ_a: Array | None = None,
    mo_occ_b: Array | None = None,
    nocc_a: int | None = None,
    nocc_b: int | None = None,
) -> tuple[Array | None, ...]:
    if xc_kind == "MGGA" and not return_tau:
        raise ValueError("MGGA grid potentials require return_tau=True to retain both kinetic-density potentials.")
    if xc_kind in {"HF", "LDA"}:
        rho_a = jnp.einsum("rp,pq,rq->r", ao, density_a, ao, precision=Precision.HIGHEST)
        rho_b = jnp.einsum("rp,pq,rq->r", ao, density_b, ao, precision=Precision.HIGHEST)
        grad_a = grad_b = jnp.zeros((ao.shape[0], 3), dtype=rho_a.dtype)
    elif xc_kind == "MGGA" and ao.shape[1] >= 128 and ao.shape[0] >= 256:
        fields = []
        for density, coeff, occ, nocc in (
                (density_a, mo_coeff_a, mo_occ_a, nocc_a),
                (density_b, mo_coeff_b, mo_occ_b, nocc_b)):
            usable = (coeff is not None and occ is not None and nocc is not None
                      and 0 < nocc < ao.shape[1])
            fields.append(_spin_density_fields(
                ao, ao_deriv1, density, xc_kind=xc_kind,
                mo_coeff=coeff if usable else None, mo_occ=occ if usable else None,
                occupied_columns=nocc if usable else None))
        (rho_a, grad_a, tau_a), (rho_b, grad_b, tau_b) = fields
    else:
        rho_a, grad_a = _spin_density_and_gradient(ao, ao_deriv1, density_a)
        rho_b, grad_b = _spin_density_and_gradient(ao, ao_deriv1, density_b)
        if xc_kind == "MGGA":
            tau_a, tau_b = _spin_tau(ao_deriv1, density_a), _spin_tau(ao_deriv1, density_b)
    rho_total = rho_a + rho_b
    if xc_kind == "HF":
        if not compute_potential:
            result = (jnp.asarray(0.0, dtype=rho_total.dtype), None, None, None, None)
            return result + (None, None) if return_tau else result
        zeros = jnp.zeros_like(rho_total)
        zero_grads = jnp.zeros((rho_total.shape[0], 3), dtype=rho_total.dtype)
        result = (jnp.asarray(0.0, dtype=rho_total.dtype), zeros, zeros, zero_grads, zero_grads)
        return result + (zeros, zeros) if return_tau else result

    if xc_kind == "LDA":
        response_variables = jnp.stack([rho_a, rho_b], axis=-1)
    elif xc_kind in {"GGA", "MGGA"}:
        response_variables = jnp.concatenate(
            [
                rho_a[..., None],
                rho_b[..., None],
                grad_a,
                grad_b,
            ],
            axis=-1,
        )
        if xc_kind == "MGGA":
            response_variables = jnp.concatenate([response_variables,
                tau_a[:, None], tau_b[:, None]], axis=-1)
    else:
        raise ValueError(f"Unsupported XC kind={xc_kind!r}.")

    mask = rho_total > density_floor
    response_variables = jnp.where(mask[:, None], response_variables,
                                   jnp.ones_like(response_variables))
    if compute_potential:
        point_exc, point_grad = _point_unrestricted_xc_value_and_grad_kernel(
            xc_spec, xc_kind)(response_variables)
    else:
        point_exc = _point_unrestricted_xc_energy_kernel(xc_spec, xc_kind)(response_variables)
    point_exc = jnp.where(mask, point_exc, 0.)
    exc = jnp.tensordot(weights, point_exc, axes=(0, 0))
    if not compute_potential:
        result = (exc, None, None, None, None)
        return result + (None, None) if return_tau else result

    vxc_rho_a = jnp.where(mask, point_grad[:, 0], 0.0)
    vxc_rho_b = jnp.where(mask, point_grad[:, 1], 0.0)
    if xc_kind in {"GGA", "MGGA"}:
        vxc_grad_a = jnp.where(mask[:, None], point_grad[:, 2:5], 0.0)
        vxc_grad_b = jnp.where(mask[:, None], point_grad[:, 5:8], 0.0)
    else:
        vxc_grad_a = jnp.zeros((rho_total.shape[0], 3), dtype=rho_total.dtype)
        vxc_grad_b = jnp.zeros((rho_total.shape[0], 3), dtype=rho_total.dtype)
    vxc_tau_a = jnp.where(mask, point_grad[:, 8], 0.) if xc_kind == "MGGA" else jnp.zeros_like(rho_total)
    vxc_tau_b = jnp.where(mask, point_grad[:, 9], 0.) if xc_kind == "MGGA" else jnp.zeros_like(rho_total)

    if potential_clip is not None:
        clip = jnp.asarray(potential_clip, dtype=rho_total.dtype)
        vxc_rho_a = jnp.clip(vxc_rho_a, -clip, clip)
        vxc_rho_b = jnp.clip(vxc_rho_b, -clip, clip)
        vxc_grad_a = jnp.clip(vxc_grad_a, -clip, clip)
        vxc_grad_b = jnp.clip(vxc_grad_b, -clip, clip)
        vxc_tau_a = jnp.clip(vxc_tau_a, -clip, clip)
        vxc_tau_b = jnp.clip(vxc_tau_b, -clip, clip)
    result = (exc, vxc_rho_a, vxc_rho_b, vxc_grad_a, vxc_grad_b)
    return result + (vxc_tau_a, vxc_tau_b) if return_tau else result


def _spin_jk_matrices(
    eri: Array,
    density_a: Array,
    density_b: Array,
    df_factors: Array | None = None,
    mo_coeff_a: Array | None = None,
    mo_coeff_b: Array | None = None,
    mo_occ_a: Array | None = None,
    mo_occ_b: Array | None = None,
    with_k: bool = True,
    direct_basis: Any | None = None,
    direct_scf_tol: float = 0.0,
    direct_scf_workers: int = 1,
    nocc_a: int | None = None,
    nocc_b: int | None = None,
    only_dfj: bool = False,
    rsh_coefficients: tuple[float, float, float] | None = None,
    screen_density: Array | None = None,
    df_factors_lr: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    if df_factors_lr is not None and (only_dfj or rsh_coefficients is None or df_factors is None):
        raise ValueError("df_factors_lr requires range-separated RI exchange.")
    density_tot = density_a + density_b
    if only_dfj and df_factors is None:
        raise ValueError("RI-J/direct-K requires explicit df_factors.")
    if df_factors is not None:
        factors = as_df_factors(df_factors)
        if not with_k or only_dfj:
            j_tot = build_j_from_df(factors, density_tot)
        if not with_k:
            zero_k = jnp.zeros_like(j_tot)
            return density_tot, j_tot, zero_k, zero_k

        def _k_from_density_or_orbitals(factors, density, coeff, occ, nocc):
            def from_density(_):
                return _density_exchange(factors, density)

            if coeff is None or occ is None:
                k_mat = from_density(None)
            else:
                coeff, occ = jnp.asarray(coeff, dtype=factors.dtype), jnp.asarray(occ, dtype=factors.dtype)
                width = coeff.shape[-1] if nocc is None else max(1, int(nocc))
                # Fractional or non-prefix occupations may extend beyond the
                # electron-count hint. The density remains the physical input.
                k_mat = jax.lax.cond(jnp.all(occ[width:] == 0),
                    lambda _: _df_jk_with_orbital_hint(factors, density, coeff, occ, width)[1],
                    from_density, None)
            return .5 * (k_mat + k_mat.T)

        if not only_dfj:
            def exchange(block):
                ka = _k_from_density_or_orbitals(block, density_a, mo_coeff_a, mo_occ_a, nocc_a)
                kb = _k_from_density_or_orbitals(block, density_b, mo_coeff_b, mo_occ_b, nocc_b)
                return ka, kb

            def contract(table, with_j):
                def panel(block):
                    k = exchange(block)
                    return (build_j_from_df(block, density_tot), *k) if with_j else k

                if table.ndim == 3:
                    return panel(table)
                # Unpack each auxiliary panel once for both spin contractions.
                zero = jnp.zeros_like(density_tot, dtype=jnp.result_type(table.dtype, density_tot))
                return _sum_packed_df(table, len(density_tot), (zero,)*(3 if with_j else 2), panel)

            if rsh_coefficients is None:
                return density_tot, *contract(factors, True)
            from .rsh import _validate_rsh_ri
            _validate_rsh_ri(factors, df_factors_lr, len(density_tot))
            _, lr, sr = rsh_coefficients
            if sr:
                j, ka, kb = contract(factors, True)
                ka, kb = sr*ka, sr*kb
            else:
                j = build_j_from_df(factors, density_tot)
                ka = kb = jnp.zeros_like(j)
            if lr != sr:
                la, lb = contract(as_df_factors(df_factors_lr), False)
                ka, kb = ka + (lr-sr)*la, kb + (lr-sr)*lb
            return density_tot, j, ka, kb
    if only_dfj and direct_basis is None:
        raise ValueError("RI-J/direct-K requires a direct exchange provider.")
    if direct_basis is not None:
        from ..integrals.backends.native.jk import _selected_jk

        density = jnp.stack((density_a, density_b)) if with_k else density_tot
        controls = dict(with_j=not only_dfj, with_k=with_k,
            screening_threshold=direct_scf_tol, workers=direct_scf_workers)
        if screen_density is not None:
            controls["screen_density"] = screen_density
        if rsh_coefficients is None:
            coulomb, exchange = _selected_jk(direct_basis, density, **controls)
        else:
            from .rsh import _direct_rsh_jk
            coulomb, exchange = _direct_rsh_jk(direct_basis, density, rsh_coefficients, **controls)
        if with_k:
            return density_tot, j_tot if only_dfj else coulomb.sum(axis=0), exchange[0], exchange[1]
        zero = jnp.zeros_like(coulomb)
        return density_tot, coulomb, zero, zero
    j_tot, _ = _build_jk(eri, density_tot, with_k=False)
    if not bool(with_k):
        zero_k = jnp.zeros_like(j_tot)
        return density_tot, j_tot, zero_k, zero_k
    _, exchange = _build_jk(eri, jnp.stack([density_a, density_b]), with_j=False)
    return density_tot, j_tot, exchange[0], exchange[1]


def _unrestricted_vxc_matrices(
    *,
    ao: Array,
    ao_deriv1: Array | None,
    ao_laplacian: Array | None,
    weights: Array,
    vxc_rho_a: Array,
    vxc_rho_b: Array,
    vxc_grad_a: Array,
    vxc_grad_b: Array,
    xc_kind: str,
    vxc_tau_a: Array | None = None,
    vxc_tau_b: Array | None = None,
) -> tuple[Array, Array]:
    if xc_kind in {"MGGA", "MGGA_LAPL"} and (vxc_tau_a is None or vxc_tau_b is None):
        raise ValueError("MGGA AO potentials require both spin kinetic-density potentials.")
    zeros_a = jnp.zeros_like(vxc_rho_a)
    zeros_b = jnp.zeros_like(vxc_rho_b)
    return (
        _vxc_matrix_from_grid_potential(
            ao=ao,
            ao_deriv1=ao_deriv1,
            ao_laplacian=ao_laplacian,
            weights=weights,
            vxc_rho=vxc_rho_a,
            vxc_grad=vxc_grad_a,
            vxc_tau=zeros_a if vxc_tau_a is None else vxc_tau_a,
            vxc_lapl=zeros_a,
            xc_kind=xc_kind,
        ),
        _vxc_matrix_from_grid_potential(
            ao=ao,
            ao_deriv1=ao_deriv1,
            ao_laplacian=ao_laplacian,
            weights=weights,
            vxc_rho=vxc_rho_b,
            vxc_grad=vxc_grad_b,
            vxc_tau=zeros_b if vxc_tau_b is None else vxc_tau_b,
            vxc_lapl=zeros_b,
            xc_kind=xc_kind,
        ),
    )


def _unrestricted_xc_energy_and_matrices(
    *,
    density_a: Array,
    density_b: Array,
    ao: Array,
    ao_deriv1: Array | None,
    weights: Array,
    cfg: UKSConfig,
    xc_kind: str,
    grid_ao: Any | None = None,
    compute_potential: bool = True,
    mo_coeff_a: Array | None = None,
    mo_coeff_b: Array | None = None,
    mo_occ_a: Array | None = None,
    mo_occ_b: Array | None = None,
    nocc_a: int | None = None,
    nocc_b: int | None = None,
) -> tuple[Array, Array]:
    """Reduce unrestricted built-in XC to an energy and two AO potentials."""
    dtype = jnp.result_type(density_a, density_b, ao, weights)
    initial = (jnp.asarray(0., dtype=dtype),
               jnp.zeros((2,) + density_a.shape, dtype=dtype))
    if xc_kind == "HF":
        return initial

    from gradscf.integrals.grids.blocks import _ao_submatrix, _add_ao_submatrix

    def contribution(carry, block_ao, derivative, laplacian, coords, block_weights, indices=None):
        del laplacian, coords
        coeff_a = mo_coeff_a if indices is None or mo_coeff_a is None else mo_coeff_a[indices]
        coeff_b = mo_coeff_b if indices is None or mo_coeff_b is None else mo_coeff_b[indices]
        energy, v_ra, v_rb, v_ga, v_gb, v_ta, v_tb = _unrestricted_xc_energy_and_potential_on_grid(
            ao=block_ao, ao_deriv1=derivative, weights=block_weights,
            density_a=_ao_submatrix(density_a, indices), density_b=_ao_submatrix(density_b, indices), xc_spec=cfg.xc_spec,
            density_floor=cfg.density_floor, potential_clip=cfg.potential_clip,
            xc_kind=xc_kind, compute_potential=compute_potential, return_tau=True,
            mo_coeff_a=coeff_a, mo_coeff_b=coeff_b, mo_occ_a=mo_occ_a, mo_occ_b=mo_occ_b,
            nocc_a=nocc_a, nocc_b=nocc_b)
        if not compute_potential:
            return carry[0] + energy, carry[1]
        va, vb = _unrestricted_vxc_matrices(
            ao=block_ao, ao_deriv1=derivative, ao_laplacian=None, weights=block_weights,
            vxc_rho_a=v_ra, vxc_rho_b=v_rb, vxc_grad_a=v_ga, vxc_grad_b=v_gb,
            vxc_tau_a=v_ta, vxc_tau_b=v_tb, xc_kind=xc_kind)
        return carry[0] + energy, _add_ao_submatrix(carry[1], jnp.stack([va, vb]), indices)

    if grid_ao is None:
        return contribution(initial, ao, ao_deriv1, None, None, weights)
    reduce = getattr(grid_ao, 'reduce_local', grid_ao.reduce)
    return reduce(contribution, initial, deriv=0 if xc_kind == "LDA" else 1)


def _raw_fock_and_energy_for_state(
    *,
    density_a: Array,
    density_b: Array,
    ao: Array,
    ao_deriv1: Array,
    weights: Array,
    h: Array,
    eri: Array,
    df_factors: Array | None,
    enuc: Array,
    alpha: Array | None,
    cfg: UKSConfig,
    xc_kind: str,
    mo_coeff_a: Array | None = None,
    mo_coeff_b: Array | None = None,
    mo_occ_a: Array | None = None,
    mo_occ_b: Array | None = None,
    mo_energy_a: Array | None = None,
    mo_energy_b: Array | None = None,
    overlap: Array | None = None,
    bound_xc: Any | None = None,
    molecule_template: Any | None = None,
    eri_lr: Array | None = None,
    df_factors_lr: Array | None = None,
    dispersion_energy: Array | None = None,
    compute_potential: bool = True,
    direct_basis: Any | None = None,
    grid_ao: Any | None = None,
    nocc_a: int | None = None,
    nocc_b: int | None = None,
    jk_matrices: tuple[Array, Array, Array] | None = None,
    prepared_xc=None,
) -> tuple[Array, Array, Array | None, Array | None]:
    if not compute_potential and bound_xc is not None:
        raise NotImplementedError("Energy-only evaluation is limited to the classic orbital objective.")
    rsh = validate_rsh_inputs(cfg.xc_spec, eri, eri_lr, dispersion_energy,
                              jk_backend="direct" if cfg.only_dfj else cfg.jk_backend,
                              direct_basis=direct_basis, df_factors=df_factors,
                              df_factors_lr=df_factors_lr, nao=jnp.shape(h)[0])
    if rsh is not None and bound_xc is not None:
        raise NotImplementedError("Range-separated XC does not support bound_xc overrides.")
    if jk_matrices is None:
        direct = direct_basis is not None and (cfg.jk_backend == "direct" or cfg.only_dfj)
        _, j_tot, k_a, k_b = _spin_jk_matrices(
            eri, density_a, density_b, df_factors=df_factors, df_factors_lr=df_factors_lr,
            mo_coeff_a=mo_coeff_a, mo_coeff_b=mo_coeff_b,
            mo_occ_a=mo_occ_a, mo_occ_b=mo_occ_b, nocc_a=nocc_a, nocc_b=nocc_b,
            with_k=(bound_xc is not None or rsh is not None
                    or abs(float(hybrid_coeff(cfg.xc_spec))) > 1e-14),
            direct_basis=direct_basis, direct_scf_tol=cfg.direct_scf_tol,
            direct_scf_workers=cfg.direct_scf_workers, only_dfj=cfg.only_dfj,
            rsh_coefficients=rsh.to_range_separated_hybrid_coefficients() if rsh is not None else None)
        if rsh is not None and not direct and df_factors_lr is None:
            sr, delta = rsh.default_sr_hf_fraction, rsh.default_lr_hf_fraction-rsh.default_sr_hf_fraction
            _, long_range = _build_jk(eri_lr, jnp.stack([density_a, density_b]), with_j=False)
            k_a = sr*k_a + delta*long_range[0]
            k_b = sr*k_b + delta*long_range[1]
    else:
        j_tot, k_a, k_b = jk_matrices
    extra_fock_a = extra_fock_b = jnp.zeros_like(h)
    include_hf_energy = bound_xc is None
    if bound_xc is None:
        alpha_eff = jnp.asarray(1.0 if rsh is not None else alpha, dtype=h.dtype)
        if prepared_xc is None:
            prepared_xc = _unrestricted_xc_energy_and_matrices(
                density_a=density_a, density_b=density_b, ao=ao, ao_deriv1=ao_deriv1,
                weights=weights, cfg=cfg, xc_kind=xc_kind, grid_ao=grid_ao,
                compute_potential=compute_potential,
                mo_coeff_a=mo_coeff_a, mo_coeff_b=mo_coeff_b, mo_occ_a=mo_occ_a, mo_occ_b=mo_occ_b,
                nocc_a=nocc_a, nocc_b=nocc_b)
        xc_energy, potential = prepared_xc
    else:
        molecule_state = _molecule_like_state_for_bound_xc(
            density_a=density_a,
            density_b=density_b,
            mo_coeff_a=mo_coeff_a,
            mo_coeff_b=mo_coeff_b,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
            mo_energy_a=mo_energy_a,
            mo_energy_b=mo_energy_b,
            ao=ao,
            ao_deriv1=ao_deriv1,
            weights=weights,
            h=h,
            eri=eri,
            overlap=overlap,
            molecule_template=molecule_template,
            grid_ao=grid_ao,
        )
        (
            vxc_rho_a,
            vxc_rho_b,
            vxc_grad_a,
            vxc_grad_b,
            xc_kind,
            alpha_eff,
            extra_fock_a,
            extra_fock_b,
        ) = bound_xc.unrestricted_scf_components(molecule_state)
        xc_energy = jnp.asarray(bound_xc.energy_from_molecule(molecule_state), dtype=h.dtype)
        # This legacy callback has no kinetic-density potential channels.
        if xc_kind in {"MGGA", "MGGA_LAPL"}:
            raise ValueError("MGGA AO potentials require both spin kinetic-density potentials.")
        from .autodiff import _build_vxc_matrix_from_components

        potential = jnp.stack([
            _build_vxc_matrix_from_components(
                molecule=molecule_state, weights=weights, v_rho=v_rho, v_grad=v_grad,
                v_tau=jnp.zeros_like(v_rho), v_lapl=jnp.zeros_like(v_rho), xc_kind=xc_kind)
            for v_rho, v_grad in ((vxc_rho_a, vxc_grad_a), (vxc_rho_b, vxc_grad_b))
        ])
    xc=XCContribution(xc_energy,potential,alpha_eff,
        jnp.stack([extra_fock_a,extra_fock_b]),energy_includes_exact_exchange=not include_hf_energy)
    exchange=jnp.stack([k_a,k_b])
    total=unrestricted_energy(jnp.stack([density_a,density_b]),h,j_tot,exchange,xc,nuclear_repulsion=enuc)
    if dispersion_energy is not None:
        total = total + dispersion_energy
    if not compute_potential:
        return total, xc_energy, None, None
    fock=unrestricted_fock(h,j_tot,exchange,xc)
    return total,xc_energy,fock[0],fock[1]


def _molecule_like_state_for_bound_xc(
    *,
    density_a: Array,
    density_b: Array,
    mo_coeff_a: Array,
    mo_coeff_b: Array,
    mo_occ_a: Array,
    mo_occ_b: Array,
    mo_energy_a: Array,
    mo_energy_b: Array,
    ao: Array,
    ao_deriv1: Array,
    weights: Array,
    h: Array,
    eri: Array,
    overlap: Array,
    molecule_template: Any | None,
    grid_ao: Any | None = None,
) -> Any:
    return MoleculeLikeState(
        ao=ao,
        ao_deriv1=ao_deriv1,
        grid=molecule_grid_view(weights, template=getattr(molecule_template, "grid", None)),
        rdm1=jnp.stack([density_a, density_b], axis=0),
        mo_coeff=jnp.stack([mo_coeff_a, mo_coeff_b], axis=0),
        mo_occ=jnp.stack([mo_occ_a, mo_occ_b], axis=0),
        mo_energy=jnp.stack([mo_energy_a, mo_energy_b], axis=0),
        rep_tensor=eri,
        h1e=h,
        overlap_matrix=overlap,
        ao_laplacian=getattr(molecule_template, "ao_laplacian", None),
        atom_coords=getattr(molecule_template, "atom_coords", None),
        atom_charges=getattr(molecule_template, "atom_charges", None),
        hfx_omega_values=getattr(molecule_template, "hfx_omega_values", None),
        hfx_local=getattr(molecule_template, "hfx_local", None),
        hfx_fxx=getattr(molecule_template, "hfx_fxx", None),
        hfx_nu=getattr(molecule_template, "hfx_nu", None),
        pt2_local=getattr(molecule_template, "pt2_local", None),
        pt2_fock_response=getattr(molecule_template, "pt2_fock_response", None),
        grid_ao=grid_ao if grid_ao is not None else getattr(molecule_template, "grid_ao", None),
    )


def _spin_diis_error(fock_spin: Array, density_spin: Array, overlap: Array, corth: Array) -> Array:
    errors = jax.vmap(
        lambda fock, density: orthonormal_diis_error(fock, density, overlap, corth)
    )(fock_spin, density_spin)
    return errors.reshape(-1)


def _prepare_spin_grid(grid, cfg, kind, h, direct_basis, arrays, *,
                       with_k, density_dtype, df_factors=None, df_factors_lr=None):
    """Share a solve-local AO cache across real spin channels when it fits."""
    if grid is None or kind not in {"LDA", "GGA", "MGGA"}:
        return grid
    from .._memory import tree_storage_bytes
    from .inputs.grid import _scf_operator_reservation, prepare_scf_grid

    reservation = _scf_operator_reservation(
        df_factors, direct_basis, with_k=with_k, only_dfj=cfg.only_dfj, df_factors_lr=df_factors_lr,
        density_dtype=density_dtype, workers=cfg.direct_scf_workers, cutoff=cfg.direct_scf_tol)
    if reservation is None:
        return grid
    device_work, host_work = reservation
    if df_factors is not None and with_k and not cfg.only_dfj:
        # Both spin channels can have a live exchange product.
        if df_factors_lr is not None or df_factors.ndim == 2:
            device_work *= 2
        else:
            device_work += df_factors.size * jnp.result_type(df_factors, density_dtype).itemsize
    resident = tree_storage_bytes(h, *arrays, df_factors, df_factors_lr,
        exclude=tuple(f for f in (df_factors, df_factors_lr) if isinstance(f, HostRIFactors)))
    resident += 64 * h.size * max(8, h.dtype.itemsize)
    return prepare_scf_grid(grid, max_memory=cfg.max_memory,
        resident_bytes=resident + device_work, host_workspace_bytes=host_work,
        deriv=0 if kind == "LDA" else 1, screen_tol=cfg.grid_screen_tol)


def run_uks_from_integrals(
    *,
    overlap: Array,
    hcore: Array,
    eri: Array | None,
    nalpha: int,
    nbeta: int,
    nuclear_repulsion: float | Array,
    ao: Array,
    ao_deriv1: Array,
    grid_weights: Array,
    grid_ao: Any | None = None,
    init_density_alpha: Array | None = None,
    init_density_beta: Array | None = None,
    init_mo_coeff_alpha: Array | None = None,
    init_mo_coeff_beta: Array | None = None,
    init_mo_occ_alpha: Array | None = None,
    init_mo_occ_beta: Array | None = None,
    init_mo_energy_alpha: Array | None = None,
    init_mo_energy_beta: Array | None = None,
    df_factors: Array | None = None,
    config: UKSConfig | None = None,
    bound_xc: Any | None = None,
    molecule_template: Any | None = None,
    eri_lr: Array | None = None,
    df_factors_lr: Array | None = None,
    dispersion_energy: Array | None = None,
    direct_basis: Any | None = None,
) -> UKSResult:
    """Run unrestricted Kohn-Sham SCF from AO integrals and numerical grid data."""

    cfg = UKSConfig() if config is None else config
    rsh = validate_rsh_inputs(cfg.xc_spec, eri, eri_lr, dispersion_energy,
                              jk_backend="direct" if cfg.only_dfj else cfg.jk_backend,
                              direct_basis=direct_basis, df_factors=df_factors,
                              df_factors_lr=df_factors_lr, nao=jnp.shape(overlap)[0])
    xc_kind = None
    if bound_xc is None:
        parse_xc(local_xc_spec(cfg.xc_spec))
        xc_kind = xc_type(local_xc_spec(cfg.xc_spec))
    s = jnp.asarray(overlap)
    h = jnp.asarray(hcore)
    if eri is None and cfg.jk_backend == "full":
        raise ValueError("Full-integral UKS requires an ERI array.")
    eri = jnp.zeros((0, 0, 0, 0), dtype=h.dtype) if eri is None else jnp.asarray(eri)
    df_factors_arr = None if df_factors is None else as_df_factors(df_factors)
    ao = jnp.asarray(ao)
    ao_deriv1 = jnp.asarray(ao_deriv1)
    weights = jnp.asarray(grid_weights)
    enuc = jnp.asarray(nuclear_repulsion)
    if cfg.jk_backend == "df" and df_factors_arr is None:
        raise ValueError("UKS jk_backend='df' requires df_factors.")
    if cfg.jk_backend == "direct" and direct_basis is None:
        raise ValueError("UKS jk_backend='direct' requires an AO J/K provider.")
    nao = int(s.shape[0])
    if h.shape != (nao, nao):
        raise ValueError("hcore must have shape (nao, nao) for UKS.")
    if nalpha < 0 or nalpha > nao or nbeta < 0 or nbeta > nao or (nalpha + nbeta) <= 0:
        raise ValueError("Invalid occupation counts for UKS.")
    if xc_kind in {"GGA", "MGGA"} and ao_deriv1.shape[0] < 4:
        raise ValueError("GGA/MGGA UKS requires ao_deriv1 to include AO values plus first derivatives.")

    x = (_orthogonalizer(s, cfg.orthogonalization_eps) if bound_xc is not None
         else orbital_orthogonalizer(s, cfg.orthogonalization_eps))
    core_mo_energy = core_mo_coeff = None
    if any(guess is None for guess in (
        init_mo_coeff_alpha, init_mo_coeff_beta, init_mo_energy_alpha, init_mo_energy_beta
    )):
        core_mo_energy, core_mo_coeff = _diagonalize_fock(h, x)
    mo_coeff_a = core_mo_coeff if init_mo_coeff_alpha is None else jnp.asarray(init_mo_coeff_alpha)
    mo_coeff_b = core_mo_coeff if init_mo_coeff_beta is None else jnp.asarray(init_mo_coeff_beta)
    for spin, coeff in (("alpha", mo_coeff_a), ("beta", mo_coeff_b)):
        if coeff.ndim != 2:
            raise ValueError(f"init_mo_coeff_{spin} must be a two-dimensional matrix for UKS.")
    mo_energy_a = core_mo_energy if init_mo_energy_alpha is None else jnp.asarray(init_mo_energy_alpha)
    mo_energy_b = core_mo_energy if init_mo_energy_beta is None else jnp.asarray(init_mo_energy_beta)

    mo_occ_a = (_default_spin_mo_occ(nao, nalpha, h.dtype) if init_mo_occ_alpha is None
                else _validate_spin_occ(init_mo_occ_alpha, nao=nao, nelec=nalpha, label="alpha"))
    mo_occ_b = (_default_spin_mo_occ(nao, nbeta, h.dtype) if init_mo_occ_beta is None
                else _validate_spin_occ(init_mo_occ_beta, nao=nao, nelec=nbeta, label="beta"))

    density_a = _validate_density_matrix(
        init_density_alpha,
        nao=nao,
        dtype=h.dtype,
        label="init_density_alpha",
        method="UKS",
    )
    density_b = _validate_density_matrix(
        init_density_beta,
        nao=nao,
        dtype=h.dtype,
        label="init_density_beta",
        method="UKS",
    )
    if density_a is None:
        density_a = _build_density_from_occ(mo_coeff_a, mo_occ_a)
    if density_b is None:
        density_b = _build_density_from_occ(mo_coeff_b, mo_occ_b)

    if bound_xc is None:
        alpha_scalar = rsh.default_sr_hf_fraction if rsh is not None else float(hybrid_coeff(cfg.xc_spec))
        alpha = jnp.asarray(alpha_scalar, dtype=h.dtype)
    else:
        alpha = None
        alpha_scalar = float(jnp.asarray(getattr(bound_xc, "exact_exchange_fraction", 0.0)))

    if bound_xc is None:
        grid_ao = _prepare_spin_grid(
            grid_ao, cfg, xc_kind, h, direct_basis,
            (s, eri, eri_lr, ao, ao_deriv1, density_a, density_b, mo_coeff_a, mo_coeff_b),
            df_factors=df_factors_arr, df_factors_lr=df_factors_lr, density_dtype=density_a.dtype,
            with_k=rsh is not None or abs(alpha_scalar) > 1e-14,
        )

    (density_spin, coeff_spin, energy_spin, fock_a, fock_b, energy, xc_energy,
     converged_arr, cycles_arr, diagnostics) = _run_uks_iterations(
        s=s, h=h, x=x, eri=eri, eri_lr=eri_lr, df_factors_arr=df_factors_arr,
        df_factors_lr=df_factors_lr,
        direct_basis=direct_basis, enuc=enuc, alpha=alpha, cfg=cfg, xc_kind=xc_kind,
        ao=ao, ao_deriv1=ao_deriv1, weights=weights, grid_ao=grid_ao, rsh=rsh,
        nalpha=nalpha, nbeta=nbeta, dispersion_energy=dispersion_energy,
        density_spin=jnp.stack((density_a, density_b)),
        mo_coeff_spin=jnp.stack((mo_coeff_a, mo_coeff_b)),
        mo_energy_spin=jnp.stack((mo_energy_a, mo_energy_b)),
        mo_occ_spin=jnp.stack((mo_occ_a, mo_occ_b)), bound_xc=bound_xc,
        molecule_template=molecule_template if bound_xc is not None else None,
    )
    density_a, density_b = density_spin
    mo_coeff_a, mo_coeff_b = coeff_spin
    mo_energy_a, mo_energy_b = energy_spin
    traceable_inputs = _contains_jax_tracer((converged_arr, cycles_arr))
    converged = bool(converged_arr) if not traceable_inputs else converged_arr
    cycles = int(cycles_arr) if not traceable_inputs else cycles_arr

    result_type = _RecordedUKSResult if cfg.record_history else UKSResult
    return result_type(
        **diagnostics,
        converged=converged,
        total_energy=_host_float_unless_traced(energy),
        electronic_energy=_host_float_unless_traced(energy - enuc - (0. if dispersion_energy is None else dispersion_energy)),
        nuclear_repulsion=_host_float_unless_traced(enuc),
        xc_energy=_host_float_unless_traced(xc_energy),
        exact_exchange_fraction=float(alpha_scalar),
        mo_energy_alpha=mo_energy_a,
        mo_energy_beta=mo_energy_b,
        mo_coeff_alpha=mo_coeff_a,
        mo_coeff_beta=mo_coeff_b,
        mo_occ_alpha=mo_occ_a,
        mo_occ_beta=mo_occ_b,
        density_matrix_alpha=density_a,
        density_matrix_beta=density_b,
        fock_matrix_alpha=fock_a,
        fock_matrix_beta=fock_b,
        overlap_matrix=s,
        hcore_matrix=h,
        cycles=cycles,
        range_separated_coefficients=None if rsh is None else rsh.to_range_separated_hybrid_coefficients(),
        dispersion_energy=dispersion_energy,
    )


@_spin_program("cfg", "xc_kind", "rsh", "nalpha", "nbeta")
def _run_uks_iterations(
    *, s, h, x, eri, eri_lr, df_factors_arr, df_factors_lr, direct_basis, enuc, alpha, cfg,
    xc_kind, ao, ao_deriv1, weights, grid_ao, rsh, nalpha, nbeta, dispersion_energy,
    density_spin, mo_coeff_spin, mo_energy_spin, mo_occ_spin, bound_xc, molecule_template,
):
    mo_occ_a, mo_occ_b = mo_occ_spin
    if direct_basis is not None and (cfg.jk_backend == "direct" or cfg.only_dfj):
        from ..integrals.backends.native.jk import _prepare_direct_basis
        direct_basis = _prepare_direct_basis(direct_basis)

    def eval_state(
        density_a_arg: Array,
        density_b_arg: Array,
        mo_coeff_a_arg: Array,
        mo_coeff_b_arg: Array,
        mo_energy_a_arg: Array,
        mo_energy_b_arg: Array,
        jk_matrices=None, prepared_xc=None,
    ) -> tuple[Array, Array, Array, Array]:
        return _raw_fock_and_energy_for_state(
            density_a=density_a_arg,
            density_b=density_b_arg,
            mo_coeff_a=mo_coeff_a_arg,
            mo_coeff_b=mo_coeff_b_arg,
            mo_occ_a=mo_occ_a,
            mo_occ_b=mo_occ_b,
            mo_energy_a=mo_energy_a_arg,
            mo_energy_b=mo_energy_b_arg,
            ao=ao,
            ao_deriv1=ao_deriv1,
            weights=weights,
            h=h,
            eri=eri,
            df_factors=df_factors_arr if cfg.jk_backend == "df" else None, df_factors_lr=df_factors_lr,
            enuc=enuc,
            alpha=alpha,
            cfg=cfg,
            xc_kind=xc_kind,
            overlap=s,
            bound_xc=bound_xc,
            molecule_template=molecule_template,
            eri_lr=eri_lr,
            dispersion_energy=dispersion_energy,
            direct_basis=direct_basis if cfg.jk_backend == "direct" or cfg.only_dfj else None,
            grid_ao=grid_ao, nocc_a=nalpha, nocc_b=nbeta, jk_matrices=jk_matrices,
            prepared_xc=prepared_xc,
        )

    incremental = direct_basis is not None and (cfg.jk_backend == "direct" or cfg.only_dfj)

    def evaluate_plain(density_spin, mo_coeff_spin, mo_energy_spin, previous):
        energy, xc, fa, fb = eval_state(*density_spin, *mo_coeff_spin, *mo_energy_spin)
        return energy, jnp.stack([fa, fb]), (xc, (), jnp.asarray(True))

    def prepare_xc(dm, coeff, energies):
        return _unrestricted_xc_energy_and_matrices(
            density_a=dm[0], density_b=dm[1], ao=ao, ao_deriv1=ao_deriv1,
            weights=weights, cfg=cfg, xc_kind=xc_kind, grid_ao=grid_ao,
            compute_potential=True, mo_coeff_a=coeff[0], mo_coeff_b=coeff[1],
            mo_occ_a=mo_occ_a, mo_occ_b=mo_occ_b, nocc_a=nalpha, nocc_b=nbeta)

    def evaluate_incremental(density_spin, mo_coeff_spin, mo_energy_spin, previous, prepared_xc=None):
        from ..integrals.backends.native.jk import NativeDirectBasis
        delta = density_spin if previous is None else density_spin - previous.density
        # Dynamic S selects the subset; native rules handle its indicator response.
        screen = (delta if previous is not None
                  and type(direct_basis) is NativeDirectBasis and cfg.direct_scf_tol > 0 else None)
        _, *matrices = _spin_jk_matrices(eri, delta[0], delta[1],
            df_factors=df_factors_arr if cfg.only_dfj else None,
            with_k=(bound_xc is not None or rsh is not None or abs(float(hybrid_coeff(cfg.xc_spec))) > 1e-14),
            direct_basis=direct_basis, direct_scf_tol=cfg.direct_scf_tol,
            direct_scf_workers=cfg.direct_scf_workers, only_dfj=cfg.only_dfj,
            rsh_coefficients=rsh.to_range_separated_hybrid_coefficients() if rsh is not None else None,
            screen_density=screen)
        if previous is not None:
            matrices = [current + last for current, last in zip(matrices, previous.aux[1])]
        matrices = tuple(matrices)
        energy, xc, fa, fb = eval_state(*density_spin, *mo_coeff_spin, *mo_energy_spin,
                                       jk_matrices=matrices, prepared_xc=prepared_xc)
        return energy, jnp.stack([fa, fb]), (xc, matrices, jnp.asarray(previous is None))

    evaluator = evaluate_incremental if incremental else evaluate_plain
    seed = evaluator(density_spin, mo_coeff_spin, mo_energy_spin, None)

    def fock_builder(density_spin: Array, mo_coeff_spin: Array, mo_energy_spin: Array) -> tuple[Array, Array, Array]:
        energy, raw_fock, _ = seed
        effective = raw_fock + jnp.asarray(cfg.level_shift, dtype=h.dtype) * s
        return effective, raw_fock, energy

    (
        density_spin,
        mo_coeff_spin,
        mo_energy_spin,
        raw_fock_spin,
        converged_arr,
        cycles_arr,
        _rms_history,
        _selected_cycle,
        _best_cycle,
        _selected_rms,
        _best_rms,
        selected_state,
        *record,
    ) = run_unrestricted_scf(
        fock_builder=fock_builder,
        density_spin=density_spin,
        mo_coeff_spin=mo_coeff_spin,
        mo_occ_spin=mo_occ_spin,
        mo_energy_spin=mo_energy_spin,
        overlap=s,
        max_cycle=int(cfg.max_cycle),
        damping=float(cfg.damping),
        conv_tol=float(cfg.conv_tol),
        conv_tol_density=float(cfg.conv_tol_density),
        conv_tol_grad=float(cfg.conv_tol_grad),
        orthogonalization_eps=float(cfg.orthogonalization_eps),
        convergence_metric=str(cfg.convergence_metric),
        level_shift=float(cfg.level_shift),
        iterate_selection="best_rms",
        orthogonalizer=x, state_evaluator=evaluator,
        prepare=prepare_xc if incremental and bound_xc is None else None,
        initial_aux=seed[2], refresh_on_convergence=incremental, return_state=True,
        record_history=cfg.record_history, cycle_observer=cfg.cycle_observer,
        _numerical_seed=cfg._numerical_seed,
    )
    density_a, density_b = density_spin[0], density_spin[1]
    mo_coeff_a, mo_coeff_b = mo_coeff_spin[0], mo_coeff_spin[1]
    mo_energy_a, mo_energy_b = mo_energy_spin[0], mo_energy_spin[1]
    fock_a, fock_b = raw_fock_spin[0], raw_fock_spin[1]
    bound_shift = bound_xc is not None and cfg.level_shift != 0.0
    if bound_shift:
        # Bound callbacks may use eps independently: preserve the historical
        # raw-Fock correction before their required final energy/potential call.
        mo_energy_a = jnp.diag(mo_coeff_a.T @ fock_a @ mo_coeff_a)
        mo_energy_b = jnp.diag(mo_coeff_b.T @ fock_b @ mo_coeff_b)
    def full_selected(_):
        return eval_state(density_a, density_b, mo_coeff_a, mo_coeff_b, mo_energy_a, mo_energy_b)
    cached = (selected_state.energy, selected_state.aux[0], fock_a, fock_b)
    fresh = selected_state.aux[2]
    if bound_shift:
        energy, xc_energy, fock_a, fock_b = full_selected(None)
    elif not incremental:
        energy, xc_energy, fock_a, fock_b = cached
    elif isinstance(fresh, jax.core.Tracer):
        energy, xc_energy, fock_a, fock_b = jax.lax.cond(fresh, lambda _: cached, full_selected, None)
    else:
        energy, xc_energy, fock_a, fock_b = cached if bool(fresh) else full_selected(None)
    if cfg.level_shift != 0.0 and not bound_shift:
        # Report expectations of the selected raw Fock, retaining its branch.
        mo_energy_a = jnp.diag(mo_coeff_a.T @ fock_a @ mo_coeff_a)
        mo_energy_b = jnp.diag(mo_coeff_b.T @ fock_b @ mo_coeff_b)
    return (density_spin, mo_coeff_spin, (mo_energy_a, mo_energy_b), fock_a,
            fock_b, energy, xc_energy, converged_arr, cycles_arr, record[0] if record else {})
