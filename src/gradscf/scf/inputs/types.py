"""Integral and grid payloads consumed by restricted and unrestricted SCF."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Literal
from jaxtyping import Array
from gradscf.integrals.basis import CartesianBasis

GeometryGradPolicy = Literal["analytic", "error"]

_SCF_KERNEL_FIELDS = (
    "overlap", "hcore", "eri", "nuclear_repulsion", "ao", "ao_deriv1",
    "grid_weights", "df_factors",
)
_RKS_KERNEL_FIELDS = _SCF_KERNEL_FIELDS + (
    "eri_pair_matrix", "nelectron", "direct_basis", "init_density",
    "init_mo_coeff", "init_mo_occ", "init_mo_energy",
)
_UKS_KERNEL_FIELDS = _SCF_KERNEL_FIELDS + (
    "nalpha", "nbeta", "init_density_alpha", "init_density_beta",
    "init_mo_coeff_alpha", "init_mo_coeff_beta", "init_mo_occ_alpha", "init_mo_occ_beta",
    "init_mo_energy_alpha", "init_mo_energy_beta",
)


def validate_df_omega(inputs, config):
    """An LR fit belongs to one static erf range, independently of its rank."""
    omega = inputs.df_omega
    has_lr = inputs.df_factors_lr is not None
    if has_lr or omega is not None:
        if (not has_lr or inputs.df_factors is None or isinstance(omega, bool)
                or not isinstance(omega, Real) or not isfinite(omega) or omega <= 0.):
            raise ValueError("Range-separated RI requires both factor tables and a positive df_omega.")
    if config is None:
        return
    from ..rsh import rsh_preset

    preset = (rsh_preset(config.xc_spec) if config.jk_backend == "df"
              and not getattr(config, "only_dfj", False) else None)
    if omega != (None if preset is None else preset.default_omega):
        raise ValueError("RI df_omega differs from the requested SCF exchange operator.")


def _scf_kernel_kwargs(inputs, names, config) -> dict[str, Any]:
    validate_df_omega(inputs, config)
    kwargs = {name: getattr(inputs, name) for name in names}
    if inputs.df_factors_lr is not None:
        kwargs["df_factors_lr"] = inputs.df_factors_lr
    if inputs.grid_ao is not None:
        kwargs["grid_ao"] = inputs.grid_ao
    if inputs.eri_lr is not None or inputs.dispersion_energy is not None:
        kwargs.update(eri_lr=inputs.eri_lr, dispersion_energy=inputs.dispersion_energy)
    return kwargs


@dataclass(frozen=True)
class RKSIntegralInputs:
    """AO integrals, grid data, and JK data required by the RKS SCF kernel."""

    basis: CartesianBasis
    overlap: Array
    hcore: Array
    eri: Array | None
    eri_pair_matrix: Array | None
    df_factors: Array | None
    direct_basis: CartesianBasis | None
    nelectron: int
    nuclear_repulsion: float | Array
    coords: Array
    grid_weights: Array
    ao: Array
    ao_deriv1: Array
    ao_laplacian: Array | None
    dipole_integrals: Array | None
    init_density: Array | None = None
    init_mo_coeff: Array | None = None
    init_mo_occ: Array | None = None
    init_mo_energy: Array | None = None
    molecule_charge: int = 0
    geometry_is_traced: bool = False
    integral_backend: str = "libcint"
    grid_ao_backend: str = "jax"
    eri_lr: Array | None = None
    dispersion_energy: Array | None = None
    grid_ao: Any | None = None
    ao_transform: Array | None = None
    df_factors_lr: Array | None = None
    df_omega: float | None = None

    def as_rks_kwargs(self, *, config=None) -> dict[str, Any]:
        """Return keyword arguments accepted by run_rks_from_integrals."""
        return _scf_kernel_kwargs(self, _RKS_KERNEL_FIELDS, config)

    def response_eri_pair_matrix(self) -> Array | None:
        """Return packed AO-pair ERI data for response assembly when available."""

        if self.eri_pair_matrix is not None:
            return self.eri_pair_matrix
        if self.direct_basis is not None:
            if hasattr(self.direct_basis,'response_eri_pair_matrix'):
                return self.direct_basis.response_eri_pair_matrix()
            raise NotImplementedError('This libcint direct provider exposes AO actions or selected blocks, not packed ERIs.')
        return None


@dataclass(frozen=True)
class UKSIntegralInputs:
    """AO/grid data for UKS, with full/packed ERIs or an AO J/K provider."""

    basis: CartesianBasis
    overlap: Array
    hcore: Array
    eri: Array
    nalpha: int
    nbeta: int
    nuclear_repulsion: float | Array
    coords: Array
    grid_weights: Array
    ao: Array
    ao_deriv1: Array
    ao_laplacian: Array | None
    dipole_integrals: Array | None
    df_factors: Array | None = None
    direct_basis: Any | None = None
    init_density_alpha: Array | None = None
    init_density_beta: Array | None = None
    init_mo_coeff_alpha: Array | None = None
    init_mo_coeff_beta: Array | None = None
    init_mo_occ_alpha: Array | None = None
    init_mo_occ_beta: Array | None = None
    init_mo_energy_alpha: Array | None = None
    init_mo_energy_beta: Array | None = None
    total_electrons: int = 0
    molecule_charge: int = 0
    geometry_is_traced: bool = False
    integral_backend: str = "libcint"
    grid_ao_backend: str = "jax"
    eri_lr: Array | None = None
    dispersion_energy: Array | None = None
    grid_ao: Any | None = None
    ao_transform: Array | None = None
    df_factors_lr: Array | None = None
    df_omega: float | None = None

    def as_uks_kwargs(self, *, config=None) -> dict[str, Any]:
        """Return keyword arguments accepted by run_uks_from_integrals."""
        kwargs = _scf_kernel_kwargs(self, _UKS_KERNEL_FIELDS, config)
        if self.direct_basis is not None:
            kwargs["direct_basis"] = self.direct_basis
        return kwargs
