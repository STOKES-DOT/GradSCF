from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp

from .._memory import DEFAULT_MAX_MEMORY_MB, validate_memory_mb
from ._pytree import pytree_dataclass


def _evaluate_grid_density(
    rdm1: jnp.ndarray,
    ao: jnp.ndarray,
    grid_ao: Any | None,
    *,
    spin_resolved: bool,
) -> jnp.ndarray:
    """Contract a spin-stacked density on dense AO values or streamed blocks."""
    subscripts = "spq,rp,rq->rs" if spin_resolved else "spq,rp,rq->r"

    def contract(values, *_):
        return jnp.einsum(subscripts, rdm1, values, values)

    if grid_ao is not None:
        return grid_ao.map(contract, deriv=0)
    return contract(ao)


@pytree_dataclass()
@dataclass(frozen=True)
class QuadratureGrid:
    """Minimal quadrature grid container used by the TDDFT modules."""

    weights: jnp.ndarray
    coords: jnp.ndarray | None = None


@pytree_dataclass(
    static_fields=(
        "nocc",
        "scf_converged",
        "runtime_scf_backend",
        "runtime_scf_options",
        "hfx_nu_api",
        "response_df_metadata",
        "range_separated_coefficients",
        "df_omega",
        "xc_density_floor",
        "xc_spec",
        "max_memory",
    )
)
@dataclass(frozen=True)
class RestrictedMolecule:
    """Minimal restricted molecule container used across GradSCF."""

    ao: jnp.ndarray
    grid: QuadratureGrid
    dipole_integrals: jnp.ndarray
    rep_tensor: jnp.ndarray
    mo_coeff: jnp.ndarray
    mo_occ: jnp.ndarray
    mo_energy: jnp.ndarray
    rdm1: jnp.ndarray
    h1e: jnp.ndarray
    nuclear_repulsion: float
    atom_coords: jnp.ndarray | None = None
    atom_charges: jnp.ndarray | None = None
    overlap_matrix: jnp.ndarray | None = None
    ao_deriv1: jnp.ndarray | None = None
    ao_laplacian: jnp.ndarray | None = None
    mf_energy: float | None = None
    exact_exchange_fraction: float = 0.0
    nocc: int | None = None
    hfx_omega_values: jnp.ndarray | None = None
    hfx_local: jnp.ndarray | None = None
    hfx_fxx: jnp.ndarray | None = None
    hfx_nu: jnp.ndarray | None = None
    hfx_nu_api: Any | None = None
    pt2_local: jnp.ndarray | None = None
    pt2_fock_response: jnp.ndarray | None = None
    neural_xc_grid_payload: Any | None = None
    scf_initial_density: jnp.ndarray | None = None
    df_factors: jnp.ndarray | None = None
    response_df_factors_j: jnp.ndarray | None = None
    response_df_factors_k: jnp.ndarray | None = None
    response_df_metadata: Any | None = None
    eri_pair_matrix: jnp.ndarray | None = None
    eri_ovov: jnp.ndarray | None = None
    eri_ovvo: jnp.ndarray | None = None
    eri_oovv: jnp.ndarray | None = None
    scf_converged: bool | None = None
    scf_cycles: int | None = None
    runtime_scf_backend: str | None = None
    runtime_scf_options: Any | None = None
    eri_lr: jnp.ndarray | None = None
    dispersion_energy: jnp.ndarray | None = None
    range_separated_coefficients: tuple[float, float, float] | None = None
    xc_density_floor: float = 1e-12
    xc_spec: str | None = None
    # Optional real AO Fock matrix for noncanonical restricted TD response.
    # A dynamic pytree leaf: occupied/virtual projections retain input AD.
    # None preserves the canonical mo_energy-difference contract.
    fock_matrix: jnp.ndarray | None = None
    # Optional native AO J/K action. Its plan is static and its basis
    # parameters are dynamic pytree leaves; no ERI array is required.
    direct_basis: Any | None = None
    grid_ao: Any | None = None
    max_memory: float = field(default=DEFAULT_MAX_MEMORY_MB, kw_only=True)
    df_factors_lr: jnp.ndarray | None = field(default=None, kw_only=True)
    df_omega: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "max_memory", validate_memory_mb(self.max_memory))

    def density(self) -> jnp.ndarray:
        """Return spin-resolved density with shape (ngrids, 2)."""
        return _evaluate_grid_density(self.rdm1, self.ao, self.grid_ao, spin_resolved=True)


@pytree_dataclass(
    static_fields=(
        "nocc_alpha",
        "nocc_beta",
        "xc_spec",
        "range_separated_coefficients",
        "df_omega",
        "scf_converged",
        "runtime_scf_backend",
        "runtime_scf_options",
        "hfx_nu_api",
        "max_memory",
    )
)
@dataclass(frozen=True)
class UnrestrictedMolecule:
    """Minimal unrestricted molecule container used across GradSCF."""

    ao: jnp.ndarray
    grid: QuadratureGrid
    dipole_integrals: jnp.ndarray
    rep_tensor: jnp.ndarray
    mo_coeff: jnp.ndarray
    mo_occ: jnp.ndarray
    mo_energy: jnp.ndarray
    rdm1: jnp.ndarray
    h1e: jnp.ndarray
    nuclear_repulsion: float
    atom_coords: jnp.ndarray | None = None
    atom_charges: jnp.ndarray | None = None
    overlap_matrix: jnp.ndarray | None = None
    ao_deriv1: jnp.ndarray | None = None
    ao_laplacian: jnp.ndarray | None = None
    mf_energy: float | None = None
    exact_exchange_fraction: float = 0.0
    nocc_alpha: int | None = None
    nocc_beta: int | None = None
    hfx_omega_values: jnp.ndarray | None = None
    hfx_local: jnp.ndarray | None = None
    hfx_fxx: jnp.ndarray | None = None
    hfx_nu: jnp.ndarray | None = None
    hfx_nu_api: Any | None = None
    pt2_local: jnp.ndarray | None = None
    pt2_fock_response: jnp.ndarray | None = None
    scf_initial_density: jnp.ndarray | None = None
    df_factors: jnp.ndarray | None = None
    scf_converged: bool | None = None
    scf_cycles: int | None = None
    runtime_scf_backend: str | None = None
    runtime_scf_options: Any | None = None
    eri_lr: jnp.ndarray | None = None
    dispersion_energy: jnp.ndarray | None = None
    range_separated_coefficients: tuple[float, float, float] | None = None
    fock_matrix: jnp.ndarray | None = None
    xc_spec: str | None = None
    # The same spatial AO provider serves both spin densities. Its topology
    # is static; numerical basis parameters remain dynamic PyTree leaves.
    direct_basis: Any | None = None
    grid_ao: Any | None = None
    max_memory: float = field(default=DEFAULT_MAX_MEMORY_MB, kw_only=True)
    df_factors_lr: jnp.ndarray | None = field(default=None, kw_only=True)
    df_omega: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "max_memory", validate_memory_mb(self.max_memory))

    @property
    def eri_pair_matrix(self):
        """Native ground-state assembly stores s4 directly in rep_tensor."""
        return self.rep_tensor if self.rep_tensor.ndim==2 else None

    def density(self) -> jnp.ndarray:
        """Return spin-summed density with shape (ngrids,)."""
        return _evaluate_grid_density(self.rdm1, self.ao, self.grid_ao, spin_resolved=False)


__all__ = [
    "QuadratureGrid",
    "RestrictedMolecule",
    "UnrestrictedMolecule",
]
