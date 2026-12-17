"""Restricted open-shell Hartree-Fock using the shared Roothaan SCF solver."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import jax.numpy as jnp
from jaxtyping import Array

from gradscf.integrals.basis import CartesianBasis
from gradscf.integrals import build_hcore, eri_tensor, overlap_matrix
from .rhf import nuclear_repulsion_energy
from .iteration import _HistoryFields
from .roks import ROKS, ROKSConfig, ROKSResult, run_roks_from_integrals


@dataclass(frozen=True)
class ROHFConfig(ROKSConfig):
    """Restricted open-shell HF controls with exact exchange fixed to one."""

    xc_spec: str = field(default="hf", init=False)


@dataclass(frozen=True)
class ROHFResult(ROKSResult):
    """ROHF common orbitals and spin densities; semilocal XC energy is zero."""


@dataclass(frozen=True)
class _RecordedROHFResult(ROHFResult, _HistoryFields):
    """ROHF result retaining the optional ROKS scan diagnostics."""


def run_rohf_from_integrals(
    *, overlap: Array, hcore: Array, eri: Array | None = None, nalpha: int, nbeta: int,
    nuclear_repulsion: float | Array, init_density_alpha: Array | None = None,
    init_density_beta: Array | None = None, init_mo_coeff: Array | None = None,
    config: ROHFConfig | None = None, direct_basis: Any | None = None,
    df_factors: Array | None = None,
) -> ROHFResult:
    """Run grid-free ROHF with real AO integrals, RI factors or direct J/K."""

    cfg = ROHFConfig() if config is None else config
    if cfg.xc_spec != "hf":
        raise ValueError("ROHF requires xc_spec='hf'.")
    h = jnp.asarray(hcore)
    result = run_roks_from_integrals(
        overlap=overlap, hcore=h, eri=eri, nalpha=nalpha, nbeta=nbeta,
        nuclear_repulsion=nuclear_repulsion,
        ao=jnp.zeros((0, h.shape[0]), dtype=h.dtype),
        ao_deriv1=jnp.zeros((4, 0, h.shape[0]), dtype=h.dtype),
        grid_weights=jnp.zeros((0,), dtype=h.dtype),
        init_density_alpha=init_density_alpha, init_density_beta=init_density_beta,
        init_mo_coeff=init_mo_coeff, config=cfg, direct_basis=direct_basis,
        df_factors=df_factors,
    )
    result_type = _RecordedROHFResult if cfg.record_history else ROHFResult
    return result_type(**{f.name: getattr(result, f.name) for f in fields(result)})


def run_rohf(
    *, basis: CartesianBasis, nalpha: int, nbeta: int,
    nuclear_repulsion: float | Array | None = None, config: ROHFConfig | None = None,
) -> ROHFResult:
    """Run Cartesian ROHF using a full ERI array or a direct J/K provider."""

    if config is not None and config.jk_backend == "df":
        raise ValueError("Use ROHF(mol).density_fit() or supply df_factors to run_rohf_from_integrals.")
    direct = None
    if config is not None and config.jk_backend == "direct":
        from gradscf.integrals.libcint import bind_cartesian
        direct = bind_cartesian(basis).direct()
    enuc = (nuclear_repulsion_energy(basis.atom_coords, basis.atom_charges)
            if nuclear_repulsion is None else nuclear_repulsion)
    return run_rohf_from_integrals(
        overlap=overlap_matrix(basis), hcore=build_hcore(basis),
        eri=None if direct is not None else eri_tensor(basis), direct_basis=direct,
        nalpha=nalpha, nbeta=nbeta, nuclear_repulsion=enuc, config=config,
    )


@dataclass
class ROHF(ROKS):
    """Restricted open-shell Hartree-Fock facade with common spatial orbitals."""

    xc: str = field(default="hf", init=False)

    def _config(self) -> ROHFConfig:
        if self.xc != "hf":
            raise ValueError("ROHF requires xc='hf'; use ROKS for a DFT functional.")
        return ROHFConfig(df_max_rank=self.df_max_rank, **self._molecular_controls())
