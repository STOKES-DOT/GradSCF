from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp

from .._memory import DEFAULT_MAX_MEMORY_MB, is_large_ao, validate_memory_mb
from ..data.molecule import MoleculeSpec, parse_molecule_spec
from ..integrals.basis import BasisTopology
from ..integrals.basis.data import load_basis_from_snapshot
from ..io._hooks import cycle_observer, recorded, recording
from ..integrals.basis.cartesian import DEFAULT_GRID_MAX_L
from ..tools.jax_runtime import configure_jax_persistent_cache
from .builders import (
    build_restricted_reference_from_facade,
    build_restricted_scf_result_from_facade,
    complete_restricted_response_inputs,
    build_unrestricted_reference_from_facade,
    build_unrestricted_scf_result_from_facade,
    _build_restricted_reference,
    _build_unrestricted_reference,
    _response_needs_laplacian,
    _validate_unrestricted_reference_result,
)
from .core import _contains_jax_tracer, _build_density_from_occ, _cache_signature
from gradscf.scf.inputs.assembly import build_rks_integral_inputs
from .execution import ExecutionPlan
from .rks import RKSConfig, RKSResult, run_rks_from_integrals
from .uks import UKSConfig, UKSResult


_SCF_RESULT_FIELDS = (
    '_last_record',
    'reference', 'scf_result', '_scf_inputs', '_cached_scf_key', '_cached_response_key', '_cached_orbital_key',
    'e_tot', 'mo_energy', 'mo_coeff', 'mo_occ', 'cycles', 'converged',
)
_MolecularKS = TypeVar("_MolecularKS", bound="_BaseKS")


class _DefaultJK(str):
    """Keep the implicit choice distinguishable across dataclass replacements."""


def _shell_nao(shells, cart):
    # Static shell shapes only. Never convert traced exponents or coefficients.
    return BasisTopology(tuple(int(s[0]) for s in shells),
                         tuple(len(s)-1 for s in shells),
                         tuple(len(s[1])-1 for s in shells), (), cart).nao


@lru_cache(maxsize=256)
def _named_nao(name, symbol, cart):
    return _shell_nao(load_basis_from_snapshot(name, symbol), cart)


@lru_cache(maxsize=32)
def _text_symbols(atom):
    return parse_molecule_spec(atom).symbols


def _physical_nao(mol):
    if isinstance(mol.atom, str):
        symbols = _text_symbols(mol.atom)
    elif isinstance(mol.atom, MoleculeSpec):
        symbols = mol.atom.symbols
    else:
        symbols = (str(symbol).strip().capitalize() for symbol, _ in mol.atom)
    nao = 0
    for symbol, count in Counter(symbols).items():
        basis = mol.basis[symbol] if isinstance(mol.basis, dict) else mol.basis
        size = (_named_nao(basis, symbol, mol.cart) if isinstance(basis, str)
                else _shell_nao(basis, mol.cart))
        nao += count * size
    return nao


def _fresh_scf_like(source, target, **overrides):
    """Copy compatible SCF input controls, never solved-state payloads."""
    options = {f.name: getattr(source, f.name) for f in fields(target)
               if f.init and f.name not in _SCF_RESULT_FIELDS and hasattr(source, f.name)}
    options.update(overrides)
    return target(**options)


@dataclass(frozen=True, eq=False)
class _DeviceOrbital:
    """Keep an immutable JAX array as its own snapshot, without a host copy."""
    value: jax.Array

    def __eq__(self, other):
        if not isinstance(other, _DeviceOrbital):
            return False
        a, b = self.value, other.value
        if a is b:
            return True
        if a.device != b.device or a.shape != b.shape or a.dtype != b.dtype:
            return False
        return bool(jnp.array_equal(a.view(jnp.uint8), b.view(jnp.uint8)))

    __hash__ = None


@dataclass
class _BaseKS:
    mol: Any
    xc: Any = "pbe"
    # External Functional parameters stay explicit and participate in freshness.
    params: Any | None = field(default=None, kw_only=True)
    conv_tol: float = 1e-10
    conv_tol_density: float = 1e-8
    conv_tol_grad: float = 1e-7
    max_cycle: int = 80
    damp: float = 0.0
    level_shift: float = 0.0
    grids_level: int = 0
    max_l: int = DEFAULT_GRID_MAX_L
    geometry_grad_policy: Literal["analytic", "error"] = "analytic"
    grid_ao_backend: Literal["jax"] = "jax"
    grid_block_size: int = 0
    grid_max_memory: float | None = None
    grid_screen_tol: float = 0.
    max_memory: float = field(default=DEFAULT_MAX_MEMORY_MB, kw_only=True)
    execution_device: Literal["auto", "cpu", "gpu", "hybrid"] = "auto"
    strict_gpu: bool = field(default=False, kw_only=True)
    max_gpu_memory: float | None = field(default=None, kw_only=True)
    integral_storage: Literal["auto", "device", "packed", "host"] = field(default="auto", kw_only=True)
    init_guess: Any = "hcore"
    chkfile: str | None = None
    output: Any = field(default=None, kw_only=True, repr=False)
    verbose: int | None = field(default=None, kw_only=True)
    sap_basis: Any | None = None
    init_guess_chkfile_project: bool | None = None
    jax_compilation_cache_dir: str | None = None
    jax_persistent_cache_min_compile_time_secs: float = 0.0
    jax_persistent_cache_min_entry_size_bytes: int = 0

    e_tot: Any | None = None
    converged: bool | None = None
    mo_energy: Any | None = None
    mo_coeff: Any | None = None
    mo_occ: Any | None = None
    cycles: int | None = None
    reference: Any | None = None
    scf_result: Any | None = field(default=None,init=False,repr=False)
    _scf_inputs: Any | None = field(default=None,init=False,repr=False)
    _cached_scf_key: Any | None = field(default=None,init=False,repr=False)
    _cached_response_key: Any | None = field(default=None,init=False,repr=False)
    _cached_orbital_key: Any | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.max_memory = validate_memory_mb(self.max_memory)
        if self.grid_max_memory is not None:
            self.grid_max_memory = validate_memory_mb(self.grid_max_memory, name="grid_max_memory")
        self._resolve_default_jk()

    def _resolve_default_jk(self):
        """Recheck mutable molecule inputs while honoring explicit settings."""
        if isinstance(self.jk_backend, _DefaultJK) and hasattr(self.mol, "atom"):
            if isinstance(self.mol.atom, Iterator):
                self.mol = replace(self.mol, atom=tuple(self.mol.atom))
            self.jk_backend = _DefaultJK("direct" if is_large_ao(_physical_nao(self.mol)) else "full")

    @property
    def execution_plan(self) -> ExecutionPlan:
        """Snapshot the current controls, including later changes to a facade."""
        return ExecutionPlan(self.execution_device, self.max_memory, self.max_gpu_memory,
                             self.integral_storage, self.strict_gpu)

    @property
    def integral_backend(self):
        """Read-only provenance; integral engine selection is not a method option."""
        return "libcint"

    def _orbital_key(self, value):
        from .reference import _array_signature

        if ((self.strict_gpu or self.execution_device == "hybrid")
                and isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer)):
            return _DeviceOrbital(value)
        return _array_signature(value)

    def _orbital_signature(self):
        return tuple(None if value is None else self._orbital_key(value)
                     for value in (self.mo_coeff, self.mo_occ, self.mo_energy))

    def _scf_signature(self, *, spec=None, config=None):
        spec = self._spec() if spec is None else spec
        config = self._config() if config is None else config
        if getattr(config, "record_history", False):
            config = replace(config, record_history=False, cycle_observer=None)
        return _cache_signature((spec, self.mol.basis, self.mol.cart, config, self.xc, self.params, self.grids_level,
            self.max_l, self.integral_backend, self.geometry_grad_policy, self.grid_ao_backend,
            self.init_guess, self.sap_basis, self.init_guess_chkfile_project))

    def density_fit(self: _MolecularKS, auxbasis: str | None = None, *,
                    only_dfj: bool = False) -> _MolecularKS:
        """Use fixed-geometry auxiliary RI with CUDA preparation when available."""
        self.jk_backend = "df"
        self.auxbasis = auxbasis or 'def2-universal-jkfit'
        self.only_dfj = bool(only_dfj)
        return self

    def direct_scf(self: _MolecularKS) -> _MolecularKS:
        self.jk_backend = "direct"
        self.only_dfj = False
        return self

    def _molecular_controls(self):
        self._resolve_default_jk()
        plan = self.execution_plan
        return dict(
            record_history=recording(self),
            cycle_observer=cycle_observer(self),
            max_cycle=self.max_cycle,
            conv_tol=self.conv_tol,
            conv_tol_density=self.conv_tol_density,
            conv_tol_grad=self.conv_tol_grad,
            damping=self.damp,
            level_shift=self.level_shift,
            jk_backend=str(self.jk_backend),
            df_tol=self.df_tol,
            auxbasis=self.auxbasis,
            only_dfj=self.only_dfj,
            direct_scf_tol=self.direct_scf_tol,
            direct_scf_workers=self.direct_scf_workers,
            max_memory=plan.compute_memory, execution_plan=plan,
            grid_block_size=self.grid_block_size,
            grid_max_memory=self.grid_max_memory,
            grid_screen_tol=self.grid_screen_tol,
        )

    def _build_options(self, mol, init_guess, config):
        return dict(mol=mol, xc=config.xc_spec, grids_level=self.grids_level,
            max_l=self.max_l, integral_backend=self.integral_backend,
            geometry_grad_policy=self.geometry_grad_policy, grid_ao_backend=self.grid_ao_backend,
            init_guess=init_guess, chkfile=None, sap_basis=self.sap_basis,
            init_guess_chkfile_project=self.init_guess_chkfile_project)

    def _complete_reference_inputs(self, spec, mol, config, needs_ao_laplacian):
        if self._scf_inputs is not None:
            self._scf_inputs = complete_restricted_response_inputs(
                self._scf_inputs, spec, mol.basis, cart=mol.cart, require_grid=True,
                config=config, grids_level=self.grids_level, max_l=self.max_l,
                needs_ao_laplacian=needs_ao_laplacian,
            )

    def _is_external_xc(self):
        from ..dft.functional import Functional
        return isinstance(self.xc, Functional)

    def _standard_xc_spec(self):
        if self._is_external_xc():
            return "hf"  # Only the initialization uses this standard solver.
        spec = getattr(self.xc, "spec", self.xc)
        if not isinstance(spec, str):
            raise TypeError("xc must be a standard specification, TraditionalXCFunctional, or Functional.")
        return spec

    def _run_external_xc(self):
        """Eager facade over the existing full-energy differentiable SCF solver.

        Training and parameter AD keep using Functional and DifferentiableSCF;
        this facade supplies molecular inputs, status, and the same TD binding.
        """
        from .autodiff import DifferentiableSCF, DifferentiableSCFConfig
        from .energy import XCContribution, unrestricted_energy
        from .uks import _spin_jk_matrices
        from ..dft.derivatives import xc_energy_and_potential_from_density
        from ..dft.functional import Functional
        from ..integrals.backends.native.jk import _selected_jk

        if self.params is None:
            raise ValueError("External XC requires explicit params; use {} for a parameter-free Functional.")
        initial_options = dict(xc="hf", params=None, max_cycle=1)
        if isinstance(self, RKS):
            initial_options.update(compute_local_hfx_features=False, compute_local_hfx_aux=False)
        initializer = _fresh_scf_like(self, type(self), **initial_options)
        spec, config = self._spec(), self._config()
        initial_config = replace(config, max_cycle=1)
        initializer._sync_from_scf_result(initializer._build_scf_result(spec, config=initial_config))
        initial = initializer._build_reference(spec, config=initial_config, needs_ao_laplacian=True)
        self._scf_inputs = initializer._scf_inputs
        initial = self._put_on_requested_device(initial)
        solver = DifferentiableSCF(DifferentiableSCFConfig(
            mode="self_consistent", gradient_mode="implicit", max_cycle=self.max_cycle,
            damping=self.damp, level_shift=self.level_shift, conv_tol_energy=self.conv_tol,
            conv_tol_density=self.conv_tol_density, conv_tol_grad=self.conv_tol_grad,
            eigenvalue_jitter=0., vxc_clip=float("inf")), _retain_coulomb=True)
        state, info = solver.run(initial, self.xc, self.params)
        density_spin = jnp.asarray(state.rdm1)
        direct_basis = getattr(state, "direct_basis", None)
        has_direct = callable(getattr(direct_basis, "get_jk", None))
        factors = getattr(state, "df_factors", None)
        coulomb = getattr(info, "coulomb_matrix", None)
        if has_direct and (coulomb is None or factors is not None):
            # The saved implicit J uses RI when both RI and direct coexist.
            # Keep the facade's direct Coulomb contract for that combination.
            coulomb, _ = _selected_jk(direct_basis, density_spin.sum(axis=0), with_k=False)
        elif coulomb is None:
            eri = getattr(state, "eri_pair_matrix", None)
            if eri is None or not int(jnp.asarray(eri).size):
                eri = state.rep_tensor
            _, coulomb, _, _ = _spin_jk_matrices(
                eri, density_spin[0], density_spin[1],
                df_factors=factors, with_k=False)
        if type(self.xc) is Functional:
            xc = xc_energy_and_potential_from_density(self.params, molecule=state,
                density=density_spin, xc_energy_fn=self.xc.energy_for_density)
            xc_energy, potential_spin = xc.xc_energy, xc.vxc_matrix
        else:
            xc_energy = self.xc.energy_from_molecule(self.params, state)
            potential_spin = self.xc.potential(self.params, state, density_spin)
        total = unrestricted_energy(density_spin, state.h1e, coulomb, jnp.zeros_like(density_spin),
            XCContribution(xc_energy, potential_spin, 0.), nuclear_repulsion=state.nuclear_repulsion)
        restricted = isinstance(self, RKS)
        potential = potential_spin.mean(axis=0) if restricted else potential_spin
        fock = state.h1e+coulomb+potential
        converged = bool(info.converged) and bool(jnp.isfinite(total))
        cycles = int(info.cycles)
        state = replace(state, fock_matrix=fock, mf_energy=total, exact_exchange_fraction=0.,
                        scf_converged=converged, scf_cycles=cycles, xc_spec=None)
        common = dict(converged=converged, total_energy=total,
            electronic_energy=total-state.nuclear_repulsion, nuclear_repulsion=state.nuclear_repulsion,
            xc_energy=xc_energy, exact_exchange_fraction=0., overlap_matrix=state.overlap_matrix,
            hcore_matrix=state.h1e, cycles=cycles)
        if restricted:
            result = RKSResult(**common, mo_coeff=state.mo_coeff[0], mo_occ=2*state.mo_occ[0],
                mo_energy=state.mo_energy[0], density_matrix=density_spin.sum(axis=0), fock_matrix=fock)
            self._sync_from_scf_result(result)
            self.reference = state
        else:
            result = UKSResult(**common, mo_coeff_alpha=state.mo_coeff[0], mo_coeff_beta=state.mo_coeff[1],
                mo_occ_alpha=state.mo_occ[0], mo_occ_beta=state.mo_occ[1],
                mo_energy_alpha=state.mo_energy[0], mo_energy_beta=state.mo_energy[1],
                density_matrix_alpha=density_spin[0], density_matrix_beta=density_spin[1],
                fock_matrix_alpha=fock[0], fock_matrix_beta=fock[1])
            self._sync_from_reference(state)
            self.scf_result = result
        self._cached_scf_key = self._scf_signature(spec=spec, config=config)
        self._cached_response_key = self._response_signature()
        return self.e_tot

    def run(self) -> "_BaseKS":
        self.kernel()
        return self

    @property
    def history(self):
        from ..io.scf import history
        return history(self)

    @property
    def last_record(self):
        """The last recorded summary, independent of the stationarity diagnostics."""
        return getattr(self, "_last_record", None)

    @property
    def timings(self):
        fields = self.last_record.fields if self.last_record is not None else {}
        return {k: v for k, v in fields.items() if k.endswith("_seconds")}

    def save(self, path, *, level="restart"):
        from ..io import save
        return save(path, self, level=level)

    def summary(self):
        from ..io import summary
        return summary(self)

    def make_rdm1(self):
        """Density in the facade convention: total RKS or alpha/beta UKS."""
        if self.mo_coeff is None or self.mo_occ is None:
            raise RuntimeError('Run ground-state SCF before make_rdm1().')
        coefficients, occupations = jnp.asarray(self.mo_coeff), jnp.asarray(self.mo_occ)
        build = _build_density_from_occ if coefficients.ndim == 2 else jax.vmap(_build_density_from_occ)
        return build(coefficients, occupations)

    def TDA(self, **kwargs: Any) -> Any:
        from .. import tdscf

        return tdscf.TDA(self, **kwargs)

    def TDDFT(self, **kwargs: Any) -> Any:
        from .. import tdscf

        return tdscf.TDDFT(self, **kwargs)

    def CIS(self, **kwargs: Any) -> Any:
        from ..ci import CIS

        return CIS(self, **kwargs)

    def CCSD(self, **kwargs: Any) -> Any:
        from ..cc import CCSD

        return CCSD(self, **kwargs)

    def QCISD(self, **kwargs: Any) -> Any:
        from ..cc import QCISD

        return QCISD(self, **kwargs)

    def CISD(self, **kwargs: Any) -> Any:
        from ..ci import CISD

        return CISD(self, **kwargs)

    def CID(self, **kwargs: Any) -> Any:
        from ..ci import CID

        return CID(self, **kwargs)

    def CISDT(self, **kwargs: Any) -> Any:
        from ..ci import CISDT

        return CISDT(self, **kwargs)

    def CISDTQ(self, **kwargs: Any) -> Any:
        from ..ci import CISDTQ

        return CISDTQ(self, **kwargs)

    def nuc_grad_method(self) -> "_NuclearGradient":
        return _NuclearGradient(self)

    def _spec(self) -> MoleculeSpec:
        if not hasattr(self.mol, "to_spec"):
            raise TypeError("SCF facade expects a gradscf.gto.M molecule.")
        return self.mol.to_spec()

    def _sync_from_reference(self, reference: Any) -> None:
        self.reference = reference
        self.e_tot = getattr(reference, "mf_energy", None)
        self.mo_energy = getattr(reference, "mo_energy", None)
        self.mo_coeff = getattr(reference, "mo_coeff", None)
        self.mo_occ = getattr(reference, "mo_occ", None)
        self.cycles = getattr(reference,"scf_cycles",None)
        if self.cycles is None:
            self.cycles = getattr(reference,"cycles",None)
        converged = getattr(reference,"scf_converged",None)
        self.converged = bool(getattr(reference,"converged",True) if converged is None else converged)

        self._cached_orbital_key = self._orbital_signature()

    def _sync_from_scf_result(self, result: Any, *, orbital_device=None) -> None:
        self.scf_result = result
        self.reference = None
        self.e_tot = getattr(result, "total_energy", None)
        if orbital_device is None and self.execution_device != "auto":
            orbital_device = self._response_device()
        if orbital_device is None:
            orbitals = self._result_orbitals(result)
        else:
            # Commit outputs before the caller restores another default device.
            # This also keeps UHF spin stacking next to the solved orbitals.
            with jax.default_device(orbital_device):
                orbitals = jax.device_put(self._result_orbitals(result), orbital_device)
        self.mo_coeff, self.mo_occ, self.mo_energy = orbitals
        self.cycles = getattr(result, "cycles", None)
        self.converged = bool(getattr(result, "converged", True))

        self._cached_orbital_key = self._orbital_signature()

    def _result_orbitals(self, result):
        return tuple(getattr(result, name, None)
                     for name in ("mo_coeff", "mo_occ", "mo_energy"))

    def _reset_scf_result(self):
        for name in _SCF_RESULT_FIELDS:
            setattr(self, name, None)

    def _configure_jax_cache(self) -> None:
        configure_jax_persistent_cache(
            cache_dir=self.jax_compilation_cache_dir,
            min_compile_time_secs=self.jax_persistent_cache_min_compile_time_secs,
            min_entry_size_bytes=self.jax_persistent_cache_min_entry_size_bytes,
        )

    @contextmanager
    def _preparation_inputs(self, spec, config=None, *, restart_density=None):
        """Place live inputs and the solve together without mutating user arrays."""
        config = self._config() if config is None else config
        policy = config.execution_plan or self.execution_plan
        guess = self.init_guess if restart_density is None else restart_density
        if isinstance(guess, str) and guess.lower() == "chkfile":
            from ..io.scf import warm_density
            guess = warm_density(self, spec) if self.scf_result is None else "hcore"
        policy.check_scf(config, guess)
        if policy.strict_gpu and getattr(self, "compute_local_hfx_features", False):
            raise NotImplementedError("Strict GPU cannot evaluate local HFX Rinv features")
        explicit_ri = self.jk_backend == "df" and self.auxbasis is not None
        if policy.mode == "auto" and not explicit_ri:
            yield spec, self.mol, guess
            return
        from ..integrals.molecular.density_fitting import _ri_device

        device = self._response_device()
        if explicit_ri and policy.integral_device == "auto":
            # Preserve legacy preparation on hosts without a CUDA RI extension.
            factors = getattr(self._scf_inputs, "df_factors", None)
            device = getattr(factors, "device", None) or _ri_device(device)

        def put(values):
            return jax.tree_util.tree_map(lambda value: jax.device_put(value, device)
                if isinstance(value, (jax.Array, jax.core.Tracer)) else value, values)
        spec = replace(spec, coords_bohr=put(spec.coords_bohr), charges=put(spec.charges))
        mol = replace(self.mol, basis=put(self.mol.basis))
        with jax.default_device(device):
            yield spec, mol, put(guess)

    def _response_device(self):
        from ..tools.device import resolve_execution_device

        if (self.execution_device == 'auto' and getattr(self, 'jk_backend', None) == 'df'
                and getattr(self, 'auxbasis', None) is not None):
            # Resolve outside preparation so auto follows the caller.
            return jax.config.jax_default_device or jax.devices()[0]
        return resolve_execution_device(self.execution_plan.compute_device)

    def _put_on_requested_device(self, reference: Any) -> Any:
        from ..tools.device import put_molecule_on_device

        device = self._response_device()
        if device is None:
            return reference
        return put_molecule_on_device(reference, device=device)

    def to_reference(self) -> Any:
        """Return reusable AO/grid state from this solved, current SCF source.

        Eager conversion only: reuse solved inputs/orbitals and complete missing
        response data. Never implicitly run an unconverged or stale SCF source.
        """
        from .rsh import reject_rsh_response
        reject_rsh_response(self)
        return self._ensure_reference()

    def _check_reference_source(self, *, allow_unconverged: bool = False, allow_host_ri=False,
                                spec=None, config=None) -> None:
        from .reference import _check_integral_export
        _check_integral_export(self, allow_host_ri=allow_host_ri)
        if self.e_tot is None or (not self.converged and not allow_unconverged):
            raise RuntimeError('Run and converge ground-state SCF before preparing a reference.')
        if self._cached_scf_key is None or self._cached_scf_key != self._scf_signature(spec=spec, config=config):
            raise RuntimeError('Molecule or SCF configuration changed; run kernel() before preparing a reference.')
        if self._cached_orbital_key != self._orbital_signature():
            raise RuntimeError('Orbital state changed; run kernel() before preparing a reference.')

    def _check_response_grid(self, *, config=None):
        from ..dft.xc import xc_type
        if self.grid_screen_tol > 0 and not self._is_external_xc():
            xc_spec = self._standard_xc_spec() if config is None else config.xc_spec
            if xc_type(xc_spec) != 'HF':
                raise NotImplementedError(
                    "Response export for screened XC is not implemented; use grid_screen_tol=0.")

    def _ensure_reference(self) -> Any:
        spec, config = self._spec(), self._config()
        self._check_response_grid(config=config)
        self._check_reference_source(spec=spec, config=config)
        response_key = self._response_signature()
        reference = vars(self).get("reference")
        if reference is not None and response_key == self._cached_response_key:
            return reference
        reference = self._build_reference(spec, config=config)
        reference = self._put_on_requested_device(reference)
        if self.scf_result is None:
            self._sync_from_reference(reference)
        else:
            # The response container stores spin-stacked orbitals. Keep the
            # facade's ground-state layout and status from the original result.
            self.reference = reference
        self._cached_response_key = response_key
        return reference


@dataclass
class RKS(_BaseKS):
    jk_backend: Literal["full", "df", "direct"] = _DefaultJK("full")
    df_tol: float = 1e-10
    df_max_rank: int | None = None
    auxbasis: str | None = None
    only_dfj: bool = False
    direct_scf_tol: float = 0.0
    direct_scf_workers: int = 1
    compute_local_hfx_features: bool = False
    compute_local_hfx_aux: bool = False
    hfx_omega_values: tuple[float, ...] = (0.0, 0.4)
    hfx_chunk_size: int = 512

    def _config(self) -> RKSConfig:
        return RKSConfig(xc_spec=self._standard_xc_spec(), df_max_rank=self.df_max_rank,
                         **self._molecular_controls())

    def _build_reference(self, spec: MoleculeSpec, *, config=None, needs_ao_laplacian=None) -> Any:
        if self.only_dfj:
            raise NotImplementedError("RI-J/direct-K response export is not implemented; SCF energies remain available.")
        config = self._config() if config is None else config
        needs_ao_laplacian = _response_needs_laplacian(config, needs_ao_laplacian)
        device_arrays = (self.execution_device != "auto" or
                         (self.jk_backend == "df" and self.auxbasis is not None))
        with self._preparation_inputs(spec, config) as (spec, mol, init_guess):
            self._complete_reference_inputs(spec, mol, config, needs_ao_laplacian)
            reference = build_restricted_reference_from_facade(
                spec,
                **self._build_options(mol, init_guess, config),
                rks_config=config,
                geometry_is_traced=_contains_jax_tracer(spec),
                compute_local_hfx_features=self.compute_local_hfx_features,
                compute_local_hfx_aux=self.compute_local_hfx_aux,
                hfx_omega_values=self.hfx_omega_values,
                hfx_chunk_size=self.hfx_chunk_size,
                include_dipole_integrals=True,
                reference_builder=_build_restricted_reference,
                scf_inputs=self._scf_inputs,
                scf_result=self.scf_result,
                needs_ao_laplacian=needs_ao_laplacian,
                device_arrays=device_arrays,
            )
        if self._is_external_xc() and self.scf_result is not None:
            reference = replace(reference, fock_matrix=self.scf_result.fock_matrix,
                mf_energy=self.scf_result.total_energy, exact_exchange_fraction=0., xc_spec=None)
        return reference

    def _build_scf_result(self, spec: MoleculeSpec, *, config=None, restart_density=None) -> Any:
        config = self._config() if config is None else config
        with self._preparation_inputs(spec, config, restart_density=restart_density) as (spec, mol, init_guess):
            result, inputs = build_restricted_scf_result_from_facade(
                spec,
                **self._build_options(mol, init_guess, config),
                rks_config=config,
                geometry_is_traced=_contains_jax_tracer(spec),
                build_inputs_fn=build_rks_integral_inputs,
                run_rks_fn=run_rks_from_integrals,
                return_inputs=True,
            )
        self._scf_inputs = inputs
        return result

    def _response_signature(self):
        return _cache_signature((self.compute_local_hfx_features,self.compute_local_hfx_aux,
            self.hfx_omega_values,self.hfx_chunk_size,self.execution_device,self._response_device()))

    def multistart(self, *, amplitudes=(.05, .15, .4), seed=20260923, seeds=None, require_stable=False):
        """Select an explicit lowest-energy candidate without mutating this object."""
        from .multistart import run_restricted_multistart

        return run_restricted_multistart(self, amplitudes=amplitudes, seed=seed,
                                        seeds=seeds, require_stable=require_stable)

    def diagnostics(self, *, gradient_tol=None):
        from .diagnostics import restricted_scf_diagnostics

        return restricted_scf_diagnostics(self, gradient_tol=gradient_tol)

    def stability(self, **kwargs):
        from .stability import restricted_stability

        return restricted_stability(self, **kwargs)

    def run(self, *, resume=None, progress_file=None, checkpoint_interval=None) -> "RKS":
        """Optionally warm-start from an intermediate density and save live progress."""
        self.kernel(resume=resume, progress_file=progress_file, checkpoint_interval=checkpoint_interval)
        return self

    @recorded("scf")
    def kernel(self, *, resume=None, progress_file=None, checkpoint_interval=None) -> Any:
        progress = resume is not None or progress_file is not None or checkpoint_interval is not None
        self._configure_jax_cache()
        self._reset_scf_result()
        if self._is_external_xc():
            if progress:
                raise NotImplementedError("SCF density progress requires a built-in functional")
            if self.strict_gpu:
                raise NotImplementedError("Strict GPU routing cannot certify external XC callbacks")
            return self._run_external_xc()
        spec, config = self._spec(), self._config()
        if progress:
            from ..io.scf import density_progress
            seed, writer = density_progress(self, spec, config, resume, progress_file, checkpoint_interval)
            result = self._build_scf_result(spec, config=replace(config, density_observer=writer),
                                            restart_density=seed)
            if writer is not None:
                jax.effects_barrier()
        else:
            result = self._build_scf_result(spec, config=config)
        self._sync_from_scf_result(result)
        self._cached_scf_key = self._scf_signature(spec=spec, config=config)
        return self.e_tot

    def stabilize(self, **kwargs):
        from .stability import stabilize_scf

        return stabilize_scf(self, **kwargs)


@dataclass
class RHF(RKS):
    """Restricted Hartree-Fock using the shared RKS solver and reference flow.

    Full exact exchange and zero semilocal XC are fixed by the method. SCF
    controls, integral backends and differentiation retain the RKS contracts.
    """

    xc: str = field(default="hf", init=False)

    def _config(self) -> RKSConfig:
        if self.xc != "hf":
            raise ValueError("RHF requires xc='hf'; use RKS for a DFT functional.")
        return super()._config()


class _UnrestrictedReference:
    """Keep the dataclass field while materializing old eager references on access."""

    def __get__(self, source, owner=None):
        if source is None:
            return None
        reference = vars(source).get("reference")
        if reference is None and source._deferred_reference:
            spec, config = source._spec(), source._config()
            source._check_reference_source(allow_unconverged=True, spec=spec, config=config)
            reference = source._put_on_requested_device(source._build_reference(spec, config=config))
            source.reference = reference
            source._cached_response_key = source._response_signature()
        return reference

    def __set__(self, source, reference):
        vars(source)["reference"] = reference
        source._deferred_reference = False


@dataclass
class UKS(_BaseKS):
    reference: Any | None = _UnrestrictedReference()
    _deferred_reference: bool = field(default=False, init=False, repr=False, compare=False)
    conv_tol_grad: float = 1e-7
    jk_backend: Literal['full','df','direct'] = _DefaultJK("full")
    auxbasis: str | None = None
    df_tol: float = 1e-10
    only_dfj: bool = False
    direct_scf_tol: float = 0.0
    direct_scf_workers: int = 1

    def _response_signature(self):
        # Unrestricted references have no optional restricted local-HFX controls.
        return _cache_signature((self.execution_device,self._response_device()))

    def _ensure_reference(self) -> Any:
        if self.only_dfj:
            raise NotImplementedError("RI-J/direct-K response export is not implemented; SCF energies remain available.")
        reference = vars(self).get("reference")
        if reference is None:
            return super()._ensure_reference()
        config = self._config()
        self._check_response_grid(config=config)
        self._check_reference_source(config=config)
        response_key = self._response_signature()
        if self._cached_response_key != response_key:
            reference = self._put_on_requested_device(reference)
            self.reference = reference
            self._cached_response_key = response_key
        return reference

    def _config(self) -> UKSConfig:
        return UKSConfig(xc_spec=self._standard_xc_spec(), **self._molecular_controls())

    def _result_orbitals(self, result):
        return tuple(jnp.stack([getattr(result, name+'_alpha'),
                                getattr(result, name+'_beta')])
                     for name in ('mo_coeff', 'mo_occ', 'mo_energy'))

    def _build_scf_result(self, spec: MoleculeSpec, *, config=None) -> Any:
        config = self._config() if config is None else config
        with self._preparation_inputs(spec, config) as (spec, mol, init_guess):
            result, inputs = build_unrestricted_scf_result_from_facade(
                spec, **self._build_options(mol, init_guess, config), uks_config=config, return_inputs=True)
        self._scf_inputs = inputs
        return result

    def _build_reference(self, spec: MoleculeSpec, *, config=None, needs_ao_laplacian=None) -> Any:
        config = self._config() if config is None else config
        needs_ao_laplacian = _response_needs_laplacian(config, needs_ao_laplacian)
        with self._preparation_inputs(spec, config) as (spec, mol, init_guess):
            self._complete_reference_inputs(spec, mol, config, needs_ao_laplacian)
            return build_unrestricted_reference_from_facade(
                spec, **self._build_options(mol, init_guess, config), uks_config=config,
                reference_builder=_build_unrestricted_reference,
                scf_inputs=self._scf_inputs, scf_result=self.scf_result,
                needs_ao_laplacian=needs_ao_laplacian,
                orbital_arrays=None if self.scf_result is None else
                    (self.mo_coeff, self.mo_occ, self.mo_energy))

    @recorded("scf")
    def kernel(self) -> Any:
        from ..dft.xc import xc_type
        from .rsh import local_xc_spec

        self._configure_jax_cache()
        self._reset_scf_result()
        if self._is_external_xc():
            if self.strict_gpu:
                raise NotImplementedError("Strict GPU routing cannot certify external XC callbacks")
            return self._run_external_xc()
        spec, config = self._spec(), self._config()
        result = self._build_scf_result(spec, config=config)
        defer_reference = (config.grid_screen_tol <= 0
                           and xc_type(local_xc_spec(config.xc_spec)) != 'HF')
        if defer_reference:
            _validate_unrestricted_reference_result(result)
        self._sync_from_scf_result(result,
            orbital_device=self._response_device() if defer_reference else None)
        self._cached_scf_key = self._scf_signature(spec=spec, config=config)
        self._deferred_reference = defer_reference
        return self.e_tot

    def stability(self, **kwargs):
        from .stability import unrestricted_stability

        return unrestricted_stability(self, **kwargs)

    stabilize = RKS.stabilize


@dataclass(frozen=True)
class _NuclearGradient:
    mf: _BaseKS

    def kernel(self) -> Any:
        raise NotImplementedError(
            "Explicit SCF coordinate differentiation is disabled. "
            "Use implicit-differential training workflows instead."
        )
