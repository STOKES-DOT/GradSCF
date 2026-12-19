"""PySCF-style restricted GW facade.

Example
-------
>>> from gradscf import gto, scf
>>> from gradscf.gw import GW
>>> mol = gto.M(atom="O 0 0 0.117; H 0 0.755 -0.471; H 0 -0.755 -0.471",
...             basis="cc-pvdz")
>>> mf = scf.RHF(mol).run()
>>> gw = GW(mf).run()
>>> gw.mo_energy  # quasiparticle energies

References
----------
- L. Hedin, Phys. Rev. 139, A796 (1965). DOI:10.1103/PhysRev.139.A796
- T. Zhu and G. K.-L. Chan, J. Chem. Theory Comput. 14, 4856 (2018).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from gradscf.io._hooks import recorded
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.integrals.molecular.factorization import eri_pair_matrix_to_df_factors
from .g0w0 import (
    g0w0_cd_restricted, _run_g0w0_numerics, _mo_factors, _requested_orbitals,
    _validate_qp_controls, _window_indices,
)
from .evgw import evgw_cd_restricted
from .qp import SecularPath, resolve_qp_method
from ._continuation import check_steps
from ._iterations import progress_options, run_driver
from .integrals import _integral_device
from ..scf.reference import reference_state_signature, _array_signature
from .._memory import DEFAULT_MAX_MEMORY_MB


# Compile the full adaptive loop once per static algorithm and orbital layout.
# All numerical reference data, including ERIs and prepared projections, are
# dynamic leaves. Never cache a solution or a geometry-dependent dielectric.
_compiled_ev = jax.jit(evgw_cd_restricted, static_argnames=(
    "nocc", "orbs", "nw", "eta", "max_iter", "tol", "damping", "update_w",
    "g_orbitals", "screening_occupied", "screening_virtual", "max_memory",
    "reserved_bytes", "screening_config", "retarded_config", "ev_solver",
    "continuation_steps", "continuation_method", "continuation_eta",
))


def _adaptive_driver(*, _on_iteration=None, _progress=None, **inputs):
    if _progress is not None:
        raise ValueError("Adaptive evGW cannot resume or checkpoint an outer iteration")
    from .._memory import array_device, compiled_memory_mb, workspace_bytes
    device = array_device(inputs["mo_energy"])
    budget = compiled_memory_mb(inputs["max_memory"], device)
    inputs["max_memory"] = budget
    if "_preparation" in inputs:
        data = inputs["_preparation"]
        plan = data["plan"]
        budget = min(budget, plan.max_memory)
        workspace_bytes(budget, device=device, resident_bytes=plan.resident_bytes+plan.working_bytes)
        inputs["_preparation"] = dict(data, plan=replace(plan, max_memory=budget))
    result = _compiled_ev(**inputs)
    if _on_iteration is not None and result.ev_iterations is not None:
        _on_iteration(residual_norm=jnp.max(jnp.abs(result.qp_residual)),
                      predictor_steps=result.ev_iterations.predictor_steps,
                      cd_steps=result.ev_iterations.cd_steps)
    return result


def _use_cpu_resolvent(arrays, *, nmo, transitions, max_memory=DEFAULT_MAX_MEMORY_MB, nw=100, reserved_bytes=0):
    """Reuse exact RPA factors only for bounded, explicitly CPU data."""
    if not (0 < transitions <= 256 and transitions*nmo*nmo <= 20_000_000):
        return False
    from ._memory import cpu_resolvent_inputs
    if not cpu_resolvent_inputs(arrays, jax.config.jax_default_device):
        return False
    from ._memory import full_gw_working_bytes, factor_promotion_bytes
    from .._memory import workspace_bytes, array_storage_bytes
    try:
        available = workspace_bytes(max_memory,
            resident_bytes=reserved_bytes+array_storage_bytes(*jax.tree.leaves(arrays))+
                factor_promotion_bytes(arrays[2], jnp.result_type(arrays[2], jnp.float64)),
            device=arrays[0].device)
    except ValueError:
        return False
    return full_gw_working_bytes(arrays[2].shape[0], nmo, nw, transitions=transitions) <= available


class GW:
    """Molecular restricted G0W0, evGW, qsGW and Matsubara scGW on RHF/RKS.

    Parameters
    ----------
    mf:
        A converged :class:`gradscf.scf.RHF` or :class:`gradscf.dft.RKS`
        facade object (any ``xc``,
        including ``"hf"``).
    method:
        "g0w0" (default), "evgw" (update G and W), "evgw0" (fixed W0),
        "qsgw" (static Hermitian effective potential), or "scgw" (Matsubara
        Dyson self-consistency). This facade performs eager orchestration;
        differentiable array drivers expose their own response configuration.
    max_cycle, conv_tol, damp:
        Outer iteration limit, residual tolerance (Ha), and damping for
        evGW/evGW0 and qsGW. These do not alter the G0W0 controls.
    continuation_steps:
        Positive N enables exchange-to-full correlation continuation for
        RI evGW, evGW0 and qsGW with a maximum increment of 1/N.
    continuation_method:
        "coupling" steps in the correlation strength. "arclength" steps in
        the joint orbital-energy or Fock state and correlation strength.
    continuation_eta:
        Starting broadening (Ha) for an optional linear path to the physical eta.
    ev_solver:
        "standard" uses the ordinary eigenvalue iteration. "adaptive" uses
        a multipole predictor and a coupled CD corrector for evGW or evGW0.
    diis_space:
        For qsGW, use a positive history length to mix the full effective
        Hamiltonian. Zero preserves eigenvalue damping.
    g_orbitals, screening_occupied, screening_virtual:
        Independent correlation-sum windows in original zero-based MO indices.
        None retains all allowed indices; empty windows suppress correlation.
        QP target indices are supplied separately to run(orbs=...).
    qp_solver:
        G0W0 uses "graphical" by default. Choose "newton", "secular" or
        SecularPath to override it.
        This is separate from the physical method and cannot select an evGW
        outer iteration algorithm. The implicit QP backward is shared.
    qp_policy, qp_scan:
        Newton candidate ranking and optional ``QPScan``. For graphical
        selection, qp_scan controls the grid and weight ranking is fixed.
    nw:
        Imaginary-axis quadrature size (default 100, PySCF convention).
    eta:
        Real-frequency W broadening (1e-3 Ha). The subtracted imaginary-axis
        Green denominator uses its analytic zero-broadening limit.
    beta, mixing:
        scGW inverse temperature (Ha^-1) and accepted fixed-point mixing.
        Matsubara scGW does not supply inferred QP energies for static BSE.
    max_memory:
        Known G0W0/evGW/qsGW and sparse-IR scGW forward working arrays in
        decimal MB, inherited from mf or the shared 60000 MB default.
        Uniform-grid scGW and outer AD/compiler residency are excluded.
    screening_config:
        Optional shared GMRES config for molecular CD screening. Omit for bounded dense/small
        CPU RPA screening. Use density_fit(auxbasis) for independent RI.
    retarded_config:
        Optional GMRES configuration or RetardedBatch for real-axis CD terms.
        The imaginary axis keeps its own screening configuration.
    iw_time_grid:
        Optional fixed imaginary-time fit for the imaginary axis in G0W0,
        evGW and evGW0 with direct RI screening.
    """

    def __init__(self, mf, *, nw: int | None = None, eta: float = 1e-3,
                 method: str = "g0w0", max_cycle: int = 20, conv_tol: float = 1e-6,
                 damp: float = 0.0, g_orbitals=None, screening_occupied=None,
                 screening_virtual=None, qp_solver=None, qp_policy="nearest_on_shell",
                 qp_scan=None, beta=None, mixing=.5,
                 max_memory=None, screening_config=None, retarded_config=None, iw_time_grid=None,
                 scgw_grid=None, diis_space=0, continuation_steps=0, continuation_method="coupling",
                 continuation_eta=None, ev_solver="standard"):
        if getattr(mf, "mo_energy", None) is None:
            raise RuntimeError("GW requires a converged mean-field object; call mf.kernel() first.")
        self.ev_solver = ev_solver
        self.qp_policy, self.qp_scan = qp_policy, qp_scan
        self.method = str(method).lower()
        self.qp_solver = resolve_qp_method(qp_solver) if self.method == "g0w0" else qp_solver
        self.diis_space = diis_space
        self.continuation_steps = continuation_steps
        self.continuation_method = continuation_method
        self.continuation_eta = continuation_eta
        if scgw_grid is not None:
            from .sparse_ir import SparseIRGrid

            if self.method != "scgw" or not isinstance(scgw_grid, SparseIRGrid):
                raise ValueError("scgw_grid requires method='scgw' and a SparseIRGrid")
            if ((beta is not None and beta != scgw_grid.beta)
                    or (nw is not None and nw != scgw_grid.nw)):
                raise ValueError("Explicit beta and nw must match the sparse-IR grid")
            beta, nw = scgw_grid.beta, scgw_grid.nw
        self.scgw_grid = scgw_grid
        self.beta, self.mixing = float(100.0 if beta is None else beta), float(mixing)
        self.max_cycle, self.conv_tol, self.damp = max_cycle, conv_tol, damp
        self.g_orbitals = None if g_orbitals is None else tuple(g_orbitals)
        self.screening_occupied = None if screening_occupied is None else tuple(screening_occupied)
        self.screening_virtual = None if screening_virtual is None else tuple(screening_virtual)
        self._scf = mf
        from .._memory import resolve_memory_mb
        self.max_memory = resolve_memory_mb(max_memory, mf)
        self.screening_config = screening_config
        self.retarded_config, self.iw_time_grid = retarded_config, iw_time_grid
        self.auxbasis = None
        self._packed_ri = False
        self._streamed_ri = False
        self._conventional = False
        self._ri_key = self._ri_factors = None
        self.nw = int(100 if nw is None else nw)
        self.eta = float(eta)
        self.mo_energy = None
        self.mo_coeff = mf.mo_coeff
        self.mo_occ = getattr(mf, "mo_occ", None)
        self.converged = None
        self.iteration_history = {}
        self.result = None
        self._source_key = None
        self._ao_factors = None
        self._dipole_ao = None

    def _source_signature(self):
        from ..integrals.molecular.host_ri import HostRIFactors

        mf = self._scf
        result = getattr(mf, "scf_result", None)
        inputs = getattr(mf, "_scf_inputs", None)
        if result is None or inputs is None or not mf.converged:
            raise RuntimeError("Run and converge the restricted SCF before GW")
        if isinstance(getattr(inputs, "df_factors", None), HostRIFactors):
            raise NotImplementedError("Host-resident RI supports SCF only. Use packed device factors for GW.")
        if mf._cached_scf_key != mf._scf_signature():
            raise RuntimeError("SCF inputs changed; run SCF and GW again")
        arrays = [
            result.mo_energy,
            result.mo_coeff,
            result.mo_occ,
            result.fock_matrix,
            result.hcore_matrix,
            result.density_matrix,
            getattr(inputs, "df_factors", None),
            getattr(inputs, "df_factors_lr", None),
            getattr(inputs, "df_omega", None),
            getattr(inputs, "eri_pair_matrix", None),
        ]
        for name in ("mo_energy", "mo_coeff", "mo_occ"):
            if _array_signature(getattr(mf, name)) != _array_signature(
                getattr(result, name)
            ):
                raise RuntimeError("SCF orbitals changed; run SCF and GW again")
        return (
            self.nw,
            self.eta,
            self.method, self.max_cycle, self.conv_tol, self.damp, self.diis_space, self.qp_solver, self.ev_solver,
            self.qp_policy, self.qp_scan, self.continuation_steps, self.continuation_method,
            self.continuation_eta, self.beta, self.mixing,
            self.max_memory, self.screening_config, self.retarded_config,
            tuple(_array_signature(x) for x in jax.tree.leaves(self.iw_time_grid)),
            jax.tree.structure(self.scgw_grid),
            tuple(_array_signature(x) for x in jax.tree.leaves(self.scgw_grid)),
            self.auxbasis, self._packed_ri, self._streamed_ri, self._conventional,
            tuple(None if x is None else tuple(x) for x in
                  (self.g_orbitals, self.screening_occupied, self.screening_virtual)),
            reference_state_signature(mf, allow_range_separated=True),
            tuple(None if x is None else _array_signature(x) for x in arrays),
        )

    def state_signature(self):
        """Checked eager provenance for post-GW consumers."""
        if self.result is None or self._source_key is None:
            raise RuntimeError("Run GW before requesting its reference data")
        if self._source_signature() != self._source_key:
            raise RuntimeError("GW source or settings changed; run GW again")
        if self.method == "scgw":
            arrays = (self.result.mo_coeff, self.result.self_energy_iw,
                      self.result.fock_mo, self.result.density_matrix,
                      self.result.sigma_moment, self.result.chemical_potential)
            return self._source_key, id(self.result), tuple(_array_signature(x) for x in arrays)
        if _array_signature(self.mo_energy) != _array_signature(
            self.result.mo_energy
        ) or _array_signature(self.mo_coeff) != _array_signature(self.result.mo_coeff):
            raise RuntimeError("GW orbitals changed; run GW again")
        dipole = getattr(self._scf._scf_inputs, "dipole_integrals", None)
        if dipole is None:
            dipole = self._dipole_ao
        arrays = (
            self.result.mo_energy,
            self.result.mo_coeff,
            self.result.qp_computed_mask,
            self.result.converged_mask,
            self.result.screening_energy,
            self._ao_factors,
            dipole,
        )
        return (
            self._source_key,
            self.result.g_orbitals, self.result.screening_occupied,
            self.result.screening_virtual, self.result.method,
            id(self.result),
            tuple(None if x is None else _array_signature(x) for x in arrays),
        )

    def get_bse_inputs(self, *, max_aux=1024, max_factor_elements=20_000_000, matrix_free=False):
        """Export spectra and integrals or the AO source for tiled Davidson.

        With matrix_free=True the conventional branch returns AO metadata
        and coefficients for selected transforms, leaving mo_eri unset.
        """
        if self.method == "scgw":
            raise NotImplementedError(
                "Molecular Matsubara scGW needs validated analytic continuation and QP "
                "coverage before a static BSE reference can be constructed.")
        if self._streamed_ri and self.result is not None:
            raise NotImplementedError("BSE export requires complete RI factors; use dense or packed independent RI")
        if self.result is None or (self._ao_factors is None and not self._conventional):
            raise RuntimeError("Run GW before requesting BSE inputs")
        naux = 0 if self._conventional else self._ao_factors.shape[0]
        nmo = self.result.mo_coeff.shape[1]
        if self._conventional and not matrix_free and nmo**4 > max_factor_elements:
            raise ValueError("BSE mo_eri exceeds max_factor_elements before MO transformation")
        if naux > max_aux:
            raise ValueError("BSE screening exceeds max_aux before MO transformation")
        if naux * nmo * nmo > max_factor_elements:
            raise ValueError(
                "BSE factors exceed max_factor_elements before MO transformation"
            )
        self.state_signature()
        mf = self._scf
        if self.result.qp_computed_mask is None or self.result.converged_mask is None:
            raise ValueError("GW result does not contain QP coverage/convergence metadata")
        if self.result.screening_energy is None:
            raise ValueError("GW result does not contain a recorded screening spectrum")
        available = getattr(mf._scf_inputs, "dipole_integrals", None)
        if available is not None:
            self._dipole_ao = available
        elif self._dipole_ao is None:
            from ..scf.builders import complete_restricted_response_inputs

            completed = complete_restricted_response_inputs(
                mf._scf_inputs, mf._spec(), mf.mol.basis, cart=mf.mol.cart,
                config=mf._config() if hasattr(mf, "_config") else None,
            )
            self._dipole_ao = completed.dipole_integrals
        ao_factors = self._ao_factors
        mo_eri = None
        ao_source = None
        if self._conventional:
            from .._memory import tree_storage_bytes
            from ..ao2mo import transform_eri_blocks

            source = self._conventional_source()
            c = self.result.mo_coeff
            reserved = tree_storage_bytes(mf._scf_inputs, mf.scf_result, self.result,
                                          self._dipole_ao, exclude=(source, c))
            if matrix_free:
                ao_source = dict(mo_coeff=c, max_memory=self.max_memory,
                                 reserved_bytes=reserved, **source)
            else:
                mo_eri, = transform_eri_blocks((c,), ((0, 0, 0, 0),), **source,
                    max_memory=self.max_memory, reserved_bytes=reserved)
            mo_factors = None
        elif ao_factors.ndim == 2:
            from .._memory import array_device, array_storage_bytes, workspace_bytes
            from ..ao2mo import MOIntegralProvider
            from ..integrals.molecular.density_fitting import unpack_factors

            nao = self.result.mo_coeff.shape[0]
            if naux * nao * nao > max_factor_elements:
                raise ValueError("BSE AO factors exceed max_factor_elements before unpacking")
            # The exported snapshot already needs dense AO factors. Unpack
            # once and reuse them locally, leaving the GW owner packed.
            space = workspace_bytes(self.max_memory, device=array_device(ao_factors),
                resident_bytes=array_storage_bytes(ao_factors, self.result.mo_coeff))
            if 3 * naux * nao * nao * ao_factors.dtype.itemsize > space:
                raise ValueError("BSE AO unpacking exceeds the working-memory budget")
            ao_factors = unpack_factors(ao_factors, nao)
            mo_factors = MOIntegralProvider({"m": self.result.mo_coeff}, df_factors=ao_factors,
                max_memory=self.max_memory, reserved_bytes=array_storage_bytes(self._ao_factors)).request("Qmm")
        else:
            mo_factors = _mo_factors(ao_factors, self.result.mo_coeff, max_memory=self.max_memory)
        return dict(
            qp_energy=self.result.mo_energy,
            screening_energy=self.result.screening_energy,
            mo_factors=mo_factors,
            mo_eri=mo_eri,
            ao_source=ao_source,
            mo_coeff=self.result.mo_coeff,
            ao_factors=ao_factors,
            nocc=int(np.count_nonzero(np.asarray(mf.mo_occ))),
            dipole_ao=self._dipole_ao,
            qp_computed_mask=self.result.qp_computed_mask,
            qp_converged_mask=self.result.converged_mask,
            screening_occupied=self.result.screening_occupied,
            screening_virtual=self.result.screening_virtual,
        )

    def _df_factors(self):
        if self.auxbasis is not None:
            from .integrals import auxiliary_factors
            key = self._scf._scf_signature(), self.auxbasis
            if key != self._ri_key or self._ri_factors is None:
                self._ri_factors = self._ao_factors = None
                self._ri_key = None
                self._ri_factors = auxiliary_factors(self._scf, self.auxbasis,
                    max_memory=self.max_memory, packed=getattr(self, "_packed_ri", False))
                self._ri_key = key
            return self._ri_factors
        inputs = getattr(self._scf, "_scf_inputs", None)
        factors = getattr(inputs, "df_factors", None) if inputs is not None else None
        if factors is not None:
            return factors
        if _integral_device(self._scf) == "gpu":
            raise NotImplementedError("Strict GPU GW does not support host ERI factorization. "
                                      "Use an explicit auxiliary basis or conventional GW.")
        pair = getattr(inputs, "eri_pair_matrix", None) if inputs is not None else None
        if pair is None:
            eri = getattr(inputs, "eri", None) if inputs is not None else None
            if eri is not None:
                from ..integrals.molecular.factorization import eri_to_df_factors
                return eri_to_df_factors(eri, tol=1e-12)
            raise RuntimeError(
                "GW requires low-rank ERI factors or the packed ERI pair "
                "matrix on the mean-field object; neither was found."
            )
        nao = int(self._scf.mo_coeff.shape[0])
        return eri_pair_matrix_to_df_factors(pair, nao=nao, tol=1e-12)

    def conventional(self):
        """Use actual packed/direct four-center CD, without auxiliary/spectral factors.

        The SCF reference is unchanged. Supports restricted G0W0, evGW, qsGW and scGW.
        """
        if self.method not in {"g0w0", "evgw", "evgw0", "qsgw", "scgw"}:
            raise NotImplementedError("Conventional screening requires G0W0, evGW, qsGW or scGW")
        self._conventional, self.auxbasis = True, None
        self._packed_ri = self._streamed_ri = False
        self._ri_key = self._ri_factors = self._ao_factors = None
        return self

    def _conventional_source(self):
        from .integrals import conventional_source
        return conventional_source(self._scf)

    def density_fit(self, auxbasis="def2-universal-jkfit", *, packed=False, streamed=False):
        """Use independent fixed-geometry RI of the converged SCF reference.

        packed=True retains triangular AO pairs for restricted CD GW.
        streamed=True builds selected MO vertices from raw native tiles.
        The streamed facade supplies a fixed-geometry QP reference.
        """
        if not isinstance(auxbasis, str) or not auxbasis.strip():
            raise ValueError("auxbasis must name an explicit auxiliary basis")
        if type(packed) is not bool or type(streamed) is not bool:
            raise ValueError("packed and streamed must be booleans")
        if packed and streamed:
            raise ValueError("Select one representation with packed or streamed")
        if streamed and _integral_device(self._scf) == "gpu":
            raise NotImplementedError("Strict GPU GW cannot use streamed RI with host whitening.")
        self._conventional = False
        self.auxbasis = auxbasis
        self._packed_ri, self._streamed_ri = packed, streamed
        self._ri_key = self._ri_factors = None
        return self

    @recorded("gw")
    def kernel(self, orbs: Sequence[int] | None = None, *, resume=None, progress_file=None,
               checkpoint_interval=None):
        self.iteration_history = {}
        self.result = None
        self.converged = False
        self._source_key = None
        progress = progress_options(self, resume, progress_file, checkpoint_interval)
        if self.method not in {"g0w0", "evgw", "evgw0", "qsgw", "scgw"}:
            raise ValueError("GW method must be g0w0, evgw, evgw0, qsgw or scgw")
        if self.ev_solver != "standard" and self.method not in {"evgw", "evgw0"}:
            raise ValueError("ev_solver requires evGW or evGW0")
        check_steps(self.continuation_steps, self.continuation_method, self.continuation_eta)
        if self.continuation_steps and self.method not in {"evgw", "evgw0", "qsgw"}:
            raise ValueError("continuation_steps requires evGW, evGW0 or qsGW")
        if self.method != "qsgw" and self.diis_space:
            raise ValueError("GW facade diis_space is supported only for qsGW")
        if self.scgw_grid is not None and self.method != "scgw":
            raise ValueError("scgw_grid requires method='scgw'")
        if self.method in {"qsgw", "scgw"} and self._streamed_ri:
            raise NotImplementedError("Matrix GW requires stored RI factors")
        if self.method in {"qsgw", "scgw"} and self._packed_ri and self.scgw_grid is None:
            raise NotImplementedError("Matrix GW supports packed RI only with a sparse-IR scGW grid")
        if self.method == "scgw" and any(config is not None for config in
                                         (self.screening_config, self.retarded_config)):
            raise NotImplementedError("Matsubara scGW does not use the CD screening configuration")
        if self.iw_time_grid is not None and self.method in {"qsgw", "scgw"}:
            raise NotImplementedError("The imaginary-time CD grid supports restricted G0W0 and evGW methods")
        qp_solver = _validate_qp_controls(self.qp_solver, self.qp_policy, self.qp_scan,
                                          method=self.method, eta=self.eta)
        mf = self._scf
        signature=self._source_signature()
        result = getattr(mf, "scf_result", None)
        if result is None:
            raise RuntimeError(
                "Restricted GW expects the RKS facade result (mf.scf_result); "
                "run mf.kernel() first."
            )
        mo_occ = np.asarray(result.mo_occ)
        nocc = int(np.count_nonzero(mo_occ > 0.0))
        if result.mo_coeff.ndim != 2 or np.iscomplexobj(result.mo_coeff):
            raise NotImplementedError("Restricted GW facade requires real closed-shell orbitals")
        if not np.array_equal(mo_occ,np.r_[np.full(nocc,2.),np.zeros(len(mo_occ)-nocc)]):
            raise ValueError("Restricted GW requires integer closed-shell occupations, occupied first")
        if self._conventional and self.method not in {"g0w0", "evgw", "evgw0", "qsgw", "scgw"}:
            raise NotImplementedError("Conventional screening requires G0W0, evGW, qsGW or scGW")
        factors = None if self._conventional or self._streamed_ri else self._df_factors()
        source = self._conventional_source() if self._conventional else dict(df_factors=factors)
        matrix_method = self.method in {"qsgw", "scgw"}
        v_mf = None
        if not matrix_method and (self.auxbasis is not None or self._conventional):
            from .integrals import starting_potential
            v_mf = starting_potential(mf, result.density_matrix,
                result.fock_matrix, result.hcore_matrix, max_memory=self.max_memory)
        from .._memory import tree_storage_bytes
        excluded = (result.mo_energy, result.mo_coeff, factors, result.hcore_matrix,
                    *jax.tree.leaves(source))
        if not matrix_method:
            excluded += (result.fock_matrix, result.density_matrix, v_mf)
        extra = tree_storage_bytes(getattr(mf, "_scf_inputs", None), result,
            getattr(mf, "reference", None), exclude=excluded)
        if matrix_method:
            if orbs is not None or any(x is not None for x in
                    (self.g_orbitals, self.screening_occupied, self.screening_virtual)):
                raise ValueError("qsGW/scGW require the complete orbital space.")
            common = dict(mo_energy=result.mo_energy, mo_coeff=result.mo_coeff,
                nocc=nocc, **source, hcore_matrix=result.hcore_matrix,
                nw=self.nw, max_iter=self.max_cycle, tol=self.conv_tol)
            if self.method == "qsgw":
                from .qsgw import qsgw_cd_restricted
                if self.diis_space:
                    common["diis_space"] = self.diis_space
                if self.continuation_steps:
                    common.update(continuation_steps=self.continuation_steps,
                                  continuation_method=self.continuation_method,
                                  continuation_eta=self.continuation_eta)
                res = run_driver(self, qsgw_cd_restricted, progress=progress, **common,
                    eta=self.eta, damping=self.damp,
                    max_memory=self.max_memory, reserved_bytes=extra, screening_config=self.screening_config,
                    retarded_config=self.retarded_config)
                # The driver certifies the entire static-Hamiltonian spectrum.
                # Record that coverage explicitly for fixed-frame BSE consumers.
                nmo = res.mo_energy.shape[0]
                res = replace(res, qp_computed_mask=jnp.ones(nmo, dtype=bool),
                    converged_mask=jnp.full(nmo, res.converged, dtype=bool),
                    g_orbitals=tuple(range(nmo)),
                    screening_occupied=tuple(range(nocc)),
                    screening_virtual=tuple(range(nocc, nmo)))
            else:
                from .scgw import scgw_matsubara_restricted
                res = run_driver(self, scgw_matsubara_restricted, progress=progress, **common,
                    beta=self.beta, grid=self.scgw_grid,
                    max_memory=self.max_memory if self._conventional or self.scgw_grid is not None else None,
                    reserved_bytes=extra if self._conventional or self.scgw_grid is not None else 0,
                    mixing=self.mixing, nuclear_repulsion=result.nuclear_repulsion)
            self.result, self.converged = res, res.converged
            self.mo_energy, self.mo_coeff = res.mo_energy, res.mo_coeff
            self._ao_factors, self._source_key = factors, signature
            self._dipole_ao = None
            return self.mo_energy
        driver = _run_g0w0_numerics if self.method == "g0w0" else evgw_cd_restricted
        g_window, occupied_window, virtual_window = (
            self.g_orbitals, self.screening_occupied, self.screening_virtual)
        if self.ev_solver == "adaptive":
            driver = _adaptive_driver
        if self.method == "g0w0" or self._streamed_ri or self.ev_solver == "adaptive":
            nmo = result.mo_energy.shape[0]
            orbs = _requested_orbitals(orbs, nmo)
            g_window = _window_indices(g_window, range(nmo), "g_orbitals")
            occupied_window = _window_indices(occupied_window, range(nocc), "screening_occupied")
            virtual_window = _window_indices(virtual_window, range(nocc, nmo), "screening_virtual")
        if self._streamed_ri:
            from .integrals import _auxiliary_plan, prepare_streamed_restricted
            from .._memory import array_storage_bytes

            with jax.default_device(jax.devices("cpu")[0]):
                plan, parameters, aux_parameters = _auxiliary_plan(mf, self.auxbasis)
            source["_preparation"] = prepare_streamed_restricted(
                plan, parameters, aux_parameters, result.mo_coeff, result.mo_energy,
                nocc=nocc, orbs=orbs, g_orbitals=g_window, screening_occupied=occupied_window,
                screening_virtual=virtual_window, nw=self.nw, v_mf=v_mf,
                max_memory=self.max_memory, screening_config=self.screening_config,
                retarded_config=self.retarded_config, reserved_bytes=extra+array_storage_bytes(
                    result.fock_matrix, result.hcore_matrix, result.density_matrix))
        controls = dict(max_memory=self.max_memory, reserved_bytes=extra, v_mf_matrix=v_mf,
            screening_config=self.screening_config, retarded_config=self.retarded_config,
            iw_time_grid=self.iw_time_grid)
        if self.method == "g0w0":
            use_default_screening = all(config is None for config in
                (self.screening_config, self.retarded_config, self.iw_time_grid))
            controls.update(qp_solver=qp_solver, qp_policy=self.qp_policy, qp_scan=self.qp_scan,
                resolvent_expansion=factors is not None and use_default_screening
                and not isinstance(qp_solver, SecularPath)
                and _use_cpu_resolvent((result.mo_energy, result.mo_coeff, factors,
                    result.fock_matrix, result.hcore_matrix, result.density_matrix),
                    nmo=nmo, transitions=len(occupied_window)*len(virtual_window),
                    max_memory=self.max_memory, nw=self.nw, reserved_bytes=extra))
        else:
            controls.update(max_iter=self.max_cycle, tol=self.conv_tol, damping=self.damp,
                            update_w=self.method == "evgw")
            if self.ev_solver != "standard":
                controls["ev_solver"] = self.ev_solver
            if self.continuation_steps:
                controls.update(continuation_steps=self.continuation_steps,
                                continuation_method=self.continuation_method,
                                continuation_eta=self.continuation_eta)
        from .._memory import array_device
        with jax.default_device(array_device(result.mo_energy)):
            res = run_driver(self, driver, progress=progress,
                mo_energy=result.mo_energy,
                mo_coeff=result.mo_coeff,
                nocc=nocc,
                **source,
                fock_matrix=result.fock_matrix,
                hcore_matrix=result.hcore_matrix,
                density_matrix=result.density_matrix,
                nw=self.nw,
                eta=self.eta,
                orbs=orbs,
                g_orbitals=g_window,
                screening_occupied=occupied_window,
                screening_virtual=virtual_window,
                **controls,
            )
        self.result = res
        self.converged = res.converged
        self.mo_energy = res.mo_energy
        self.mo_coeff = res.mo_coeff
        self._ao_factors = factors
        self._source_key = signature
        self._dipole_ao = None
        return self.mo_energy

    def run(self, orbs: Sequence[int] | None = None, *, resume=None, progress_file=None,
            checkpoint_interval=None) -> "GW":
        """Resume or checkpoint the eager outer iteration with an absolute max_cycle budget."""
        self.kernel(orbs, resume=resume, progress_file=progress_file,
                    checkpoint_interval=checkpoint_interval)
        return self


__all__ = ["GW"]
