from __future__ import annotations

from typing import Any, Literal
from dataclasses import replace

from gradscf.io._hooks import recorded
from gradscf.io.properties import recorded_property
from ..scf.reference import as_reference
from ..tools import spectra
from ..tools.spectra import HARTREE_TO_EV
from ..tddft.defaults import TD_DAVIDSON_MAX_CYCLE
from ..tddft.defaults import FULL_TDDFT_DAVIDSON_MAX_CYCLE
from ..tddft.defaults import TD_DAVIDSON_TOL
from ..tddft.defaults import TD_POSITIVE_EIG_THRESHOLD
from ..solvers.eigen.response import EigenGradientMode
from ..tddft import RestrictedCasidaTDDFT, UnrestrictedCasidaTDDFT, UnrestrictedTDA
from ..tddft._semilocal_response import SemilocalResponseFunctional
from ..tddft._unrestricted_semilocal_response import (
    UnrestrictedSemilocalResponseFunctional,
)


def _is_unrestricted_molecule(molecule: Any) -> bool:
    return hasattr(molecule, "nocc_alpha") or hasattr(molecule, "nocc_beta")


_is_unrestricted_reference = _is_unrestricted_molecule


def _xy_from_result(result: Any) -> Any:
    if hasattr(result, "amplitudes"):
        return result.amplitudes
    if hasattr(result, "x_amplitudes") and hasattr(result, "y_amplitudes"):
        return (result.x_amplitudes, result.y_amplitudes)
    if hasattr(result, "amplitudes_alpha") and hasattr(result, "amplitudes_beta"):
        return (result.amplitudes_alpha, result.amplitudes_beta)
    if (
        hasattr(result, "x_amplitudes_alpha")
        and hasattr(result, "x_amplitudes_beta")
        and hasattr(result, "y_amplitudes_alpha")
        and hasattr(result, "y_amplitudes_beta")
    ):
        return (
            (result.x_amplitudes_alpha, result.x_amplitudes_beta),
            (result.y_amplitudes_alpha, result.y_amplitudes_beta),
        )
    return None


class _BaseTD:
    """PySCF-style base object for GradSCF excited-state facades."""

    nstates: int | None
    occupation_tolerance: float
    excitation_threshold: float
    matrix_eps: float
    eigensolver: Literal["auto", "davidson"]
    davidson_tol: float
    davidson_max_iter: int
    davidson_max_subspace: int | None
    davidson_initial_guess_count: int | None
    davidson_max_trial_vectors: int | None
    tda_gradient_mode: EigenGradientMode
    eigenvector_adjoint_tol: float
    eigenvector_adjoint_max_iter: int

    def __init__(
        self,
        mf_or_molecule: Any = None,
        *,
        xc_functional: Any | None = None,
        xc_params: Any | None = None,
        nstates: int | None = 3,
        occupation_tolerance: float = 1e-8,
        excitation_threshold: float = TD_POSITIVE_EIG_THRESHOLD,
        matrix_eps: float = 1e-10,
        eigensolver: Literal["auto", "davidson"] = "auto",
        davidson_tol: float = TD_DAVIDSON_TOL,
        davidson_max_iter: int = TD_DAVIDSON_MAX_CYCLE,
        davidson_max_subspace: int | None = None,
        davidson_initial_guess_count: int | None = None,
        davidson_max_trial_vectors: int | None = None,
        tda_gradient_mode: EigenGradientMode = "eigenvalue_only",
        eigenvector_adjoint_tol: float = 1e-6,
        eigenvector_adjoint_max_iter: int = 64,
        response_kernel_options: Any | None = None,
        max_memory: float | None = None,
        **kwargs: Any,
    ) -> None:
        if mf_or_molecule is None and "mf_or_reference" in kwargs:
            mf_or_molecule = kwargs.pop("mf_or_reference")
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword argument(s): {unexpected}")
        self.mf = mf_or_molecule
        self.xc_functional = xc_functional
        self.xc_params = xc_params
        self.nstates = nstates
        self.occupation_tolerance = occupation_tolerance
        self.excitation_threshold = excitation_threshold
        self.matrix_eps = matrix_eps
        self.eigensolver = eigensolver
        self.davidson_tol = davidson_tol
        self.davidson_max_iter = davidson_max_iter
        self.davidson_max_subspace = davidson_max_subspace
        self.davidson_initial_guess_count = davidson_initial_guess_count
        self.davidson_max_trial_vectors = davidson_max_trial_vectors
        self.tda_gradient_mode = tda_gradient_mode
        self.eigenvector_adjoint_tol = eigenvector_adjoint_tol
        self.eigenvector_adjoint_max_iter = eigenvector_adjoint_max_iter
        self.response_kernel_options = response_kernel_options
        self.max_memory = max_memory

        self.result: Any | None = None
        self.e: Any | None = None
        self.e_ev: Any | None = None
        self.xy: Any | None = None
        self.converged: bool | None = None
        self._solver: Any | None = None

    @property
    def molecule(self) -> Any:
        from ..scf.rsh import rsh_preset

        rsh_source = (rsh_preset(getattr(self.mf, "xc", None) or getattr(self.mf, "xc_spec", "")) is not None
                      or getattr(self.mf, "range_separated_coefficients", None) is not None
                      or getattr(self.mf, "eri_lr", None) is not None
                      or getattr(self.mf, "df_factors_lr", None) is not None)
        if rsh_source:
            from ..scf.facade import RKS, UKS
            from ..scf.molecules import RestrictedMolecule, UnrestrictedMolecule
            from ..tddft.response import _restricted_rsh_coefficients

            if not isinstance(self.mf, (RKS, UKS, RestrictedMolecule, UnrestrictedMolecule)):
                raise NotImplementedError("Range-separated TD response requires a molecular RKS/UKS reference.")
            if isinstance(self.mf, (RKS, RestrictedMolecule)) and not getattr(self, "singlet", True):
                raise NotImplementedError("Range-separated triplet TD response is not implemented; only singlets are supported.")
            if self.xc_params is not None:
                raise NotImplementedError("Range-separated TD response does not support XC parameter overrides.")
            if self.xc_functional is not None:
                override = self.xc_functional
                if isinstance(override, (SemilocalResponseFunctional, UnrestrictedSemilocalResponseFunctional)):
                    override = override.xc_spec
                if hasattr(override, "spec"):
                    override = override.spec
                if str(override).lower() == "hyb_gga_xc_wb97x_d":
                    raise NotImplementedError("Range-separated TD response requires the complete wb97xd functional.")
                if not isinstance(override, str) or rsh_preset(override) is None:
                    raise NotImplementedError("Range-separated TD response requires a complete named RSH functional.")
            # This private TD adapter deliberately leaves the general
            # to_reference/as_reference GW/DFPT boundary closed. Reuse the
            # facade's existing freshness and converged-state checks.
            reference = self.mf._ensure_reference() if isinstance(self.mf, (RKS, UKS)) else self.mf
            _restricted_rsh_coefficients(reference)
            return reference
        return as_reference(self.mf)

    @property
    def reference(self) -> Any:
        return self.molecule

    def _resolved_xc_functional(self) -> Any | None:
        if self.xc_functional is not None:
            functional = getattr(self.xc_functional, "spec", self.xc_functional)
            if isinstance(functional, str):
                return SemilocalResponseFunctional(functional)
            return functional
        source_xc = getattr(self.mf, "xc", None) or getattr(self.mf, "xc_spec", None)
        source_xc = getattr(source_xc, "spec", source_xc)
        if source_xc is None and getattr(self.mf, "range_separated_coefficients", None) is not None:
            from ..scf.rsh import rsh_preset
            if tuple(self.mf.range_separated_coefficients) == rsh_preset("wb97xd").to_range_separated_hybrid_coefficients():
                source_xc = "wb97xd"
            else:
                raise ValueError("An RSH array reference without xc_spec requires an explicit complete xc_functional.")
        if source_xc is None:
            return None
        if isinstance(source_xc, str):
            return SemilocalResponseFunctional(source_xc)
        return source_xc

    def _common_solver_kwargs(self, molecule: Any) -> dict[str, Any]:
        from ..dft.functional import Functional

        params = self.xc_params
        inherit_params = self.xc_functional is None or (
            isinstance(self.xc_functional, Functional)
            and self.xc_functional is getattr(self.mf, "xc", None))
        if params is None and inherit_params:
            params = getattr(self.mf, "params", None)
        return {
            "molecule": molecule,
            "xc_functional": self._resolved_xc_functional(),
            "xc_params": params,
            "occupation_tolerance": self.occupation_tolerance,
            "excitation_threshold": self.excitation_threshold,
            "davidson_initial_guess_count": self.davidson_initial_guess_count,
            "davidson_max_trial_vectors": self.davidson_max_trial_vectors,
        }

    def _response_options(self):
        from .._memory import DEFAULT_MAX_MEMORY_MB
        from ..tddft.response_options import normalize_response_kernel_options

        options = normalize_response_kernel_options(
            self.response_kernel_options,
            default_max_memory=getattr(self.mf, "max_memory", DEFAULT_MAX_MEMORY_MB))
        if self.max_memory is not None:
            options = normalize_response_kernel_options(replace(options, max_memory=self.max_memory))
        return options

    def _restricted_solver_kwargs(self, molecule: Any) -> dict[str, Any]:
        kwargs = self._common_solver_kwargs(molecule)
        options = self._response_options()
        if options.minimal:
            from ..scf.facade import RKS
            from .ris import _prepare_reference

            if isinstance(self.mf, RKS):
                with self.mf._preparation_inputs(self.mf._spec()) as (spec, mol, _):
                    kwargs["molecule"] = _prepare_reference(
                        molecule, spec, mol.basis, cart=mol.cart, options=options,
                        integral_device=self.mf.execution_plan.integral_device,
                        functional=kwargs["xc_functional"])
        kwargs.update(
            {
                "matrix_eps": self.matrix_eps,
                "eigensolver": self.eigensolver,
                "davidson_tol": self.davidson_tol,
                "davidson_max_iter": self.davidson_max_iter,
                "davidson_max_subspace": self.davidson_max_subspace,
                "tda_gradient_mode": self.tda_gradient_mode,
                "eigenvector_adjoint_tol": self.eigenvector_adjoint_tol,
                "eigenvector_adjoint_max_iter": self.eigenvector_adjoint_max_iter,
                "response_kernel_options": options,
            }
        )
        return kwargs

    def _unrestricted_solver_kwargs(self, molecule: Any) -> dict[str, Any]:
        kwargs = self._common_solver_kwargs(molecule)
        source_xc = self.xc_functional
        if source_xc is None:
            source_xc = getattr(self.mf, "xc", None) or getattr(self.mf, "xc_spec", None)
        if source_xc is None:
            source_xc = getattr(kwargs["xc_functional"], "xc_spec", None)
        source_xc = getattr(source_xc, "spec", source_xc)
        if isinstance(source_xc, str):
            source_xc = UnrestrictedSemilocalResponseFunctional(source_xc)
        kwargs["xc_functional"] = source_xc
        kwargs.update(
            {
                "matrix_eps": self.matrix_eps,
                "eigensolver": self.eigensolver,
                "davidson_tol": self.davidson_tol,
                "davidson_max_iter": self.davidson_max_iter,
                "davidson_max_subspace": self.davidson_max_subspace,
                "tda_gradient_mode": self.tda_gradient_mode,
                "eigenvector_adjoint_tol": self.eigenvector_adjoint_tol,
                "eigenvector_adjoint_max_iter": self.eigenvector_adjoint_max_iter,
                "response_kernel_options": self._response_options(),
            }
        )
        return kwargs

    def _set_result(self, result: Any) -> Any:
        self.result = result
        self.e = result.excitation_energies
        self.e_ev = self.e * HARTREE_TO_EV
        self.xy = _xy_from_result(result)
        converged = getattr(result, "converged", True)
        try:
            self.converged = bool(converged)
        except (TypeError, ValueError):
            self.converged = converged
        return result

    def _require_result(self) -> Any:
        if self.result is None:
            raise RuntimeError("Run td.kernel() before requesting excited-state properties.")
        return self.result

    @recorded_property("e a0")
    def transition_dipole(self) -> Any:
        return spectra.transition_dipoles(
            self.molecule,
            self._require_result(),
            occupation_tolerance=self.occupation_tolerance,
        )

    def transition_dipoles(self) -> Any:
        return self.transition_dipole()

    @recorded_property("dimensionless")
    def oscillator_strength(self) -> Any:
        return spectra.oscillator_strengths(
            self.molecule,
            self._require_result(),
            occupation_tolerance=self.occupation_tolerance,
        )


class TDA(_BaseTD):
    """PySCF-style TDA driver dispatching restricted and unrestricted molecules."""

    def _build_solver(self) -> Any:
        molecule = self.molecule
        if _is_unrestricted_molecule(molecule):
            kwargs = self._unrestricted_solver_kwargs(molecule)
            kwargs.pop("matrix_eps")
            return UnrestrictedTDA(**kwargs)
        return RestrictedCasidaTDDFT(**self._restricted_solver_kwargs(molecule))

    @recorded("td")
    def kernel(self, nstates: int | None = None) -> Any:
        nroots = self.nstates if nstates is None else nstates
        self._solver = self._build_solver()
        try:
            if isinstance(self._solver, UnrestrictedTDA):
                result = self._solver.kernel(nstates=nroots)
            else:
                result = self._solver.tda(nstates=nroots)
        except Exception:
            self.converged = False
            raise
        return self._set_result(result)


class TDDFT(_BaseTD):
    """PySCF-style full Casida TDDFT driver."""

    def __init__(
        self,
        *args: Any,
        davidson_max_iter: int = FULL_TDDFT_DAVIDSON_MAX_CYCLE,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, davidson_max_iter=davidson_max_iter, **kwargs)

    def _build_solver(self) -> Any:
        molecule = self.molecule
        if _is_unrestricted_molecule(molecule):
            return UnrestrictedCasidaTDDFT(**self._unrestricted_solver_kwargs(molecule))
        return RestrictedCasidaTDDFT(**self._restricted_solver_kwargs(molecule))

    @recorded("td")
    def kernel(self, nstates: int | None = None) -> Any:
        nroots = self.nstates if nstates is None else nstates
        self._solver = self._build_solver()
        try:
            result = self._solver.kernel(nstates=nroots)
        except Exception:
            self.converged = False
            raise
        return self._set_result(result)
