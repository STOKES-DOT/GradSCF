from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..solvers import EigenSolverConfig, LinearOperator, RPAResult, solve_rpa
from ..solvers.eigen.rpa import implicit_differential_davidson_lowest_tdhf
from .defaults import (
    FULL_TDDFT_DAVIDSON_MAX_CYCLE,
    TD_DAVIDSON_MAX_CYCLE,
    TD_DAVIDSON_TOL,
    TD_POSITIVE_EIG_THRESHOLD,
)
from ..solvers.eigen.davidson import _davidson_search_nroots, _solver_dtype
from ..solvers.eigen.response import EigenGradientMode, _spectral_inputs
from ._utils import (
    _resolve_xc_functional,
    _restricted_channel,
)
from .response import (
    build_restricted_tda_operator,
    gen_tda_vind,
    gen_tdhf_vind,
)
from .response_options import (
    ResponseKernelOptions, normalize_response_kernel_options, plan_response_memory,
    _response_memory_inputs,
)
from .._memory import DEFAULT_MAX_MEMORY_MB
from .tda import solve_tda_from_operator
from .types import TDDFTResult, TDAResult


def _restricted_delta_eps(molecule: Any, occupation_tolerance: float) -> Array:
    _, mo_occ, mo_energy = _restricted_channel(molecule)
    nocc = getattr(molecule, "nocc", None)
    if nocc is None:
        nocc = int(jnp.count_nonzero(mo_occ > occupation_tolerance))
    else:
        nocc = int(nocc)
    return mo_energy[nocc:] - mo_energy[:nocc, None]


def _finalize_casida_result(
    w,
    x_vecs,
    y_vecs,
    *,
    nroots: int,
    excitation_threshold: float,
    matrix_eps: float,
    nocc: int,
    nvir: int,
    converged=True,
    rpa: RPAResult | None = None,
) -> TDDFTResult:
    valid = jnp.isfinite(w) & (w > excitation_threshold)
    order = jnp.argsort(jnp.where(valid, w, jnp.inf))
    keep = order[:nroots]
    keep_mask = valid[keep]

    energies = jnp.where(keep_mask, w[keep], 0.0)
    x = x_vecs[:, keep]
    y = y_vecs[:, keep]
    x = x * keep_mask[jnp.newaxis, :]
    y = y * keep_mask[jnp.newaxis, :]
    norm = jnp.sum(jnp.abs(x) ** 2, axis=0) - jnp.sum(jnp.abs(y) ** 2, axis=0)
    scale = jnp.sqrt(0.5) / jnp.sqrt(jnp.maximum(jnp.abs(norm), matrix_eps))
    x = x * scale[jnp.newaxis, :]
    y = y * scale[jnp.newaxis, :]

    residual_norms = root_converged = response_valid = None
    if rpa is not None:
        converged = jnp.all(rpa.converged)
        residual_norms = jnp.where(keep_mask, jax.lax.stop_gradient(rpa.residual_norms[keep]), jnp.inf)
        root_converged = keep_mask & rpa.converged[keep]
        response_valid = keep_mask & rpa.response_valid[keep]
    return TDDFTResult(
        excitation_energies=energies,
        x_amplitudes=x.T.reshape(-1, nocc, nvir),
        y_amplitudes=y.T.reshape(-1, nocc, nvir),
        converged=jnp.asarray(converged) & jnp.all(keep_mask),
        residual_norms=residual_norms,
        root_converged=root_converged,
        response_valid=response_valid,
    )


def _rpa_operators(delta_eps, tdhf_vind):
    """Convert a batched TDHF row action into the A, B and fused H operators."""
    dim = delta_eps.size
    work_dtype = _solver_dtype(delta_eps.dtype)
    diagonal = jnp.asarray(delta_eps, dtype=work_dtype).reshape(dim)

    plan = getattr(tdhf_vind, "memory_plan", None)
    batch_limit = None if plan is None else plan.batch_size

    def h_columns(columns):
        # TDHF returns JH [X,Y], with H=[[A,B],[B,A]].  Undo J without
        # splitting X/Y, so one H application keeps one physical traversal.
        applied = tdhf_vind(jnp.asarray(columns, dtype=work_dtype).T).T
        return jnp.concatenate([applied[:dim], -applied[dim:]], axis=0)

    def h_vector(vector):
        return h_columns(vector[:, None])[:, 0]

    # Lift the Fock, orbital, integral and bound-XC inputs at the vector
    # signature used by implicit response.  Closure conversion specializes
    # shapes; block columns therefore retain their own microbatched action.
    converted, parameters, _ = _spectral_inputs(
        h_vector, jnp.zeros(2 * dim, dtype=work_dtype))
    h_operator = LinearOperator(
        (2 * dim, 2 * dim), work_dtype,
        lambda vector: converted(vector, *parameters), matmat=h_columns,
        max_response_batch=batch_limit,
        reuse_linear_action=getattr(tdhf_vind, "reuse_linear_action", False),
    )

    def component(values, *, bottom):
        applied = h_operator.apply(jnp.concatenate([values, jnp.zeros_like(values)], axis=0))
        return applied[dim:] if bottom else applied[:dim]

    # The canonical gaps remain the established Davidson preconditioner;
    # these are approximate diagonals, not an extra full-basis evaluation.
    a_operator = LinearOperator(
        (dim, dim), work_dtype, lambda v: component(v, bottom=False),
        diagonal=diagonal, matmat=lambda v: component(v, bottom=False),
        max_response_batch=batch_limit,
    )
    b_operator = LinearOperator(
        (dim, dim), work_dtype, lambda v: component(v, bottom=True),
        diagonal=jnp.zeros_like(diagonal), matmat=lambda v: component(v, bottom=True),
        max_response_batch=batch_limit,
    )
    return a_operator, b_operator, h_operator


def solve_casida_from_tdhf_operator(
    delta_eps,
    tdhf_vind_rows: Callable,
    *,
    nstates: int | None = None,
    excitation_threshold: float = TD_POSITIVE_EIG_THRESHOLD,
    matrix_eps: float = 1e-10,
    davidson_tol: float = TD_DAVIDSON_TOL,
    davidson_max_iter: int = FULL_TDDFT_DAVIDSON_MAX_CYCLE,
    davidson_max_subspace: int | None = None,
    davidson_initial_guess_count: int | None = None,
    tda_gradient_mode: EigenGradientMode = "eigenvalue_only",
    eigenvector_adjoint_tol: float = 1e-6,
    eigenvector_adjoint_max_iter: int = 64,
) -> TDDFTResult:
    """Solve full restricted TDDFT, optionally retaining first-order X/Y AD.

    The opt-in vector mode uses the shared structured RPA solver.  The supplied
    TDHF row action remains fused and retains its original memory batching.
    """
    if tda_gradient_mode not in {"eigenvalue_only", "implicit_eigenvector"}:
        raise ValueError(f"Unsupported TDDFT gradient mode {tda_gradient_mode!r}.")
    nocc, nvir = delta_eps.shape
    dim = int(nocc * nvir)
    nroots = dim if nstates is None else min(int(nstates), dim)
    search_nroots = _davidson_search_nroots(nroots, dim)
    work_dtype = _solver_dtype(jnp.asarray(delta_eps).dtype)

    def tdhf_vind(values):
        values = jnp.asarray(values, dtype=work_dtype).reshape(-1, 2 * dim)
        return tdhf_vind_rows(values)

    if tda_gradient_mode == "implicit_eigenvector" and dim:
        a_operator, b_operator, h_operator = _rpa_operators(delta_eps, tdhf_vind_rows)
        solved = solve_rpa(
            a_operator, b_operator, h_operator=h_operator, matrix_eps=matrix_eps,
            config=EigenSolverConfig(
                nroots=nroots, atol=davidson_tol, maxiter=davidson_max_iter,
                max_subspace=davidson_max_subspace,
                initial_guess_count=davidson_initial_guess_count,
                gradient_mode="implicit_eigenvector",
                adjoint_tol=eigenvector_adjoint_tol,
                adjoint_maxiter=eigenvector_adjoint_max_iter,
            ),
        )
        return _finalize_casida_result(
            solved.values, solved.x, solved.y, nroots=nroots,
            excitation_threshold=excitation_threshold, matrix_eps=matrix_eps,
            nocc=nocc, nvir=nvir, rpa=solved,
        )

    w, x_vecs, y_vecs, converged = implicit_differential_davidson_lowest_tdhf(
        tdhf_vind,
        nroots=search_nroots,
        size=dim,
        diag=jnp.asarray(delta_eps, dtype=work_dtype).reshape(dim),
        tol=davidson_tol,
        max_iter=davidson_max_iter,
        max_subspace=davidson_max_subspace,
        initial_guess_count=davidson_initial_guess_count,
        reuse_linear_action=getattr(tdhf_vind_rows, "reuse_linear_action", False),
        matrix_eps=matrix_eps,
    )
    return _finalize_casida_result(
        w,
        x_vecs,
        y_vecs,
        nroots=nroots,
        excitation_threshold=excitation_threshold,
        matrix_eps=matrix_eps,
        nocc=nocc,
        nvir=nvir,
        converged=converged,
    )


@dataclass(frozen=True)
class RestrictedCasidaTDDFT:
    """PySCF-like restricted TDDFT driver for GradDFT-style molecules.

    ``tda_gradient_mode='implicit_eigenvector'`` enables first-order amplitude
    response for both TDA and full TDDFT, using the existing adjoint controls.
    """

    molecule: Any
    xc_functional: Any | None = None
    xc_params: Any | None = None
    occupation_tolerance: float = 1e-8
    excitation_threshold: float = TD_POSITIVE_EIG_THRESHOLD
    matrix_eps: float = 1e-10
    eigensolver: Literal["auto", "davidson"] = "auto"
    davidson_tol: float = TD_DAVIDSON_TOL
    davidson_max_iter: int = FULL_TDDFT_DAVIDSON_MAX_CYCLE
    davidson_max_subspace: int | None = None
    davidson_initial_guess_count: int | None = None
    davidson_max_trial_vectors: int | None = None
    tda_gradient_mode: EigenGradientMode = "eigenvalue_only"
    eigenvector_adjoint_tol: float = 1e-6
    eigenvector_adjoint_max_iter: int = 64
    response_kernel_options: ResponseKernelOptions | dict[str, Any] | None = None

    def _memory_plan(self, nstates, *, rpa=False):
        gaps = _restricted_delta_eps(self.molecule, self.occupation_tolerance)
        dim = int(gaps.size)
        roots = dim if nstates is None else min(int(nstates), dim)
        if rpa and self.tda_gradient_mode == "implicit_eigenvector":
            roots = min(roots + 1, dim)
        options = normalize_response_kernel_options(
            self.response_kernel_options,
            default_max_memory=getattr(self.molecule, "max_memory", DEFAULT_MAX_MEMORY_MB))
        from ._semilocal_response import SemilocalResponseFunctional
        resolved = _resolve_xc_functional(self.molecule, self.xc_functional, self.xc_params)
        with_grid = not options.minimal and resolved is not None and not (
            isinstance(resolved, SemilocalResponseFunctional) and resolved.xc_spec == "hf")
        batch_limit = 32
        if (rpa and options.two_electron_mode in {"auto", "df"}
                and getattr(self.molecule, "df_factors", None) is not None
                and type(resolved) is SemilocalResponseFunctional):
            batch_limit = max(roots, self.davidson_initial_guess_count or 0)
        ri_batch = None
        if options.two_electron_mode in {"auto", "df"} or options.minimal:
            ri_batch = (gaps.shape[0], (2 if rpa else 1)*min(batch_limit, 32))
        return plan_response_memory(self.molecule.mo_coeff.shape[-2], dim, roots,
                                    gaps.dtype, options.max_memory,
                                    max_subspace=self.davidson_max_subspace, rpa=rpa, batch_limit=batch_limit,
                                    direct_basis=(getattr(self.molecule, "direct_basis", None)
                                                  if options.two_electron_mode in {"auto", "direct"} else None),
                                    integral_cache=("none" if getattr(resolved, "range_separated_coefficients", None) is not None
                                                    and getattr(self.molecule, "direct_basis", None) is not None
                                                    else options.integral_cache),
                                    direct_workers=options.direct_workers,
                                    direct_tol=options.direct_tol,
                                    grid_block_size=options.grid_block_size if with_grid else 0,
                                    **_response_memory_inputs(self.molecule, resolved, ri_batch=ri_batch,
                                                              minimal=options.minimal))

    def _posthoc_correction(
        self,
        result: TDAResult | TDDFTResult,
        *,
        use_tda: bool,
    ) -> Array | None:
        if normalize_response_kernel_options(self.response_kernel_options).minimal:
            return None
        method_name = "post_tda_correction" if use_tda else "post_tddft_correction"
        if (
            self.xc_params is not None
            and self.xc_functional is not None
            and not callable(getattr(self.xc_functional, method_name, None))
            and getattr(self.xc_functional, "include_pt2_channel", None) is False
        ):
            return None
        resolved_xc = _resolve_xc_functional(
            self.molecule,
            self.xc_functional,
            self.xc_params,
        )
        if resolved_xc is None:
            return None
        correction_fn = getattr(resolved_xc, method_name, None)
        if not callable(correction_fn):
            return None
        try:
            correction = correction_fn(
                self.molecule,
                result,
                occupation_tolerance=self.occupation_tolerance,
            )
        except AttributeError as exc:
            if "does not expose" not in str(exc):
                raise
            return None
        correction = jnp.asarray(correction, dtype=result.excitation_energies.dtype)
        if correction.ndim == 0:
            correction = jnp.full_like(result.excitation_energies, correction)
        elif correction.shape != result.excitation_energies.shape:
            raise ValueError(
                f"{method_name} must return a scalar or shape "
                f"{result.excitation_energies.shape}, got {correction.shape}."
            )
        return correction

    def _apply_posthoc_correction(
        self,
        result: TDAResult | TDDFTResult,
        *,
        use_tda: bool,
    ) -> TDAResult | TDDFTResult:
        correction = self._posthoc_correction(result, use_tda=use_tda)
        if correction is None:
            return result
        return replace(
            result,
            excitation_energies=result.excitation_energies + correction,
            posthoc_correction=correction,
        )

    def tda(self, nstates: int | None = None) -> TDAResult:
        from .execution import execute_response
        return execute_response(self, nstates, '_tda_impl')

    def _tda_impl(self, nstates: int | None = None) -> TDAResult:
        memory = self._memory_plan(nstates)
        mode = str(self.eigensolver).lower()
        if mode not in {"auto", "davidson"}:
            raise ValueError(
                f"Unsupported eigensolver={self.eigensolver!r}. Choose one of {{'auto', 'davidson'}}."
            )

        vind, diagonal, delta_eps = build_restricted_tda_operator(
            self.molecule,
            self.xc_functional,
            xc_params=self.xc_params,
            occupation_tolerance=self.occupation_tolerance,
            response_kernel_options=self.response_kernel_options,
            _memory_plan=memory,
        )
        result = solve_tda_from_operator(
            delta_eps,
            vind,
            diagonal,
            nstates=nstates,
            excitation_threshold=self.excitation_threshold,
            davidson_tol=self.davidson_tol,
            davidson_max_iter=self.davidson_max_iter,
            davidson_max_subspace=memory.max_subspace,
            davidson_initial_guess_count=self.davidson_initial_guess_count,
            davidson_max_trial_vectors=self.davidson_max_trial_vectors,
            tda_gradient_mode=self.tda_gradient_mode,
            eigenvector_adjoint_tol=self.eigenvector_adjoint_tol,
            eigenvector_adjoint_max_iter=self.eigenvector_adjoint_max_iter,
        )
        return self._apply_posthoc_correction(result, use_tda=True)

    def gen_tda_vind(self):
        return gen_tda_vind(
            self.molecule,
            self.xc_functional,
            xc_params=self.xc_params,
            occupation_tolerance=self.occupation_tolerance,
            response_kernel_options=self.response_kernel_options,
        )

    def gen_tdhf_vind(self):
        return gen_tdhf_vind(
            self.molecule,
            self.xc_functional,
            xc_params=self.xc_params,
            occupation_tolerance=self.occupation_tolerance,
            response_kernel_options=self.response_kernel_options,
        )

    def kernel(self, nstates: int | None = None) -> TDDFTResult:
        from .execution import execute_response
        return execute_response(self, nstates, '_kernel_impl')

    def _kernel_impl(self, nstates: int | None = None) -> TDDFTResult:
        memory = self._memory_plan(nstates, rpa=True)
        mode = str(self.eigensolver).lower()
        if mode not in {"auto", "davidson"}:
            raise ValueError(
                f"Unsupported eigensolver={self.eigensolver!r}. Choose one of {{'auto', 'davidson'}}."
            )

        vind_tdhf = gen_tdhf_vind(
            self.molecule,
            self.xc_functional,
            xc_params=self.xc_params,
            occupation_tolerance=self.occupation_tolerance,
            response_kernel_options=self.response_kernel_options,
            _memory_plan=memory,
        )
        delta_eps = getattr(vind_tdhf, "delta_eps", None)
        if delta_eps is None:
            delta_eps = _restricted_delta_eps(self.molecule, self.occupation_tolerance)
        result = solve_casida_from_tdhf_operator(
            delta_eps,
            vind_tdhf,
            nstates=nstates,
            excitation_threshold=self.excitation_threshold,
            matrix_eps=self.matrix_eps,
            davidson_tol=self.davidson_tol,
            davidson_max_iter=self.davidson_max_iter,
            davidson_max_subspace=memory.max_subspace,
            davidson_initial_guess_count=self.davidson_initial_guess_count,
            tda_gradient_mode=self.tda_gradient_mode,
            eigenvector_adjoint_tol=self.eigenvector_adjoint_tol,
            eigenvector_adjoint_max_iter=self.eigenvector_adjoint_max_iter,
        )
        return self._apply_posthoc_correction(result, use_tda=False)
