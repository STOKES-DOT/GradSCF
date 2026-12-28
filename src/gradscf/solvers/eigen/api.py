"""One real Hermitian solve with explicitly selected differentiable observables."""

import jax
import jax.numpy as jnp
from ..operators import as_operator, validate_real_square
from ..diagnostics import require_converged_derivative
from ..types import (
    EigenSolverConfig,
    EigenResponseConfig,
    LinearSolverConfig,
    EigenResult,
)
from .primal import davidson_start, solve_ritz
from .response import _ResponseBudget, _frame_action, attach_spectral_response, spectral_values
from ..memory import apply_columns, plan_hermitian
from gradscf._memory import array_storage_bytes, tree_storage_bytes, validate_reserved_bytes


def solve_hermitian(
    matrix_or_operator, *, config=None, response=None, probes=None, initial_vectors=None,
    initial_search=None,
    max_memory=None, reserved_bytes=0, _batch_size=None,
    workload_callback=None, _return_residual_inf=False,
    resume=None, progress_file=None, checkpoint_interval=None, operator_id=None,
):
    """Solve once; differentiate isolated eigenpairs or an isolated subspace.

    Subspace mode permits internal degeneracy and exposes only invariant AD
    outputs. Static targets keep JIT shapes fixed. Raw Ritz diagnostics include
    one available guard root; no automatic dimension expansion at a crossing.
    Legacy config AD controls remain honored when response is omitted (also
    used by RPA); combining nondefault legacy controls with response is an error.
    Optional max_memory budgets known primal and implicit-response arrays in
    decimal MB. The phases share the original budget, with one runtime reserve;
    a response retains returned Ritz data and optional search columns.
    Set config.recycle_size to export up to that many recent Davidson
    vectors and their same-operator images in result.search. Both are stopped.
    At a new geometry pass transported search columns as initial_search.
    In this mode initial_vectors holds transported Ritz roots. Independent
    cold and guard probes are added and all images are recomputed.
    reserved_bytes declares caller data and opaque operator scratch. Compilation,
    library scratch and arbitrary outer derivative storage are not a cap.

    Optional eager Davidson progress stores the bounded basis and its operator
    images every five iterations by default. Supply resume to reload a previous
    boundary, and progress_file to keep writing. A LinearOperator requires a
    stable operator_id identifying every parameter of the action. An explicit
    matrix is hashed directly. The diagonal and numerical controls must match.
    New initial vectors, dense solves, value_min and JAX transformations are
    incompatible with resume. The final Ritz verification still runs.
    """
    reserved_bytes = validate_reserved_bytes(reserved_bytes)
    cfg = EigenSolverConfig() if config is None else config
    if response is None:
        response = EigenResponseConfig(
            target=(
                "eigenpairs"
                if cfg.gradient_mode == "implicit_eigenvector"
                else "eigenvalues"
            ),
            linear_config=LinearSolverConfig(
                rtol=cfg.adjoint_tol, maxiter=cfg.adjoint_maxiter, restart=40
            ),
        )
    elif (
        cfg.gradient_mode != "eigenvalue_only"
        or cfg.adjoint_tol != 1e-10
        or cfg.adjoint_maxiter != 100
    ):
        raise ValueError("Use response controls or legacy config AD controls, not both")
    if not isinstance(response, EigenResponseConfig):
        raise TypeError("response must be an EigenResponseConfig")
    a = None if hasattr(matrix_or_operator, "matvec") else jnp.asarray(matrix_or_operator)
    op = as_operator(matrix_or_operator if a is None else a)
    validate_real_square(op)
    n, k = op.shape[0], cfg.nroots
    source_arrays = () if max_memory is None else (a, op.diagonal, probes, initial_vectors, initial_search)
    if initial_search is not None:
        if cfg.method != "davidson":
            raise ValueError("initial_search applies only to Davidson")
        initial_vectors = davidson_start(op.diagonal, cfg, initial_vectors,
                                         initial_search=initial_search)
    if probes is not None:
        if response.target != "subspace":
            raise ValueError("probes require a subspace response")
        probes = jnp.asarray(probes)
        if probes.ndim not in (1, 2) or probes.shape[0] != n:
            raise ValueError("Projector probes must have shape (n,) or (n,nvec)")
        if not jnp.issubdtype(probes.dtype, jnp.floating):
            raise NotImplementedError(
                "Projector probes must be real floating-point data"
            )
        probes = probes.astype(jnp.result_type(probes.dtype, op.dtype))
    if max_memory is not None:
        if initial_vectors is not None:
            initial_vectors = jnp.asarray(initial_vectors)
            if (initial_vectors.ndim != 2 or initial_vectors.shape[0] != n
                    or initial_vectors.shape[1] < min(k+1, n)):
                raise ValueError("initial_vectors must have shape (size, m), "
                                 "including requested roots and the boundary root")
        cfg, _, _batch_size = plan_hermitian(n, op.dtype, cfg, max_memory,
            resident_bytes=reserved_bytes + array_storage_bytes(
                *source_arrays, probes, initial_vectors),
            initial_columns=0 if initial_vectors is None else initial_vectors.shape[1],
            device=getattr(op.diagonal, "device", None))
    structure = jnp.asarray(True)
    if a is not None:
        symmetry_tol = (
            32 * jnp.finfo(a.dtype).eps * jnp.maximum(1.0, jnp.linalg.norm(a))
        )
        structure = jnp.all(jnp.isfinite(a)) & (
            jnp.linalg.norm(a - a.T) <= symmetry_tol
        )
    continuation = None
    if any(x is not None for x in (resume, progress_file, checkpoint_interval, operator_id)):
        from ._continuation import davidson_progress
        continuation = davidson_progress(a, op, cfg, structure, _batch_size, initial_vectors,
                                         operator_id, resume, progress_file, checkpoint_interval)
    roots = solve_ritz(
        op, cfg, initial_vectors=initial_vectors, structure_valid=structure,
        batch_size=_batch_size,
        _progress=continuation,
        workload_callback=workload_callback,
        return_residual_inf=_return_residual_inf,
    )
    x = roots.vectors[:, :k]
    if k < n:
        gap = roots.values[k] - roots.values[k - 1]
        threshold = (
            response.gap_atol
            + response.gap_rtol
            * jnp.maximum(jnp.abs(roots.values[k]), jnp.abs(roots.values[k - 1]))
            + roots.residual_norms[k]
            + roots.residual_norms[k - 1]
        )
        known_end = (~roots.present[k]) & roots.complete & jnp.all(roots.present[:k])
        gap = jnp.where(known_end, jnp.inf, gap)
        separated = known_end | (roots.present[k] & (gap > threshold))
    else:
        gap = jnp.asarray(jnp.inf, x.dtype)
        separated = jnp.asarray(True)
    guard_valid = jnp.all(roots.converged[k:] | (~roots.present[k:] & roots.complete))
    all_converged = jnp.all(roots.converged[:k]) & guard_valid
    search = roots.search
    if search is not None:
        search = search._replace(active=search.active & all_converged)
    valid = all_converged & separated
    if cfg.value_min is not None:
        lower_margin = (
            response.gap_atol
            + response.gap_rtol * (abs(cfg.value_min) + roots.lower_gap)
            + roots.lower_residual
        )
        valid &= (roots.lower_gap > lower_margin) & (roots.lower_residual <= cfg.atol)
    if response.target != "subspace":
        distance = jnp.abs(roots.values[:k, None] - roots.values[None, :])
        scale = jnp.maximum(
            jnp.abs(roots.values[:k, None]), jnp.abs(roots.values[None, :])
        )
        threshold = (
            response.gap_atol
            + response.gap_rtol * scale
            + roots.residual_norms[:k, None]
            + roots.residual_norms[None, :]
        )
        distance = distance.at[jnp.arange(k), jnp.arange(k)].set(jnp.inf)
        valid &= jnp.all((distance > threshold) | ~roots.present[None, :])

    # Validity is an explicit response input and is checked on every returned
    # observable. Capturing its nondifferentiable tracer inside this operator
    # bypasses closure_convert's differentiable-parameter hoisting and leaks
    # it across a nested JIT/higher derivative.
    apply = lambda v: apply_columns(op, v, _batch_size)
    budget = None
    if max_memory is not None:
        held = (source_arrays, probes, initial_vectors, roots, gap, valid,
                structure, guard_valid, all_converged, separated)
        if response.target != 'subspace':
            held += (distance, scale, threshold)
        budget = _ResponseBudget(float(max_memory), reserved_bytes+tree_storage_bytes(held))

    projection = trace = None
    if response.target == "subspace":
        if probes is not None:
            if k == n:
                projection = probes
            else:
                y = attach_spectral_response(apply, x, config=response.linear_config,
                                             valid=valid, _budget=budget, search=search)
                projection = _frame_action(y, y, probes)
            projection = require_converged_derivative(projection, valid)
        trace = (jnp.sum(x*apply(x)) if k == n else
                 jnp.sum(spectral_values(apply, x, config=response.linear_config,
                                          valid=valid, _budget=budget, search=search)))
        trace = require_converged_derivative(trace, valid)
        values = vectors = None
        converged = all_converged
        response_valid = valid
    else:
        # One matrix root, with separate rank-one charts for isolated columns.
        # An outer vmap of custom_root fails under nested JIT/third derivatives
        # on JAX 0.10; a scan also drops higher terms. Columnwise checked linear
        # solves stay inside the single implicit root instead.
        values = spectral_values(
            apply, x, config=response.linear_config, valid=valid, isolated=True,
            _budget=budget, search=search)
        values = require_converged_derivative(values, valid)
        if response.target == "eigenpairs":
            vectors = attach_spectral_response(
                apply, x, config=response.linear_config, valid=valid, isolated=True,
                _budget=budget, search=search)
            vectors = require_converged_derivative(vectors, valid)
        else:
            vectors = x
        converged = roots.converged[:k]
        response_valid = jnp.broadcast_to(valid, (k,))
    status = jnp.where(~converged, 1, jnp.where(response_valid, 0, 2))
    result = EigenResult(
        values,
        vectors,
        roots.residual_norms[:k],
        converged,
        status,
        response_valid,
        gap,
        roots.values,
        roots.vectors,
        roots.residual_norms,
        roots.present,
        roots.lower_gap,
        roots.lower_residual,
        projection,
        trace,
        search=search,
    )
    if _return_residual_inf:
        return result, roots.residual_inf_norms
    return result
