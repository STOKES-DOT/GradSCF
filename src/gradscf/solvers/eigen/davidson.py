from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array
from collections.abc import Callable
from .._gram import _gram, _matmul
from ..types import DavidsonSpace, _check_recycle_size
from ._workload import _workload_reporter

def _symmetrize(matrix):
    return 0.5 * (matrix + matrix.T.conj())


_DEFAULT_MATMUL_PRECISION = "highest"

__all__ = []

DEFAULT_EIGEN_TOL = 1e-5
DEFAULT_EIGEN_MAXITER = 100


def _solver_dtype(dtype: jnp.dtype) -> jnp.dtype:
    dtype = jnp.dtype(dtype)
    if bool(jax.config.jax_enable_x64):
        if dtype == jnp.dtype(jnp.float32):
            return jnp.dtype(jnp.float64)
        if dtype == jnp.dtype(jnp.complex64):
            return jnp.dtype(jnp.complex128)
    return dtype


def _davidson_search_nroots(nroots: int, dim: int) -> int:
    nroots = max(1, min(int(nroots), int(dim)))
    return nroots


def _davidson_max_subspace(nroots: int, dim: int, max_subspace: int | None) -> int:
    if max_subspace is None:
        return min(int(dim), max(40, 4 * (int(nroots) + 1)))
    return min(int(dim), max(int(max_subspace), int(nroots) + 2))


def _residual_tol_with_dtype_slack(tol: float, dtype: jnp.dtype) -> Array:
    tol_arr = jnp.asarray(tol, dtype=dtype)
    return tol_arr + jnp.asarray(100.0, dtype=dtype) * jnp.asarray(
        jnp.finfo(dtype).eps,
        dtype=dtype,
    )


def _all_roots_converged(
    residual_norms: Array,
    tol: Array,
    *,
    valid: Array | None = None,
) -> Array:
    converged = jnp.isfinite(residual_norms) & (residual_norms <= tol)
    if valid is not None:
        converged = converged & valid
    return jnp.all(converged)


def _restart_qr_is_stable(r: Array) -> Array:
    # A retained orthonormal Ritz frame has R close to a signed identity.
    # The off-diagonal Frobenius norm bounds its spectral norm, so subtracting
    # it from the smallest diagonal magnitude bounds the smallest singular value.
    diagonal = jnp.diag(r)
    magnitudes = jnp.abs(diagonal)
    off_diagonal = jnp.linalg.norm(r - jnp.diag(diagonal))
    lower = jnp.min(magnitudes) - off_diagonal
    upper = jnp.max(magnitudes) + off_diagonal
    scale = jnp.maximum(1., jnp.linalg.norm(r))
    floor = jnp.sqrt(jnp.finfo(r.dtype).eps) * scale
    return lower > jnp.maximum(floor, upper / 4.)


def _safe_preconditioner_denominator(values: Array, floor: float, level_shift: float) -> Array:
    values = jnp.asarray(values)
    values = values - jnp.asarray(level_shift, dtype=values.dtype)
    sign = jnp.where(values < 0.0, -1.0, 1.0)
    return jnp.where(jnp.abs(values) < floor, sign * floor, values)


def _resolve_symmetric_linear_operator(
    matrix_or_matvec: Array | Callable[[Array], Array],
    *,
    size: int | None,
    diag: Array | None,
) -> tuple[Callable[[Array], Array], Array, int, jnp.dtype]:
    if callable(matrix_or_matvec):
        if size is None:
            raise ValueError("size is required when _davidson_lowest_symmetric receives a matvec.")
        if diag is None:
            raise ValueError("diag is required when _davidson_lowest_symmetric receives a matvec.")
        op_diag = jnp.asarray(diag)
        dim = int(size)
        dtype = _solver_dtype(op_diag.dtype)
        op_diag = op_diag.astype(dtype)

        def apply(vectors: Array) -> Array:
            arr = jnp.asarray(vectors, dtype=dtype)
            squeeze = arr.ndim == 1
            arr = arr.reshape(dim, -1)
            with jax.default_matmul_precision(_DEFAULT_MATMUL_PRECISION):
                out = jnp.asarray(matrix_or_matvec(arr), dtype=dtype).reshape(dim, -1)
            return out[:, 0] if squeeze else out

        return apply, op_diag.reshape(dim), dim, dtype

    matrix = _symmetrize(jnp.asarray(matrix_or_matvec))
    dim = int(matrix.shape[0])
    dtype = _solver_dtype(matrix.dtype)
    matrix = matrix.astype(dtype)

    def apply(vectors: Array) -> Array:
        arr = jnp.asarray(vectors, dtype=dtype)
        squeeze = arr.ndim == 1
        arr = arr.reshape(dim, -1)
        out = _matmul(matrix, arr)
        return out[:, 0] if squeeze else out

    return apply, jnp.diag(matrix), dim, dtype


def _projected_eigh(matrix, active):
    """Separate unused Ritz slots without amplifying diagonalization roundoff."""
    h = jnp.where(active[:, None] & active[None, :], _symmetrize(matrix), 0.)
    # The maximum absolute row sum bounds all active eigenvalues in
    # magnitude, even when the supplied preconditioner is a poor estimate.
    bound = jnp.max(jnp.sum(jnp.abs(h), axis=1))
    shift = jnp.where(bound > 0, 2 * bound, 1.)
    values, vectors = jnp.linalg.eigh(h + jnp.diag((~active) * shift))
    physical = jnp.arange(active.size) < jnp.sum(active)
    return values, vectors, physical


def _run_davidson(step, initial, max_iter, *, early_exit):
    """Both numerical Davidson kernels end their state with a done flag.

    Stop on convergence or exhaustion of correction directions. Raw callers
    can differentiate the iterations in reverse and need the static bound.
    """
    limit = int(max_iter)
    if not early_exit:
        return jax.lax.fori_loop(0, limit, step, initial)

    def running(carry):
        i, state = carry
        return (i < limit) & ~state[-1]

    def advance(carry):
        i, state = carry
        return i + 1, step(i, state)

    # A live preconditioner or captured operator can keep the loop on the
    # transpose path, even with stopped outputs, e.g. under workload callbacks.
    # Only the verified Ritz equations below are differentiated.
    def run(state):
        return jax.lax.while_loop(running, advance, (0, state))[1]

    forward, parameters = jax.closure_convert(run, initial)
    return forward(jax.tree.map(jax.lax.stop_gradient, initial),
                   *jax.tree.map(jax.lax.stop_gradient, parameters))


def _search_space(vectors, images, count, limit):
    """Collect the newest columns of the packed active prefix with their actions."""
    # Slice each RPA block before stacking to avoid a full doubled workspace.
    index = count - 1 - jnp.arange(min(limit, vectors[0].shape[1]))
    slots = jnp.maximum(index, 0)

    def select(blocks):
        return jnp.concatenate([jax.lax.stop_gradient(b)[:, slots] for b in blocks], axis=0)

    v, av = select(vectors), select(images)
    active = (index >= 0) & jnp.all(jnp.isfinite(v) & jnp.isfinite(av), axis=0)
    return DavidsonSpace(jnp.where(active, v, 0), jnp.where(active, av, 0), active)


def _davidson_lowest_symmetric(
    matrix_or_matvec: Array | Callable[[Array], Array],
    *,
    nroots: int,
    size: int | None = None,
    diag: Array | None = None,
    tol: float = DEFAULT_EIGEN_TOL,
    max_iter: int = DEFAULT_EIGEN_MAXITER,
    max_subspace: int | None = None,
    collapse_subspace: int | None = None,
    initial_guess_count: int | None = None,
    initial_vectors: Array | None = None,
    max_trial_vectors: int | None = None,
    positive_eig_threshold: float | None = None,
    preconditioner_floor: float = 1e-8,
    preconditioner_level_shift: float = 0.0,
    orth_eps: float = 1e-10,
    return_basis: bool = False,
    recycle_size: int = 0,
    workload_callback: Callable[[dict], None] | None = None,
    _progress=None,
    _early_exit=False,
) -> tuple[Array, Array, Array] | tuple[Array, Array, Array, DavidsonSpace]:
    """Approximate the lowest eigenpairs of a Hermitian matrix with Davidson.

    ``workload_callback`` opts into runtime action and iteration records.
    Its host callback timings include diagnostic overhead; leave it unset for
    clean timing. A restart that reuses cached operator images records a
    ``reuse`` event with zero applied columns. Records contain scalar metadata
    and the requested roots' residual norms, never physical vectors.
    Positive ``recycle_size`` appends stopped search vectors and their images.
    """

    _check_recycle_size(recycle_size)
    index_dtype = jnp.asarray(0).dtype

    apply, diag, dim, dtype = _resolve_symmetric_linear_operator(
        matrix_or_matvec,
        size=size,
        diag=diag,
    )
    if dim == 0:
        empty = jnp.zeros((0, 0), dtype=dtype)
        result = (jnp.zeros((0,), dtype=dtype), empty, jnp.asarray(True))
        return (*result, DavidsonSpace(empty, empty, jnp.zeros(0, bool))) if recycle_size else result

    nroots = max(1, min(int(nroots), dim))
    max_subspace = _davidson_max_subspace(nroots, dim, max_subspace)
    if collapse_subspace is None:
        collapse_subspace = min(dim, max(2 * nroots, nroots + 4))
    else:
        collapse_subspace = min(dim, max(int(collapse_subspace), nroots))

    if initial_guess_count is None:
        guess_count = nroots
    else:
        guess_count = max(nroots, int(initial_guess_count))
    if max_trial_vectors is None:
        trial_count = nroots
    else:
        trial_count = max(nroots, int(max_trial_vectors))
    trial_count = min(max_subspace, trial_count)
    # Retain the requested roots and leave room for correction vectors. A
    # restart mask must never exceed the allocated subspace, even while traced
    # in a branch that is not taken for an already converged diagonal problem.
    collapse_subspace = min(collapse_subspace, max(nroots, max_subspace-trial_count))
    workload = None if workload_callback is None else _workload_reporter(
        workload_callback, solver="symmetric_davidson", nroots=nroots,
        max_subspace=max_subspace, tolerance=jnp.asarray(tol, dtype=dtype),
    )
    missing_residuals = None if workload is None else jnp.full((nroots,), jnp.inf, dtype=dtype)

    def _apply_columns(vectors, *, iteration, purpose, effective_columns,
                       subspace_dim, residual_norms):
        if workload is None:
            return apply(vectors)
        return workload.apply(
            apply, vectors, iteration=iteration, purpose=purpose,
            effective_columns=effective_columns, subspace_dim=subspace_dim,
            residual_norms=residual_norms,
        )

    tol_arr = jnp.asarray(tol, dtype=dtype)
    orth_eps_arr = jnp.asarray(orth_eps, dtype=dtype)
    if positive_eig_threshold is None:
        positive_threshold_arr = None
    else:
        positive_threshold_arr = jnp.asarray(positive_eig_threshold, dtype=dtype)

    def _initial_state():
        if initial_vectors is None:
            guess_dim = min(dim, max_subspace, guess_count)
            guess_idx = jnp.argsort(diag)[:guess_dim]
            guess_basis = jax.nn.one_hot(guess_idx, dim, dtype=dtype).T
        else:
            guess_basis = jnp.asarray(initial_vectors, dtype=dtype)
            if (guess_basis.ndim != 2 or guess_basis.shape[0] != dim
                    or not nroots <= guess_basis.shape[1] <= max_subspace):
                raise ValueError("initial_vectors must have shape (size, m), nroots <= m <= max_subspace")
            guess_dim = guess_basis.shape[1]
            guess_basis = jax.lax.stop_gradient(guess_basis)
        guess_basis, _ = jnp.linalg.qr(guess_basis, mode="reduced")
        guess_abasis = _apply_columns(
            guess_basis, iteration=0, purpose="initial", effective_columns=guess_dim,
            subspace_dim=0, residual_norms=missing_residuals,
        )

        basis = jnp.zeros((dim, max_subspace), dtype=dtype)
        abasis = jnp.zeros((dim, max_subspace), dtype=dtype)
        basis = jax.lax.dynamic_update_slice(basis, guess_basis, (0, 0))
        abasis = jax.lax.dynamic_update_slice(abasis, guess_abasis, (0, 0))
        heff0 = _symmetrize(_gram(basis, abasis))

        active_mask = jnp.zeros((max_subspace,), dtype=bool)
        active_mask = jax.lax.dynamic_update_slice(
            active_mask,
            jnp.ones((guess_dim,), dtype=bool),
            (0,),
        )
        basis_dim0 = jnp.asarray(guess_dim, dtype=index_dtype)
        best_theta0 = jnp.zeros((nroots,), dtype=dtype)
        best_vecs0 = jnp.zeros((dim, nroots), dtype=dtype)
        best_residual0 = jnp.asarray(jnp.inf, dtype=dtype)
        converged0 = jnp.asarray(False)
        done0 = jnp.asarray(False)
        return (
            basis,
            abasis,
            heff0,
            active_mask,
            basis_dim0,
            best_theta0,
            best_vecs0,
            best_residual0,
            converged0,
            done0,
        )

    def _orthogonalize_against(vector: Array, columns: Array) -> Array:
        return vector - _matmul(columns, _matmul(columns.T.conj(), vector))

    def _append_new_columns(
        basis_in: Array,
        abasis_in: Array,
        heff_in: Array,
        active_mask_in: Array,
        basis_dim_in: Array,
        expand_cols: Array,
        expand_mask: Array,
        iteration: Array,
        residual_norms: Array | None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        def body_fun(col_idx: int, carry):
            appended_cols_cur, appended_mask_cur, appended_count_cur = carry
            accept_seed = jax.lax.dynamic_index_in_dim(
                expand_mask,
                col_idx,
                axis=0,
                keepdims=False,
            )
            raw_col = jax.lax.dynamic_slice(
                expand_cols,
                (0, col_idx),
                (dim, 1),
            ).reshape(dim)
            columns_so_far = jax.lax.cond(
                appended_count_cur > 0,
                lambda cols: cols,
                lambda cols: jnp.zeros_like(cols),
                appended_cols_cur,
            )
            candidate = _orthogonalize_against(raw_col, basis_in)
            candidate = _orthogonalize_against(candidate, columns_so_far)
            candidate = _orthogonalize_against(candidate, basis_in)
            candidate = _orthogonalize_against(candidate, columns_so_far)
            cand_norm = jnp.linalg.norm(candidate)
            accept = (accept_seed & (cand_norm > orth_eps_arr)
                      & (appended_count_cur < max_subspace-basis_dim_in))
            safe_norm = jnp.where(cand_norm > orth_eps_arr, cand_norm, 1.0)
            col = (candidate / safe_norm)[:, None]

            def do_update(update_carry):
                cols_upd, mask_upd, count_upd = update_carry
                cols_upd = jax.lax.dynamic_update_slice(cols_upd, col, (0, count_upd))
                mask_upd = jax.lax.dynamic_update_slice(
                    mask_upd,
                    jnp.asarray([True]),
                    (count_upd,),
                )
                return cols_upd, mask_upd, count_upd + jnp.asarray(1, dtype=index_dtype)

            return jax.lax.cond(accept, do_update, lambda x: x, carry)

        init_cols = jnp.zeros((dim, expand_cols.shape[1]), dtype=dtype)
        init_mask = jnp.zeros((expand_cols.shape[1],), dtype=bool)
        appended_cols, appended_mask, appended = jax.lax.fori_loop(
            0,
            expand_cols.shape[1],
            body_fun,
            (init_cols, init_mask, jnp.asarray(0, dtype=index_dtype)),
        )

        appended_abasis = _apply_columns(
            appended_cols, iteration=iteration, purpose="append",
            effective_columns=appended, subspace_dim=basis_dim_in,
            residual_norms=residual_norms,
        )

        def scatter_body(col_idx: int, carry):
            basis_cur, abasis_cur, active_mask_cur, offset = carry
            accept = jax.lax.dynamic_index_in_dim(
                appended_mask,
                col_idx,
                axis=0,
                keepdims=False,
            )
            target = basis_dim_in + offset
            col = jax.lax.dynamic_slice(appended_cols, (0, col_idx), (dim, 1))
            acol = jax.lax.dynamic_slice(appended_abasis, (0, col_idx), (dim, 1))

            def do_update(update_carry):
                basis_upd, abasis_upd, active_upd, offset_upd = update_carry
                basis_upd = jax.lax.dynamic_update_slice(basis_upd, col, (0, target))
                abasis_upd = jax.lax.dynamic_update_slice(abasis_upd, acol, (0, target))
                active_upd = jax.lax.dynamic_update_slice(
                    active_upd,
                    jnp.asarray([True]),
                    (target,),
                )
                return basis_upd, abasis_upd, active_upd, offset_upd + jnp.asarray(1, dtype=index_dtype)

            return jax.lax.cond(accept, do_update, lambda x: x, carry)

        basis_out, abasis_out, active_mask_out, _ = jax.lax.fori_loop(
            0,
            appended_cols.shape[1],
            scatter_body,
            (basis_in, abasis_in, active_mask_in, jnp.asarray(0, dtype=index_dtype)),
        )
        projected = _gram(basis_out, appended_abasis)

        def heff_body(col_idx: int, carry):
            heff_cur, offset = carry
            accept = jax.lax.dynamic_index_in_dim(
                appended_mask,
                col_idx,
                axis=0,
                keepdims=False,
            )
            target = basis_dim_in + offset
            proj = jax.lax.dynamic_slice(projected, (0, col_idx), (max_subspace, 1))
            proj_row = proj.T.conj()

            def do_update(update_carry):
                heff_upd, offset_upd = update_carry
                heff_upd = jax.lax.dynamic_update_slice(heff_upd, proj, (0, target))
                heff_upd = jax.lax.dynamic_update_slice(heff_upd, proj_row, (target, 0))
                return heff_upd, offset_upd + jnp.asarray(1, dtype=index_dtype)

            return jax.lax.cond(accept, do_update, lambda x: x, carry)

        heff_out, _ = jax.lax.fori_loop(
            0,
            appended_cols.shape[1],
            heff_body,
            (heff_in, jnp.asarray(0, dtype=index_dtype)),
        )
        return basis_out, abasis_out, heff_out, active_mask_out, basis_dim_in + appended

    def _restart_subspace(
        basis_in: Array,
        abasis_in: Array,
        eigvecs_in: Array,
        basis_dim_in: Array,
        iteration: Array,
        residual_norms: Array | None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        restart_coeff = eigvecs_in[:, :collapse_subspace]
        restarted_basis = _matmul(basis_in, restart_coeff)
        restarted_basis, r = jnp.linalg.qr(restarted_basis, mode="reduced")

        def reuse():
            # VZ = QR and H is fixed throughout this solve. Apply the same
            # right-hand transformation to the cached images HV.
            images = jax.lax.linalg.triangular_solve(
                r, _matmul(abasis_in, restart_coeff), left_side=False,
            )
            if workload is not None:
                workload.record(
                    "reuse", "restart", iteration=iteration, columns=0,
                    effective_columns=0, subspace_dim=basis_dim_in,
                    residual_norms=residual_norms,
                )
            return images

        def refresh():
            return _apply_columns(
                restarted_basis, iteration=iteration, purpose="restart",
                effective_columns=collapse_subspace, subspace_dim=basis_dim_in,
                residual_norms=residual_norms,
            )

        restarted_abasis = jax.lax.cond(_restart_qr_is_stable(r), reuse, refresh)

        basis_out = jnp.zeros((dim, max_subspace), dtype=dtype)
        abasis_out = jnp.zeros((dim, max_subspace), dtype=dtype)
        basis_out = jax.lax.dynamic_update_slice(basis_out, restarted_basis, (0, 0))
        abasis_out = jax.lax.dynamic_update_slice(abasis_out, restarted_abasis, (0, 0))
        heff_out = _symmetrize(_gram(basis_out, abasis_out))

        active_mask_out = jnp.zeros((max_subspace,), dtype=bool)
        active_mask_out = jax.lax.dynamic_update_slice(
            active_mask_out,
            jnp.ones((collapse_subspace,), dtype=bool),
            (0,),
        )
        return (
            basis_out,
            abasis_out,
            heff_out,
            active_mask_out,
            jnp.asarray(collapse_subspace, dtype=index_dtype),
        )

    def _step(
        _iter: int,
        state: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        (
            basis_cur,
            abasis_cur,
            heff_cur,
            active_mask_cur,
            basis_dim_cur,
            best_theta_cur,
            best_vecs_cur,
            best_residual_cur,
            converged_cur,
            done_cur,
        ) = state

        def _do_iteration(iter_state):
            iteration = None if workload is None else _iter + 1
            (
                basis_it,
                abasis_it,
                heff_it,
                active_mask_it,
                basis_dim_it,
                best_theta_it,
                best_vecs_it,
                best_residual_it,
                converged_it,
                _done_it,
            ) = iter_state

            sub_eigvals, sub_eigvecs, root_valid = _projected_eigh(heff_it, active_mask_it)
            if positive_threshold_arr is not None:
                root_valid &= sub_eigvals > positive_threshold_arr
                order = jnp.argsort(jnp.where(root_valid, sub_eigvals, jnp.inf))
                sub_eigvals = sub_eigvals[order]
                sub_eigvecs = sub_eigvecs[:, order]
                root_valid = root_valid[order]

            candidate_theta = sub_eigvals[:trial_count]
            candidate_coeff = sub_eigvecs[:, :trial_count]
            candidate_valid = root_valid[:trial_count]
            theta = candidate_theta[:nroots]
            coeff = candidate_coeff[:, :nroots]
            selected_valid = candidate_valid[:nroots]
            vecs = _matmul(basis_it, coeff)
            avecs = _matmul(abasis_it, coeff)
            residuals = avecs - vecs * theta[None, :]
            residual_norms = jnp.linalg.norm(residuals, axis=0)
            selected_residual_norms = jnp.where(
                selected_valid,
                residual_norms,
                jnp.asarray(jnp.inf, dtype=dtype),
            )
            max_residual = jnp.max(selected_residual_norms)
            converged_now = _all_roots_converged(
                residual_norms,
                tol_arr,
                valid=selected_valid,
            )
            if workload is not None:
                workload.record(
                    "iteration", "ritz", iteration=iteration, columns=0,
                    effective_columns=0, subspace_dim=basis_dim_it,
                    residual_norms=selected_residual_norms,
                )
            improve_best = (max_residual < best_residual_it) | converged_now
            best_theta_next = jnp.where(improve_best, theta, best_theta_it)
            best_vecs_next = jnp.where(improve_best, vecs, best_vecs_it)
            best_residual_next = jnp.where(improve_best, max_residual, best_residual_it)

            candidate_vecs = _matmul(basis_it, candidate_coeff)
            candidate_avecs = _matmul(abasis_it, candidate_coeff)
            candidate_residuals = (
                candidate_avecs - candidate_vecs * candidate_theta[None, :]
            )
            candidate_residual_norms = jnp.linalg.norm(candidate_residuals, axis=0)

            def _correction_body(root_idx: int, carry):
                new_cols_cur, new_mask_cur, new_count_cur = carry
                root_residual_norm = jax.lax.dynamic_index_in_dim(
                    candidate_residual_norms,
                    root_idx,
                    axis=0,
                    keepdims=False,
                )
                root_theta = jax.lax.dynamic_index_in_dim(
                    candidate_theta,
                    root_idx,
                    axis=0,
                    keepdims=False,
                )
                root_residual = jax.lax.dynamic_index_in_dim(
                    candidate_residuals,
                    root_idx,
                    axis=1,
                    keepdims=False,
                )
                root_is_valid = jax.lax.dynamic_index_in_dim(
                    candidate_valid,
                    root_idx,
                    axis=0,
                    keepdims=False,
                )
                root_needs_update = root_is_valid & (root_residual_norm > tol_arr)
                denom = _safe_preconditioner_denominator(
                    root_theta - diag,
                    preconditioner_floor,
                    preconditioner_level_shift,
                )
                raw_correction = root_residual / denom
                correction = raw_correction
                correction = _orthogonalize_against(correction, basis_it)
                correction = _orthogonalize_against(correction, new_cols_cur)
                corr_norm = jnp.linalg.norm(correction)
                # For an exact diagonal preconditioner on a diagonal operator,
                # the trial correction is parallel to the current Ritz vector.
                # Fall back to the unpreconditioned residual instead of stalling
                # or normalizing roundoff into a spurious search direction.
                roundoff_floor = (64*dim*jnp.finfo(dtype).eps
                                  * jnp.linalg.norm(raw_correction))
                stalled = corr_norm <= jnp.maximum(orth_eps_arr, roundoff_floor)
                fallback = _orthogonalize_against(root_residual, basis_it)
                fallback = _orthogonalize_against(fallback, new_cols_cur)
                correction = jnp.where(stalled, fallback, correction)
                corr_norm = jnp.linalg.norm(correction)
                accept = root_needs_update & (corr_norm > orth_eps_arr)
                safe_norm = jnp.where(corr_norm > orth_eps_arr, corr_norm, 1.0)
                correction = correction / safe_norm

                def _accept_update(carry_state):
                    cols_upd, mask_upd, count_upd = carry_state
                    cols_upd = jax.lax.dynamic_update_slice(
                        cols_upd,
                        correction[:, None],
                        (0, count_upd),
                    )
                    mask_upd = jax.lax.dynamic_update_slice(
                        mask_upd,
                        jnp.asarray([True]),
                        (count_upd,),
                    )
                    return cols_upd, mask_upd, count_upd + jnp.asarray(1, dtype=index_dtype)

                return jax.lax.cond(
                    accept,
                    _accept_update,
                    lambda x: x,
                    (new_cols_cur, new_mask_cur, new_count_cur),
                )

            init_new_cols = jnp.zeros((dim, trial_count), dtype=dtype)
            init_new_mask = jnp.zeros((trial_count,), dtype=bool)
            init_new_count = jnp.asarray(0, dtype=index_dtype)
            expand_cols, expand_mask, expand_count = jax.lax.fori_loop(
                0,
                trial_count,
                _correction_body,
                (init_new_cols, init_new_mask, init_new_count),
            )

            no_new = expand_count == 0
            overflow = basis_dim_it + expand_count > jnp.asarray(max_subspace, dtype=index_dtype)

            def _keep_current(_):
                return basis_it, abasis_it, heff_it, active_mask_it, basis_dim_it

            def _grow_or_restart(_):
                return jax.lax.cond(
                    overflow,
                    lambda __: _append_new_columns(
                        *_restart_subspace(
                            basis_it, abasis_it, sub_eigvecs, basis_dim_it, iteration,
                            selected_residual_norms,
                        ),
                        expand_cols,
                        expand_mask,
                        iteration,
                        selected_residual_norms,
                    ),
                    lambda __: _append_new_columns(
                        basis_it,
                        abasis_it,
                        heff_it,
                        active_mask_it,
                        basis_dim_it,
                        expand_cols,
                        expand_mask,
                        iteration,
                        selected_residual_norms,
                    ),
                    operand=None,
                )

            basis_next, abasis_next, heff_next, active_mask_next, basis_dim_next = jax.lax.cond(
                converged_now | no_new,
                _keep_current,
                _grow_or_restart,
                operand=None,
            )
            done_next = converged_now | no_new
            converged_flag_next = converged_it | converged_now
            return (
                basis_next,
                abasis_next,
                heff_next,
                active_mask_next,
                basis_dim_next,
                best_theta_next,
                best_vecs_next,
                best_residual_next,
                converged_flag_next,
                done_next,
            )

        return jax.lax.cond(done_cur, lambda s: s, _do_iteration, state)

    if _progress is None:
        final_state = _run_davidson(_step, _initial_state(), max_iter, early_exit=_early_exit)
    else:
        final_state = _progress.run(_step, _initial_state, dim, max_subspace, nroots,
                                    dtype, index_dtype, int(max_iter), diag.device, workload)
    (
        _basis,
        _abasis,
        _heff,
        _active_mask,
        _basis_dim,
        best_theta,
        best_vecs,
        _best_residual,
        converged,
        _done,
    ) = final_state
    result = (_basis, _abasis, _active_mask) if return_basis else (best_theta, best_vecs, converged)
    if recycle_size:
        return (*result, _search_space((_basis,), (_abasis,), _basis_dim, recycle_size))
    return result
