"""Real matrix-free RPA with metric-constrained first-order vector response."""

from dataclasses import replace
from functools import partial
from math import isfinite
from numbers import Integral

import jax
import jax.numpy as jnp

from ..operators import as_operator, validate_real_square, LinearOperator
from ..types import EigenSolverConfig, LinearSolverConfig, RPAResult
from ..diagnostics import require_converged_derivative
from ..linear.implicit import checked_linear_solve
from ..memory import gmres_workspace_elements
from .api import solve_hermitian
from .primal import _recycle
from .rpa import _davidson_lowest_tdhf, _rpa_start
from .response import _frame_action, _spectral_inputs
from .stable_rpa import solve_stable_rpa


def _metric(values):
    n = values.shape[0] // 2
    return jnp.concatenate([values[:n], -values[n:]], axis=0)


def _response_batch_limit(a, b, h):
    # An outer vmap is invisible to the action's own row microbatching.
    operators = (h,) if h is not None else (a, b)
    return min((op.max_response_batch for op in operators
                if isinstance(op, LinearOperator) and op.max_response_batch is not None),
               default=None)


def _response_width(vectors, linear, batch_limit=None):
    """Bound parallel GMRES storage without changing the requested restart."""
    if linear.method != "gmres":
        return 1
    n, count = vectors.shape
    per_root = vectors.dtype.itemsize * gmres_workspace_elements(n, min(n, linear.restart))
    # Apply the H action budget independently of the Krylov storage limit.
    return max(1, min(count, batch_limit or count, 8, (64 << 20) // per_root))


def _response_vectors(apply_h, values, vectors, diagonal, linear, width, joint):
    """Existing first-order metric-gauge expression, evaluated only under AD."""
    z0 = jax.lax.stop_gradient(vectors)
    w0 = jax.lax.stop_gradient(values)

    # Expose the linear dependence on the trial vector to JAX's transpose.
    # In particular the XC grid scan otherwise captures it as a residual.
    _, linear_h = jax.linearize(apply_h, jnp.zeros_like(z0[:, 0]))

    def root(k):
        z = z0[:, k]
        # U.T J dz=0 removes either a single root or an entire cluster.
        # In a Ritz frame the projected Sylvester equation separates by
        # column. Its complementary space includes negative-frequency modes.
        u = z0 if joint else z[:, None]
        ju = _metric(u)

        def dual_complement(v):
            return v - _frame_action(ju, u, v[:, None])[:, 0]

        def augmented(v):
            if joint:
                projected = _frame_action(u, ju, v[:, None])[:, 0]
                qv = v - projected
                return dual_complement(linear_h(qv) - w0[k] * _metric(qv)) + _metric(projected)
            return linear_h(v) - w0[k] * _metric(v) + ju @ (ju.T @ v)

        hz = apply_h(z)
        dhz = hz - jax.lax.stop_gradient(hz)
        rhs = -dual_complement(dhz)
        shifted = (jnp.concatenate([diagonal - w0[k], diagonal + w0[k]])
                   + jnp.sum(ju * ju, axis=1))
        floor = jnp.asarray(1e-8, dtype=z.dtype)
        denominator = jnp.where(
            jnp.abs(shifted) > floor, shifted, jnp.where(shifted < 0, -floor, floor)
        )
        precondition = lambda v: v / denominator
        # H is symmetric. In the joint gauge the operator is
        # Q.T (H - omega J) Q + (J U)(J U).T, Q = I - U (J U).T.
        # Reuse its action for the adjoint, including negative-frequency modes.
        dz, _ = checked_linear_solve(
            augmented, rhs, config=linear, symmetric=True,
            preconditioner=precondition, transpose_preconditioner=precondition,
        )
        return z + dz

    # Independent shifts, preconditioners and true residuals. Batching only
    # shares execution of the actions, not a common Krylov polynomial.
    indices = jnp.arange(values.size)
    if width == 1:
        return jax.lax.map(root, indices).T
    if width == values.size:
        return jax.vmap(root)(indices).T
    return jax.lax.map(root, indices, batch_size=width).T


@partial(jax.custom_jvp, nondiff_argnums=(0, 5, 6, 8))
def _lazy_response(operator, parameters, values, vectors, diagonal, linear, width, valid, joint):
    return vectors


@_lazy_response.defjvp
def _lazy_response_jvp(operator, linear, width, joint, primals, tangents):
    parameters, values, vectors, diagonal, valid = primals
    dparameters, _, _, _, _ = tangents
    attached = lambda physical: _response_vectors(
        lambda v: require_converged_derivative(operator(v, *physical), valid),
        values, vectors, diagonal, linear, width, joint)
    tangent = jax.jvp(attached, (parameters,), (dparameters,))[1]
    return _lazy_response(operator, parameters, values, vectors, diagonal,
                          linear, width, valid, joint), tangent


def _attach_response(apply_h, values, vectors, diagonal, config, response_config, valid, *,
                     joint=False, batch_limit=None):
    if (response_config is not None and response_config.method == "direct"
            and vectors.shape[0] > response_config.max_dense):
        raise ValueError("Direct response solve exceeds max_dense (requires 2*n)")
    linear = response_config or LinearSolverConfig(
        rtol=config.adjoint_tol, maxiter=config.adjoint_maxiter, restart=min(20, vectors.shape[0])
    )
    width = _response_width(vectors, linear, batch_limit)
    # The metric-gauge solver acts on vectors, so convert that input signature.
    # Keep validity explicit: captured bool tracers do not lift through nested JIT.
    operator, parameters, _ = _spectral_inputs(apply_h, vectors[:, 0])
    return _lazy_response(operator, parameters, values, jax.lax.stop_gradient(vectors),
                          diagonal, linear, width, valid, joint)


def solve_rpa(a, b, *, config=None, gap_tol=1e-8, stability_tol=1e-10, seed=0,
              response_config=None, h_operator=None, matrix_eps=1e-10,
              initial_vectors=None):
    """Real symmetric A/B RPA, matrix-free Davidson or bounded dense reference.

    Operator callers assert symmetry. Davidson screens A-B and A+B using
    independent lowest Ritz solves, with full-support deterministic guesses.
    Positive converged Ritz values are numerical diagnostics, NOT a rigorous
    global stability certificate: stability_certified is False for this path.
    Requested/guard physical residuals and positive metric norm are checked.
    First-order AD applies only to an entirely isolated requested root set.
    Vector-response solves are attached lazily and run only under AD.
    h_operator optionally supplies the exact coupled H=[[A,B],[B,A]] action.
    Its caller asserts equality for the complete parameter family, not merely
    at one numerical point. Stability, forward and AD then reuse this single
    fused product instead of separately applying A/B. No dense H is requested.
    initial_vectors supplies previous positive modes as (2*n, m) columns
    [X; Y] in the current excitation basis. Davidson reuses them only as
    numerical guesses. The independent stability checks still start cold.
    matrix_eps controls the existing Davidson metric regularization only.
    response_config optionally configures the shared response linear solve.
    Its direct capacity is n for dense reduction and 2*n for the structured
    metric equation; it does not change the forward eigensolver or gaps.
    """
    cfg = (
        EigenSolverConfig(gradient_mode="implicit_eigenvector")
        if config is None
        else config
    )
    if response_config is not None and not isinstance(response_config, LinearSolverConfig):
        raise TypeError("response_config must be a LinearSolverConfig")
    if cfg.value_min is not None:
        raise ValueError("value_min is a Hermitian interval control, not an RPA frequency window")

    if any(not isfinite(t) or t <= 0 for t in (gap_tol, stability_tol, matrix_eps)):
        raise ValueError("RPA tolerances must be finite and positive")
    if not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    ao, bo = as_operator(a), as_operator(b)
    validate_real_square(ao)
    validate_real_square(bo)
    if ao.shape != bo.shape:
        raise ValueError("RPA A and B must have matching shapes")
    n = ao.shape[0]
    if cfg.nroots > n:
        raise ValueError("nroots exceeds RPA dimension")
    hop = None if h_operator is None else as_operator(h_operator)
    if hop is not None:
        validate_real_square(hop)
        if hop.shape != (2*n, 2*n):
            raise ValueError("Coupled RPA operator shape must be (2*n, 2*n)")
    dtype = jnp.result_type(ao.dtype, bo.dtype, ao.dtype if hop is None else hop.dtype)
    if cfg.method == "dense":
        if initial_vectors is not None:
            raise ValueError("initial_vectors applies only to Davidson")
        if n > cfg.max_dense:
            raise ValueError("Dense RPA exceeds max_dense")
        eye = jnp.eye(n, dtype=dtype)
        if hop is None:
            dense_a, dense_b = ao.apply(eye), bo.apply(eye)
        else:
            blocks = hop.apply(jnp.concatenate((eye, jnp.zeros_like(eye)), axis=0))
            dense_a, dense_b = blocks[:n], blocks[n:]
        return solve_stable_rpa(
            dense_a,
            dense_b,
            config=cfg,
            gap_tol=gap_tol,
            stability_tol=stability_tol,
            response_config=response_config,
        )
    if ao.diagonal is None or bo.diagonal is None:
        raise ValueError("RPA Davidson requires diagonals of A and B")
    nsolve = min(cfg.nroots + 1, n)
    width = min(n, 40 if cfg.max_subspace is None else cfg.max_subspace)
    if width < min(n, nsolve + 2):
        raise ValueError(
            "max_subspace must include guard roots and two correction slots"
        )
    guess_count = min(width, max(2 * nsolve, cfg.initial_guess_count or 0))
    initial = _rpa_start(ao.diagonal, guess_count, cfg.atol, seed)
    if initial_vectors is not None:
        # Keep the leading mixed guesses and the cold guard during recycling.
        initial = _recycle(
            jnp.concatenate((initial, jnp.zeros_like(initial))), initial_vectors,
            nsolve, rpa=True, canonical=max(nsolve, cfg.initial_guess_count or 0),
        )
    structure = jnp.asarray(True)
    for original in (a, b):
        if not isinstance(original, LinearOperator):
            original = jnp.asarray(original)
            tol = (
                32 * jnp.finfo(dtype).eps * jnp.maximum(1.0, jnp.linalg.norm(original))
            )
            structure &= jnp.all(jnp.isfinite(original)) & (
                jnp.linalg.norm(original - original.T) <= tol
            )
    margins, residuals, checks = [], [], []
    for sign in (-1, 1):
        diag = ao.diagonal + sign * bo.diagonal
        def stability_action(x):
            if hop is not None:
                return hop.apply(jnp.concatenate((x, sign*x), axis=0))[:n]
            return ao.apply(x) + sign*bo.apply(x)
        op = LinearOperator(ao.shape, dtype, stability_action,
                            diagonal=diag, matmat=stability_action)
        state = solve_hermitian(
            op,
            config=replace(
                cfg, nroots=1, gradient_mode="eigenvalue_only", max_subspace=width
            ),
            initial_vectors=_rpa_start(diag, min(2, width), cfg.atol, seed),
        )
        state = jax.tree.map(jax.lax.stop_gradient, state)
        margins.append(state.values[0])
        residuals.append(state.residual_norms[0])
        checks.append(state.converged[0])
    margins, residuals = jnp.stack(margins), jnp.stack(residuals)
    stable = (
        structure
        & jnp.all(jnp.stack(checks))
        & jnp.all(margins > stability_tol + residuals)
    )

    def h(v):
        if hop is not None:
            return hop.apply(v)
        return jnp.concatenate(
            [ao.apply(v[:n]) + bo.apply(v[n:]), bo.apply(v[:n]) + ao.apply(v[n:])],
            axis=0,
        )

    def vind(rows):
        return _metric(h(rows.T)).T

    _, x, y, _ = _davidson_lowest_tdhf(
        lambda rows: jax.lax.stop_gradient(vind(rows)),
        nroots=nsolve,
        size=n,
        diag=ao.diagonal,
        tol=cfg.atol,
        max_iter=cfg.maxiter,
        max_subspace=width,
        orth_eps=min(1e-10, 0.01 * cfg.atol),
        matrix_eps=matrix_eps,
        initial_vectors=initial,
        reuse_linear_action=hop is not None and hop.reuse_linear_action,
        _early_exit=True,
    )
    metric_norm = jnp.sum(x * x - y * y, axis=0)
    z = (
        jnp.concatenate([x, y], axis=0)
        / jnp.sqrt(jnp.where(metric_norm > 0, metric_norm, 1.0))[None, :]
    )
    z = jax.lax.stop_gradient(z)
    applied = h(z)
    values = jnp.sum(z * applied, axis=0)
    physical_residuals = jnp.linalg.norm(applied - _metric(z) * values[None, :], axis=0)
    converged = (
        stable
        & (metric_norm > 0)
        & jnp.isfinite(values)
        & (values > gap_tol)
        & (physical_residuals <= cfg.atol)
    )
    distances = jnp.abs(values[: cfg.nroots, None] - values[None, :])
    distances = distances.at[jnp.arange(cfg.nroots), jnp.arange(cfg.nroots)].set(
        jnp.inf
    )
    isolated = jnp.all(
        distances
        > gap_tol + physical_residuals[: cfg.nroots, None] + physical_residuals[None, :]
    )
    response = jnp.all(converged) & isolated
    if cfg.gradient_mode == "implicit_eigenvector":
        z = _attach_response(
            h,
            values[: cfg.nroots],
            z[:, : cfg.nroots],
            ao.diagonal,
            cfg,
            response_config,
            response,
            batch_limit=_response_batch_limit(ao, bo, hop),
        )
        z = require_converged_derivative(z, response)
    else:
        z = z[:, : cfg.nroots]
    # Guards on both sides of masking are necessary: the outer guard invalidates
    # JVPs of the NaN branch; the inner one keeps its zero cotangent from silently
    # becoming a finite VJP after where discards the outer NaN cotangent.
    values = require_converged_derivative(values[: cfg.nroots], response)
    values = require_converged_derivative(jnp.where(stable, values, jnp.nan), response)
    z = jnp.where(stable, z, jnp.nan)
    if cfg.gradient_mode == "implicit_eigenvector":
        z = require_converged_derivative(z, response)
    return RPAResult(
        values,
        z[:n],
        z[n:],
        physical_residuals[: cfg.nroots],
        converged[: cfg.nroots],
        stable,
        jnp.broadcast_to(response, (cfg.nroots,)),
        margins,
        jnp.asarray(False),
        residuals,
    )
