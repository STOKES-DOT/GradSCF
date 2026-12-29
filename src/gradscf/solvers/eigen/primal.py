"""Shared numerical Ritz solve and diagnostics, with no differentiated outputs."""

from typing import NamedTuple
import jax
import jax.numpy as jnp
from .dense import dense_vectors
from .davidson import _davidson_lowest_symmetric, _davidson_max_subspace, _gram, _projected_eigh
from ..memory import apply_columns
from ..types import DavidsonSpace
from ._workload import _workload_reporter, _tree_norm


class RitzResult(NamedTuple):
    values: object
    vectors: object
    residual_norms: object
    converged: object
    present: object
    complete: object
    lower_gap: object
    lower_residual: object
    residual_inf_norms: object | None
    search: DavidsonSpace | None = None


def _cold_start(diagonal, config, count, width, dtype):
    n = diagonal.size
    requested = 2 * count if config.initial_guess_count is None else config.initial_guess_count
    guess_count = min(width, max(count, requested))
    guesses = jax.nn.one_hot(jnp.argsort(diagonal)[:count], n, dtype=dtype).T
    initial = jax.random.normal(
        jax.random.PRNGKey(config.seed), (n, guess_count), dtype=dtype
    ) / jnp.sqrt(float(n))
    return initial.at[:, :count].add(guesses)


def _recycle(cold, previous, count, *, rpa=False, canonical=0):
    """Retain the leading cold search block and an independent guard direction."""
    previous = jax.lax.stop_gradient(jnp.asarray(previous))
    if jnp.iscomplexobj(previous):
        raise NotImplementedError("Davidson warm starts require real vectors")
    n = cold.shape[0] // 2 if rpa else cold.shape[0]
    if (previous.ndim != 2 or previous.shape[0] != cold.shape[0]
            or not 1 <= previous.shape[1] <= n):
        raise ValueError("initial_vectors must contain columns in the current excitation space")
    protected = max(count, canonical + 1)
    keep = min(previous.shape[1], count - 1, max(0, cold.shape[1] - protected))
    if not keep:
        return cold
    x = previous[:, :keep].astype(cold.dtype)
    # Only the oversampling slots can be reused. Rank loss after orbital
    # transport or a failed previous solve restores the entire cold block.
    gram = x[:n].T @ x[:n]
    if rpa:
        gram -= x[n:].T @ x[n:]
    valid = jnp.all(jnp.isfinite(gram)) & (
        jnp.linalg.eigvalsh(gram)[0] > jnp.sqrt(jnp.finfo(x.dtype).eps))
    return cold.at[:, -keep:].set(jnp.where(valid, x, cold[:, -keep:]))


def _augment_search(guesses, initial_search, capacity, *, rpa=False):
    """Append transported directions without replacing cold probes or Ritz seeds."""
    if initial_search is None:
        return guesses
    search = jax.lax.stop_gradient(jnp.asarray(initial_search))
    n = guesses.shape[0] // 2 if rpa else guesses.shape[0]
    if (search.ndim != 2 or search.shape[0] != guesses.shape[0]
            or not 1 <= search.shape[1] <= n):
        raise ValueError("initial_search must contain columns in the current excitation space")
    if jnp.iscomplexobj(search):
        raise NotImplementedError("Davidson warm starts require real vectors")
    start = guesses.shape[1]
    count = min(search.shape[1], min(n, capacity) - start)
    if count <= 0:
        return guesses
    search = search[:, :count].astype(guesses.dtype)

    def extend(seed, extra):
        q, _ = jnp.linalg.qr(seed, mode="reduced")
        frame = jnp.pad(q, ((0, 0), (0, count)))

        def append(i, basis):
            v = extra[:, i]
            for _ in range(2):
                v = v - basis @ (basis.T @ v)
            length = jnp.linalg.norm(v)

            def fallback():
                # A least-covered coordinate always has a nonzero projection
                # on the complement while the frame has fewer than n columns.
                j = jnp.argmin(jnp.sum(basis**2, axis=1))
                cold = jax.nn.one_hot(j, n, dtype=basis.dtype) - basis @ basis[j]
                return cold / jnp.linalg.norm(cold)

            independent = jnp.isfinite(length) & (length > jnp.sqrt(jnp.finfo(v.dtype).eps))
            column = jax.lax.cond(independent, lambda: v / length, fallback)
            return basis.at[:, start + i].set(column)

        return jax.lax.fori_loop(0, count, append, frame)[:, start:]

    if rpa:
        # Independent plus/minus sectors are required by the paired basis.
        x, y = jnp.split(guesses, 2)
        u, v = jnp.split(search, 2)
        plus, minus = extend(x + y, u + v), extend(x - y, u - v)
        extra = .5 * jnp.concatenate((plus + minus, plus - minus))
    else:
        extra = extend(guesses, search)
    return jnp.concatenate((guesses, extra), axis=1)


def davidson_start(diagonal, config, previous, *, initial_search=None):
    """Complete transported Ritz and search columns with cold probes and a guard."""
    if (previous is None and initial_search is None) or config.method == "dense":
        return None
    if diagonal is None:
        raise ValueError("Davidson requires an operator diagonal approximation")
    n = diagonal.size
    count = min(config.nroots + 1, n)
    width = _davidson_max_subspace(count, n, config.max_subspace)
    cold = _cold_start(diagonal, config, count, width, diagonal.dtype)
    guesses = cold if previous is None else _recycle(cold, previous, count)
    return _augment_search(guesses, initial_search, width)


def solve_ritz(operator, config, *, initial_vectors=None, structure_valid=True,
               batch_size=None, workload_callback=None, return_residual_inf=False,
               include_guard=True, _progress=None):
    """Reserve a boundary root for spectral response, optional for primal search directions."""
    n, k = operator.shape[0], config.nroots
    count = min(k + int(include_guard), n)
    if k > n:
        raise ValueError("nroots exceeds operator dimension")
    apply = lambda v: apply_columns(operator, v, batch_size)
    complete = jnp.asarray(False)
    present = jnp.ones(count, dtype=bool)
    lower_gap, lower_residual = jnp.asarray(jnp.inf, operator.dtype), jnp.asarray(
        0.0, operator.dtype
    )
    workload = search = None
    if config.method == "dense":
        if initial_vectors is not None:
            raise ValueError("initial_vectors applies only to Davidson")
        x = dense_vectors(
            operator,
            nroots=count if config.value_min is None else n,
            max_dense=config.max_dense,
            batch_size=batch_size,
        )
        complete = jnp.asarray(True)
        if config.value_min is not None:
            all_applied = apply(x)
            theta = jnp.sum(x * all_applied, axis=0)
            nearest = jnp.argmin(jnp.abs(theta - config.value_min))
            lower_gap = jnp.abs(theta[nearest] - config.value_min)
            lower_residual = jnp.linalg.norm(
                all_applied[:, nearest] - x[:, nearest] * theta[nearest]
            )
            order = jnp.argsort(jnp.where(theta > config.value_min, theta, jnp.inf))[
                :count
            ]
            present = theta[order] > config.value_min
            x = x[:, order] * present[None, :]
    else:
        if operator.diagonal is None:
            raise ValueError("Davidson requires an operator diagonal approximation")
        if config.max_subspace is not None and config.max_subspace < min(n, count + 2):
            raise ValueError(
                "max_subspace must include nroots plus one boundary root and two expansion slots (or the full dimension)"
            )
        width = _davidson_max_subspace(count, n, config.max_subspace)
        workload = _workload_reporter(
            workload_callback, solver='symmetric_davidson', nroots=count,
            max_subspace=width, tolerance=config.atol)
        if initial_vectors is None and (_progress is None or _progress.resume is None):
            initial_vectors = _cold_start(operator.diagonal, config, count, width, operator.dtype)
        elif initial_vectors is not None and jnp.iscomplexobj(initial_vectors):
            raise NotImplementedError("Public solvers require real initial vectors")
        scale = jnp.maximum(1.0, jnp.max(jnp.abs(operator.diagonal)))
        numerical = _davidson_lowest_symmetric(
            lambda v: jax.lax.stop_gradient(apply(v)),
            nroots=count,
            size=n,
            diag=operator.diagonal,
            tol=config.atol,
            max_iter=config.maxiter,
            max_subspace=width,
            collapse_subspace=config.collapse_subspace,
            max_trial_vectors=config.max_trial_vectors,
            initial_vectors=initial_vectors,
            orth_eps=jnp.minimum(1e-10, 0.01 * config.atol / scale),
            positive_eig_threshold=config.value_min,
            return_basis=config.value_min is not None,
            recycle_size=config.recycle_size,
            workload_callback=workload,
            _progress=_progress,
            _early_exit=True,
        )
        if config.recycle_size:
            numerical, search = numerical[:3], numerical[3]
        if config.value_min is None:
            _, x, _ = numerical
        else:
            basis, abasis, active = numerical
            # Audit the final bounded basis, including the case where fewer
            # than k+1 eigenvalues exist in the selected interval. No second
            # Davidson run or full physical operator materialization.
            theta, coeff, actual = _projected_eigh(basis.T @ abasis, active)
            nearest = jnp.argmin(
                jnp.where(actual, jnp.abs(theta - config.value_min), jnp.inf)
            )
            lower_gap = jnp.abs(theta[nearest] - config.value_min)
            lower_residual = jnp.linalg.norm(
                abasis @ coeff[:, nearest]
                - (basis @ coeff[:, nearest]) * theta[nearest]
            )
            eligible = (theta > config.value_min) & actual
            order = jnp.argsort(jnp.where(eligible, theta, jnp.inf))[:count]
            present = eligible[order]
            x = (basis @ coeff[:, order]) * present[None, :]
            complete = jnp.all(active) & (width == n)
    x = jax.lax.stop_gradient(x)
    if workload is not None:
        workload.record('apply_start', 'final_ritz_verify', iteration=None,
            columns=x.shape[1], effective_columns=jnp.sum(present), subspace_dim=None,
            residual_norms=jnp.full((count,), jnp.inf), action_norm=_tree_norm(x))
    ax = apply(x)
    values = jnp.sum(x * ax, axis=0)
    residual_vectors = ax - x * values[None, :]
    residual = jnp.linalg.norm(residual_vectors, axis=0)
    residual_inf_norms = (jnp.max(jnp.abs(residual_vectors), axis=0)
                          if return_residual_inf else None)
    if workload is not None:
        workload.record('apply_end', 'final_ritz_verify', iteration=None,
            columns=x.shape[1], effective_columns=jnp.sum(present), subspace_dim=None,
            residual_norms=jnp.where(present, residual, jnp.inf), action_norm=_tree_norm(ax))
    orth = jnp.linalg.norm(_gram(x, x) - jnp.diag(present.astype(x.dtype)))
    valid = (
        jnp.isfinite(values)
        & present
        & (residual <= config.atol)
        & structure_valid
        & (orth <= 128 * jnp.finfo(x.dtype).eps * max(n, 1))
    )
    return jax.tree.map(
        jax.lax.stop_gradient,
        RitzResult(
            values, x, residual, valid, present, complete, lower_gap, lower_residual,
            residual_inf_norms, search,
        ),
    )
