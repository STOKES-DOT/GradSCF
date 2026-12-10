"""Matched CPU FP64 matrix-free RPA benchmark.

Run from the repository root:
PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python tests/comparisons/compare_smo_gd.py --n 2000 --nroots 12

Use --method in separate processes for per-method process peak RSS. Action
counts come from a separate instrumented replay when --count-actions is set.
"""

import argparse
import json
import os
import platform
import resource
import sys
from statistics import median
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from gradscf.solvers import LinearOperator, solve_smo_gd
from gradscf.solvers.eigen.rpa import _davidson_lowest_tdhf


def model(n, nroots, seed):
    """Use stable, real diagonal-plus-low-rank A and low-rank B."""
    rng = np.random.default_rng(seed)
    rank = min(n, 8)
    qa, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    qb, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    d = jnp.linspace(0.8, 3.0, n)
    ua = jnp.asarray(qa * np.sqrt(np.linspace(0.08, 0.28, rank)))
    ub = jnp.asarray(qb * np.sqrt(np.linspace(0.04, 0.10, rank)))
    order = jnp.argsort(d + jnp.sum(ua**2, axis=1))
    initial = jax.nn.one_hot(order[:nroots], n, dtype=d.dtype).T
    support = rng.standard_normal((n, nroots))
    initial += .02 * support / np.linalg.norm(support, axis=0)
    return d, ua, ub, initial


def operator(diagonal, factor, observer=None):
    def action(x):
        if observer is not None:
            columns = 1 if x.ndim == 1 else x.shape[1]
            jax.debug.callback(observer, jnp.asarray(columns), ordered=True)
        scaled = diagonal * x if x.ndim == 1 else diagonal[:, None] * x
        return scaled + factor @ (factor.T @ x)

    n = diagonal.size
    return LinearOperator(
        (n, n), diagonal.dtype, action, diagonal=diagonal + jnp.sum(factor**2, axis=1),
        matmat=action,
    )


def make_solver(method, args, observer=None):
    def solve(d, ua, ub, initial):
        a = operator(d, ua, observer)
        b = operator(jnp.zeros_like(d), ub, observer)

        if method == "davidson":
            def vind(rows):
                x, y = jnp.split(rows.T, 2, axis=0)
                return jnp.concatenate(
                    (a.apply(x) + b.apply(y), -(b.apply(x) + a.apply(y))), axis=0
                ).T

            values, x, y, converged = _davidson_lowest_tdhf(
                vind, size=d.size, diag=a.diagonal, nroots=args.nroots,
                tol=args.atol, max_iter=args.maxiter, max_subspace=args.davidson_space,
                initial_vectors=initial,
            )
            return values, x, y, converged, None

        result = solve_smo_gd(
            a, b, nroots=args.nroots, atol=args.atol, maxiter=args.maxiter,
            max_subspace=2 * args.davidson_space, initial_vectors=initial,
        )
        statistics = (result.iterations, result.matvec_count, result.restarts)
        return result.values, result.x, result.y, result.converged, statistics

    return jax.jit(solve) if method == "davidson" else solve


@jax.jit
def physical_checks(d, ua, ub, values, x, y):
    a = operator(d, ua)
    b = operator(jnp.zeros_like(d), ub)
    rx = a.apply(x) + b.apply(y) - x * values[None, :]
    ry = b.apply(x) + a.apply(y) + y * values[None, :]
    residuals = jnp.sqrt(jnp.sum(jnp.abs(rx)**2 + jnp.abs(ry)**2, axis=0))
    gram = x.conj().T @ x - y.conj().T @ y
    metric_error = jnp.max(jnp.abs(gram - jnp.eye(values.size)))
    return residuals, metric_error


def measure(solver, problem):
    tick = perf_counter()
    result = jax.block_until_ready(solver(*problem))
    return perf_counter() - tick, result


def benchmark(method, args, problem):
    solver = make_solver(method, args)
    first_seconds, _ = measure(solver, problem)
    warm_seconds = []
    for _ in range(args.repeats):
        elapsed, result = measure(solver, problem)
        warm_seconds.append(elapsed)
    values, x, y, converged, statistics = result
    residuals, metric_error = physical_checks(*problem[:3], values, x, y)
    values, residuals = map(np.asarray, (values, residuals))
    correct = (
        np.all(converged)
        and np.all(np.isfinite(values) & (values > 0))
        and np.all(np.isfinite(residuals) & (residuals <= args.atol))
        and float(metric_error) <= 1e-8
    )
    record = {
        "method": method,
        "execution": "jit" if method == "davidson" else "eager",
        "projected_capacity": 2 * args.davidson_space,
        "compile_and_first_seconds": first_seconds,
        "warm_seconds": warm_seconds,
        "warm_median_seconds": median(warm_seconds),
        "converged": bool(np.all(converged)),
        "physical_checks_passed": bool(correct),
        "values_hartree": np.where(np.isfinite(values), values, None).tolist(),
        "residual_norms_hartree": np.where(np.isfinite(residuals), residuals, None).tolist(),
        "max_metric_orthogonality_error": float(metric_error) if np.isfinite(metric_error) else None,
    }
    if statistics is not None:
        iterations, matvec_count, restarts = map(int, statistics)
        record.update(iterations=iterations, solver_matvec_count=matvec_count, restarts=restarts)
    if args.count_actions:
        counts = []
        instrumented = make_solver(method, args, lambda columns: counts.append(int(columns)))
        jax.block_until_ready(instrumented(*problem))
        jax.effects_barrier()
        record.update(diagnostic_block_calls=len(counts), diagnostic_action_columns=sum(counts))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000, help="Number of resonant transitions")
    parser.add_argument("--nroots", type=int, default=10)
    parser.add_argument("--method", choices=("both", "davidson", "smo_gd"), default="both")
    parser.add_argument("--davidson-space", type=int, help="Per-sector Davidson capacity")
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=39)
    parser.add_argument("--count-actions", action="store_true", help="Run an untimed diagnostic replay")
    args = parser.parse_args()
    if not (1 <= args.nroots < args.n and args.maxiter > 0 and args.repeats > 0):
        parser.error("Require 1 <= nroots < n and positive maxiter and repeats")
    if not np.isfinite(args.atol) or args.atol <= 0 or args.seed < 0:
        parser.error("Require a finite positive atol and nonnegative seed")
    if args.davidson_space is None:
        args.davidson_space = min(args.n, max(16, 4 * args.nroots))
    if not (min(args.n, args.nroots + 2) <= args.davidson_space <= args.n):
        parser.error("Require min(n, nroots + 2) <= davidson-space <= n")
    if jax.default_backend() != "cpu":
        parser.error("Set JAX_PLATFORMS=cpu for this benchmark")

    problem = model(args.n, args.nroots, args.seed)
    jax.block_until_ready(problem)
    methods = ("davidson", "smo_gd") if args.method == "both" else (args.method,)
    results = [benchmark(method, args, problem) for method in methods]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record = dict(
        platform=platform.platform(), jax_version=jax.__version__, backend=jax.default_backend(),
        threads={name: os.getenv(name) for name in
                 ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        dtype="float64", process_peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
        model="positive diagonal + rank-8-or-less A and B updates",
        initial="same diagonal guesses with deterministic full-support perturbations",
        n=args.n, nroots=args.nroots, seed=args.seed, atol_hartree=args.atol, maxiter=args.maxiter,
        davidson_space_per_sector=args.davidson_space, smo_gd_total_space=2 * args.davidson_space,
        results=results,
    )
    passed = all(result["physical_checks_passed"] for result in results)
    if len(results) == 2 and passed:
        error = np.max(np.abs(np.asarray(results[0]["values_hartree"]) - results[1]["values_hartree"]))
        record["max_frequency_difference_hartree"] = float(error)
        passed = error <= 2 * args.atol
    print(json.dumps(record, indent=2, allow_nan=False))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
