"""Public JAX GMRES with scaled right-hand sides and numerical solve margin."""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres


def gmres_solve(matvec, rhs, *, rtol, atol, maxiter, restart, preconditioner=None,
                record_attempts=False, return_residual=False):
    # Keep scaling inside the opaque numerical solve. A mapped batch may
    # contain zero lanes alongside active ones.
    scale = jnp.max(jnp.abs(rhs))
    active = scale > 0
    divisor = jnp.where(active, scale, 1.)
    scaled_rhs = rhs / divisor
    solve_rtol, solve_atol = .1 * rtol, .1 * atol / divisor
    target = atol/divisor + rtol*jnp.linalg.norm(scaled_rhs)

    def iterate(initial, method, iterations):
        candidate, _ = gmres(matvec, scaled_rhs, x0=initial, tol=solve_rtol,
                             atol=solve_atol, restart=restart, maxiter=iterations,
                             M=preconditioner, solve_method=method)
        return candidate

    def evaluate(candidate):
        # Rank candidates on the scaled problem. Certify the actual returned
        # solution in original units, retaining only two scalars for acceptance.
        image = matvec(candidate * divisor)
        residual = image - rhs
        score = jnp.linalg.norm(residual / divisor)
        return (candidate, score, jnp.linalg.norm(residual), jnp.linalg.norm(image))

    # Unlike vmap(cond), a zero-or-one loop skips a whole inactive batch.
    # Still evaluate A(0) to detect an invalid operator for a zero RHS.
    initial = jnp.zeros_like(rhs)
    first = jax.lax.while_loop(
        lambda state: state[0],
        lambda _: (False, iterate(initial, "incremental", min(maxiter, 2))),
        (active, initial),
    )[1]
    best = evaluate(first)
    if record_attempts:
        norms = jnp.zeros(3, rhs.real.dtype).at[0].set(jnp.where(active, best[2], 0.))
        best += (active.astype(jnp.int32), norms)

    def retry(best, method):
        def attempt(state):
            previous = state[1]
            guess = jnp.where(jnp.isfinite(previous[1]) & jnp.all(jnp.isfinite(previous[0])),
                              previous[0], initial)
            trial = evaluate(iterate(guess, method, maxiter))
            use = jnp.isfinite(trial[1]) & (~jnp.isfinite(previous[1]) | (trial[1] < previous[1]))
            selected = jax.tree.map(lambda x, y: jnp.where(use, x, y), trial, previous[:4])
            if record_attempts:
                index, norms = previous[4:]
                selected += (index + 1, norms.at[index].set(trial[2]))
            return False, selected

        accepted = jnp.isfinite(best[1]) & (best[1] <= target)
        return jax.lax.while_loop(lambda state: state[0], attempt, (active & ~accepted, best))[1]

    final = retry(retry(best, "batched"), "incremental")
    result = final[0] * divisor
    if return_residual:
        return result, final[2:4], final[4:] if record_attempts else None
    return (result, final[4:]) if record_attempts else result
