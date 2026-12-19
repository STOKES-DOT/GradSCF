"""Public JAX GMRES with scaled right-hand sides and numerical solve margin."""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres


def gmres_solve(matvec, rhs, *, rtol, atol, maxiter, restart, preconditioner=None,
                record_attempts=False):
    # Keep scaling in the opaque numerical solve, not the differentiated map.
    scale = jnp.max(jnp.abs(rhs))
    def nonzero(_):
        # Under vmap the nonzero branch can also see zero RHS lanes.
        divisor = jnp.where(scale > 0, scale, 1.)
        scaled_rhs = rhs / divisor
        # Leave room for rounding in response operators and scaling recovery.
        # The caller's true-residual acceptance tolerance remains unchanged.
        solve_rtol, solve_atol = .1 * rtol, .1 * atol / divisor
        target = atol/divisor + rtol*jnp.linalg.norm(scaled_rhs)

        def attempt(best, method, iterations):
            previous, previous_norm = best[:2]
            initial = jnp.where(jnp.all(jnp.isfinite(previous)), previous,
                                jnp.zeros_like(previous))
            candidate, _ = gmres(matvec, scaled_rhs, x0=initial, tol=solve_rtol,
                atol=solve_atol, restart=restart, maxiter=iterations,
                M=preconditioner, solve_method=method)
            norm = jnp.linalg.norm(matvec(candidate)-scaled_rhs)
            use = jnp.isfinite(norm) & (norm < previous_norm)
            selected = jnp.where(use, candidate, previous), jnp.where(use, norm, previous_norm)
            if not record_attempts:
                return selected
            # One entry per public GMRES call, in the original RHS scale.
            # Record the trial before the better-solution filter is applied.
            index, norms = best[2:]
            return (*selected, index + 1, norms.at[index].set(norm * scale))

        def retry(best, method):
            # vmap of cond evaluates both branches, even when every RHS has
            # converged. A zero-or-one iteration loop skips the whole retry
            # and preserves accepted lanes when only part of a batch fails.
            accepted = jnp.isfinite(best[1]) & (best[1] <= target)
            return jax.lax.while_loop(
                lambda state: state[0],
                lambda state: (False, attempt(state[1], method, maxiter)),
                ((scale > 0) & ~accepted, best),
            )[1]

        # This predicate stays inside checked_linear_solve's opaque numerical
        # solve. Its differentiated operator remains linear, including VJPs.
        invalid = (jnp.full_like(rhs, jnp.nan), jnp.asarray(jnp.inf, rhs.real.dtype))
        if record_attempts:
            invalid += (jnp.int32(0), jnp.zeros(3, rhs.real.dtype))
        # A short probe avoids spending every restart on a stalled QR path.
        best = attempt(invalid, "incremental", min(maxiter, 2))
        final = retry(retry(best, "batched"), "incremental")
        result = final[0] * scale
        return (result, final[2:]) if record_attempts else result

    def zero(_):
        result = jnp.zeros_like(rhs)
        return (result, (jnp.int32(0), jnp.zeros(3, rhs.real.dtype))) if record_attempts else result

    return jax.lax.cond(scale > 0, nonzero, zero, None)
