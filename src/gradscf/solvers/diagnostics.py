"""Common true-residual checks and invalid-derivative policy."""
import jax
import jax.numpy as jnp

SUCCESS = 0
NOT_CONVERGED = 1


def linear_residual(operator, solution, rhs, *, rtol, atol=0., converged=True):
    applied = operator(solution)
    norm = jnp.linalg.norm(applied - rhs)
    return _check_linear_residual(solution, rhs, norm, jnp.linalg.norm(applied),
                                  rtol=rtol, atol=atol, converged=converged)


def _check_linear_residual(solution, rhs, norm, applied_norm, *, rtol, atol, converged):
    """Check a measured residual and operator image norm in the original units."""
    rhs_norm = jnp.linalg.norm(rhs)
    roundoff = 32 * jnp.finfo(rhs.dtype).eps * (rhs_norm + applied_norm)
    valid = (jnp.asarray(converged) & jnp.all(jnp.isfinite(solution))
             & jnp.isfinite(norm) & (norm <= atol + rtol * rhs_norm + roundoff))
    return norm, valid


@jax.custom_jvp
def require_converged_derivative(values, converged):
    """Retain primal diagnostic values; invalid tangents/cotangents become NaN."""
    return values


@require_converged_derivative.defjvp
def _require_converged_jvp(primals, tangents):
    values, converged = primals
    tangent, _ = tangents
    factor = jnp.where(converged, jnp.ones_like(values), jnp.full_like(values, jnp.nan))
    return values, tangent * factor
