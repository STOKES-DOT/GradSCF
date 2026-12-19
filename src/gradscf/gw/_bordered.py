"""Matrix-free Newton corrections for a GW state and a scalar coupling."""
import jax
import jax.numpy as jnp

from ..solvers import LinearSolverConfig
from ..solvers.linear.implicit import checked_linear_solve


def bordered_step(residual, point, tangent, rhs, *, preconditioner=None,
                  rtol=1e-7, maxiter=40, restart=12, memory=None):
    """Solve [F_x F_lambda; tangent.T] step = rhs by checked GMRES.

    Both point and tangent use the packed state followed by lambda. The
    caller includes metric factors in the last row. None fixes the lambda
    increment. Solving the entire system allows F_x to be singular at a
    simple fold. The returned norm measures both unpreconditioned equations.
    """
    point = jnp.asarray(point)
    if not jnp.issubdtype(point.dtype, jnp.floating) or jnp.iscomplexobj(rhs) or (
            tangent is not None and jnp.iscomplexobj(tangent)):
        raise ValueError("The augmented GW system requires real floating-point data")
    rhs = jnp.asarray(rhs, dtype=point.dtype)
    if point.ndim != 1 or point.size < 2 or rhs.shape != point.shape:
        raise ValueError("Expected a state plus lambda and a matching vector RHS")
    if tangent is not None:
        tangent = jnp.asarray(tangent, dtype=point.dtype)
        if tangent.shape != point.shape:
            raise ValueError("The border row must match the augmented state")

    def action(v):
        _, top = jax.jvp(residual, (point[:-1], point[-1]), (v[:-1], v[-1]))
        bottom = v[-1] if tangent is None else jnp.dot(tangent, v)
        return jnp.concatenate((top, bottom[None]))

    def block_inverse(v):
        return jnp.concatenate((preconditioner(v[:-1]), v[-1:]))

    config = LinearSolverConfig(rtol=rtol, maxiter=maxiter, restart=restart)
    step, (norm, valid) = checked_linear_solve(
        action, rhs, config=config, converged=jnp.all(jnp.isfinite(point)),
        preconditioner=None if preconditioner is None else block_inverse,
        **(memory or {}))
    return step, valid, norm
