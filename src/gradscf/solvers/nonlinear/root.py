"""Implicit differentiation of a converged root supplied by a caller."""
from functools import partial

import jax
from jax.custom_derivatives import SymbolicZero

from ..diagnostics import require_converged_derivative
from ..linear.implicit import checked_linear_solve
from ..types import LinearSolverConfig
from gradscf._memory import array_storage_bytes, validate_reserved_bytes


def attach_root(residual, solution, *, config=None, tangent_solve=None, converged=True,
                 preconditioner=None, max_memory=None, reserved_bytes=0, operator_min_bytes=0):
    """Attach root JVP/VJP and higher response without differentiating the trajectory.

    residual may close over differentiable parameters. Numerical forward
    iteration and the physical convergence criterion are supplied by the caller.
    An optional tangent_solve supports structured response operators.
    For ordinary GMRES, preconditioner is a linear action on the root
    shape. Its algebraic transpose is taken in those same coordinates.
    Both convergence checks use the original, unpreconditioned Jacobian.
    """
    cfg = LinearSolverConfig() if config is None else config
    reserved_bytes = validate_reserved_bytes(reserved_bytes)
    seed = jax.lax.stop_gradient(solution)
    apply = transpose = None
    if preconditioner is not None:
        if tangent_solve is not None or cfg.method != "gmres":
            raise ValueError("A root preconditioner requires the default GMRES tangent solve")
        def apply(v):
            return preconditioner(v.reshape(seed.shape)).reshape(-1)
        transposed = jax.linear_transpose(apply, seed.reshape(-1))

        def transpose(v):
            return transposed(v)[0]

    if tangent_solve is None:
        def tangent_solve(operator, rhs):
            shape = rhs.shape
            return checked_linear_solve(
                lambda v: operator(v.reshape(shape)).reshape(-1), rhs.reshape(-1),
                config=cfg, converged=converged, max_memory=max_memory,
                preconditioner=apply, transpose_preconditioner=transpose,
                reserved_bytes=reserved_bytes+array_storage_bytes(seed),
                operator_min_bytes=operator_min_bytes)[0].reshape(shape)
    return jax.lax.custom_root(residual, seed,
        solve=lambda _residual, _initial: seed, tangent_solve=tangent_solve)


def _parameter_jvp(function, inputs, tangents):
    """Keep inactive parameters as live primals, including under outer AD."""
    leaves, tree = jax.tree.flatten(inputs)
    directions = tree.flatten_up_to(tangents)
    active = [i for i, direction in enumerate(directions)
              if not isinstance(direction, SymbolicZero)]

    def evaluate(*values):
        current = leaves.copy()
        for i, value in zip(active, values):
            current[i] = value
        return function(jax.tree.unflatten(tree, current))

    return jax.jvp(evaluate, tuple(leaves[i] for i in active),
                   tuple(directions[i] for i in active))[1]


def stationary_value(function, solution, parameters, *, converged=True):
    """Evaluate a scalar stationary objective with its envelope differential.

    The caller establishes d(function)/d(solution)=0 in an unconstrained
    coordinate chart. Constraints depending on parameters must remain inside
    ``function``; raw constrained orbitals or densities are not such a chart.
    All differentiable physical inputs must be explicit in ``parameters``;
    the callback may close over static metadata, not differentiable values.
    The first derivative is the partial parameter derivative. The solution
    stays differentiable, retaining its implicit response at higher orders.
    The target is the selected stationary branch, not a discrete minimum
    selector. This does not define a response for a singular or nonconverged state.
    """
    @jax.custom_jvp
    def value(state, inputs):
        return function(state, inputs)

    @partial(value.defjvp, symbolic_zeros=True)
    def value_jvp(primals, tangents):
        state, inputs = primals
        _, dinputs = tangents
        # Passing materialized zeros into jvp would schedule derivatives of
        # fixed basis parameters when saving a geometry pullback.
        tangent = _parameter_jvp(lambda p: function(state, p), inputs, dinputs)
        return value(state, inputs), tangent

    return require_converged_derivative(value(solution, parameters), converged)
