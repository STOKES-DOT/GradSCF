"""Residual-driven preconditioned iterations and DIIS, with shared implicit AD."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .diis import diis_push, diis_solve
from .root import attach_root
from gradscf._memory import array_storage_bytes, validate_reserved_bytes


@dataclass(frozen=True)
class NonlinearConfig:
    maxiter: int = 100
    residual_tol: float = 1e-9
    energy_tol: float = 1e-10
    diis_space: int = 6
    diis_start: int = 2
    damping: float = 0.0
    record_history: bool = False

    def history_bytes(self, dtype):
        return self.maxiter * 3 * jnp.dtype(dtype).itemsize if self.record_history else 0

    def __post_init__(self):
        if self.maxiter < 1 or self.diis_space < 1 or self.diis_start < 1:
            raise ValueError("Iteration/history limits must be positive")
        if (
            any(not isfinite(x) or x <= 0 for x in (self.residual_tol, self.energy_tol))
            or not isfinite(self.damping)
            or not 0 <= self.damping < 1
        ):
            raise ValueError("Invalid nonlinear tolerance or damping")


class NonlinearResult(NamedTuple):
    solution: object
    iterations: object
    residual_norm: object
    energy_change: object
    converged: object


class NonlinearState(NamedTuple):
    """One post-extrapolation iterate and the packed pre-extrapolation DIIS rings."""
    x: object
    energy: object
    residual_norm: object
    energy_change: object
    iteration: object
    vectors: object
    errors: object
    head: object
    count: object
    history: object


def solve_nonlinear(
    residual,
    initial,
    *,
    update,
    observable,
    config=None,
    linear_config=None,
    response_preconditioner=None,
    valid_inputs=True,
    max_memory=None,
    reserved_bytes=0,
    operator_min_bytes=0,
    _carry=None,
    _stop=None,
):
    """Converge a real vector residual, then differentiate its root, not DIIS.

    update(x,R) supplies a preconditioned trial vector. observable supplies the
    scalar convergence monitor. Both the true infinity-norm residual and scalar
    change must converge; damping/history do not alter the differentiated equation.
    An optional response_preconditioner(x) builds the GMRES inverse action
    from the converged numerical solution. It never updates the DIIS iterate.
    With record_history, return (result, history). Its first result.iterations
    rows hold the post-DIIS observable, absolute change and residual infinity norm.
    """
    cfg = NonlinearConfig() if config is None else config
    initial = jnp.asarray(initial)
    if initial.ndim != 1:
        raise ValueError("Nonlinear iterates must be packed vectors")
    if not jnp.issubdtype(initial.dtype, jnp.floating):
        raise ValueError("Nonlinear iterates must be real floating-point vectors")
    reserved_bytes = validate_reserved_bytes(reserved_bytes) + cfg.history_bytes(initial.dtype)
    if max_memory is not None:
        from ..memory import plan_nonlinear
        cfg, _ = plan_nonlinear(initial.size, initial.dtype, cfg, max_memory,
            resident_bytes=reserved_bytes+array_storage_bytes(initial),
            operator_min_bytes=operator_min_bytes, device=getattr(initial, "device", None))
    history = (jnp.zeros((cfg.maxiter, 3), initial.dtype)
               if cfg.record_history and _carry is None else None)
    if initial.size == 0:
        result = NonlinearResult(
            initial,
            jnp.array(0),
            jnp.array(0.0),
            jnp.array(0.0),
            jnp.asarray(valid_inputs),
        )
        return (result, history) if cfg.record_history else result

    def numerical_forward(seed):
        norm = lambda rx: jnp.max(jnp.abs(rx))
        state = _carry
        if state is None:
            zeros = jnp.zeros((cfg.diis_space, seed.size), dtype=seed.dtype)
            zero = jnp.array(0, jnp.int32)
            initial_error = residual(seed)
            state = NonlinearState(seed, observable(seed), norm(initial_error), jnp.array(jnp.inf, seed.dtype),
                                   zero, zeros, zeros, zero, zero, history)
        stop = cfg.maxiter if _stop is None else _stop

        def condition(s):
            done = (s.residual_norm <= cfg.residual_tol) & (s.energy_change <= cfg.energy_tol)
            return (
                (~done)
                & (s.iteration < stop)
                & jnp.isfinite(s.residual_norm)
                & jnp.asarray(valid_inputs)
            )

        def step(carry):
            s, rx = carry
            x, e, _, _, k, hist, err, head, count, rows = s
            trial = update(x, rx)
            trial = (1 - cfg.damping) * trial + cfg.damping * x
            trial_error = residual(trial)
            hist, err, head, count = diis_push(trial, trial_error, hist, err, head, count)

            def extrapolate():
                mixed = diis_solve(hist, err, count)
                return mixed, residual(mixed)

            trial, rx = jax.lax.cond(
                (count >= 2) & (k + 1 >= cfg.diis_start),
                extrapolate, lambda: (trial, trial_error))
            new_energy = observable(trial)
            new_norm = norm(rx)
            change = jnp.abs(new_energy - e)
            if cfg.record_history:
                rows = rows.at[k].set(jnp.stack((new_energy, change, new_norm)))
            return NonlinearState(
                trial,
                new_energy,
                new_norm,
                change,
                k + 1,
                hist,
                err,
                head,
                count,
                rows,
            ), rx

        def run(rx):
            return jax.lax.while_loop(lambda c: condition(c[0]), step, (state, rx))[0]

        # Keep the accepted residual local to this chunk. Checkpoints store
        # its norm and the pre-DIIS rings, so an active restart needs one
        # fresh evaluation at state.x. A stopped chunk needs none.
        if _carry is None:
            return run(initial_error)
        return jax.lax.cond(condition(state), lambda: run(residual(state.x)), lambda: state)

    # Stop every physical input before tracing derivatives of the numerical
    # trajectory. Stopping only the returned state is too late for nested AD:
    # residual/update/observable can close over another implicit root's tangent.
    forward, parameters = jax.closure_convert(numerical_forward, initial)
    state = forward(jax.lax.stop_gradient(initial),
                    *jax.tree.map(jax.lax.stop_gradient, parameters))
    state = jax.tree.map(jax.lax.stop_gradient, state)
    x, _, r, de, k, *_, history = state
    valid = (
        jnp.asarray(valid_inputs)
        & jnp.isfinite(r)
        & (r <= cfg.residual_tol)
        & (de <= cfg.energy_tol)
    )
    # The eager checkpoint driver carries a numerical iterate between compiled
    # chunks. Intermediate states are not physical roots and have no AD rule.
    if _stop is not None:
        return state, valid
    preconditioner = None if response_preconditioner is None else response_preconditioner(x)
    x = attach_root(residual, x, config=linear_config, converged=valid, preconditioner=preconditioner,
        max_memory=max_memory, reserved_bytes=reserved_bytes+array_storage_bytes(initial),
        operator_min_bytes=operator_min_bytes)
    result = NonlinearResult(x, k, r, de, valid)
    return (result, history) if cfg.record_history else result
