"""Eager boundaries around JAX transforms. No additional SCF or response solves."""
from time import perf_counter

import jax
import jax.numpy as jnp

from ._hooks import tracing


class DerivativeRecorder:
    def _derivative(self, name, phase, start, derivative, value=None, forward_seconds=None, aux=None):
        # An enclosing transform owns this computation. Never serialize a tracer.
        if tracing():
            return
        fields = dict(phase=phase, derivative_order=2 if phase in ("hvp", "hessian") else 1,
                      primal_converged="unknown", response_valid="unknown",
                      adjoint_converged="unknown" if phase != "jvp" else "not_applicable")
        if isinstance(aux, dict):
            for key in ("primal_converged", "response_valid"):
                if key in aux:
                    fields[key] = aux[key]
        if self.timings:
            jax.block_until_ready((value, derivative))
            fields["wall_seconds"] = perf_counter() - start
            if forward_seconds is not None:
                fields["forward_seconds"] = forward_seconds
                fields["pullback_seconds"] = fields["wall_seconds"] - forward_seconds
        leaves = jax.tree.leaves(derivative)
        arrays = {}
        finite = []
        square = []
        for index, leaf in enumerate(leaves):
            if getattr(leaf, "dtype", None) == jax.dtypes.float0:
                continue
            x = jnp.asarray(leaf)
            finite.append(jnp.all(jnp.isfinite(x)))
            square.append(jnp.real(jnp.vdot(x, x)))
            if self.save == "full":
                arrays[f"{phase}_{index}"] = x
        if square:
            fields.update(gradient_finite=jnp.all(jnp.stack(finite)),
                          gradient_norm=jnp.sqrt(jnp.sum(jnp.stack(square))))
        if value is not None and jnp.shape(value) == ():
            fields["value"] = value
        self._record("derivative", name, fields, arrays)

    def value_and_grad(self, fun, *args, name="value_and_grad", argnums=0, has_aux=False, **kwargs):
        """Run and record a single transformed evaluation. Return exactly JAX's result."""
        start = perf_counter()
        result, gradient = jax.value_and_grad(fun, argnums=argnums, has_aux=has_aux)(*args, **kwargs)
        value, aux = result if has_aux else (result, None)
        self._derivative(name, "value_and_grad", start, gradient, value, aux=aux)
        return result, gradient

    def jvp(self, fun, primals, tangents, *, name="jvp"):
        start = perf_counter()
        value, tangent = jax.jvp(fun, primals, tangents)
        self._derivative(name, "jvp", start, tangent)
        return value, tangent

    def vjp(self, fun, primals, cotangent, *, name="vjp"):
        """Return the primal and the applied pullback, without materializing a Jacobian."""
        start = perf_counter()
        value, pullback = jax.vjp(fun, *primals)
        elapsed = None
        if self.timings and not tracing():
            jax.block_until_ready(value)
            elapsed = perf_counter() - start
        result = pullback(cotangent)
        self._derivative(name, "vjp", start, result, forward_seconds=elapsed)
        return value, result

    def hessian(self, fun, primal, *, name="hessian"):
        """Compute an explicit Hessian only when requested."""
        start = perf_counter()
        matrix = jax.hessian(fun)(primal)
        self._derivative(name, "hessian", start, matrix)
        return matrix

    def hvp(self, fun, primal, tangent, *, name="hvp"):
        start = perf_counter()
        _, product = jax.jvp(jax.grad(fun), (primal,), (tangent,))
        self._derivative(name, "hvp", start, product)
        return product

    def adjoint(self, result, *, name="adjoint"):
        """Record a returned LinearResult for an explicitly solved adjoint."""
        if not tracing():
            self._record("derivative", name, dict(phase="adjoint",
                         adjoint_converged=result.converged, residual_norm=result.residual_norm,
                         status=result.status), {})
        return result
