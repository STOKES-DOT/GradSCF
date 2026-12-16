"""Eager boundaries around JAX transforms. No additional SCF or response solves."""
from contextlib import nullcontext
from time import perf_counter

import jax
import jax.numpy as jnp

from ._hooks import tracing


class DerivativeRecorder:
    def _observe_adjoint(self):
        if self.ad_verbose < 5 or tracing():
            return nullcontext(())
        from ..solvers.linear._observation import AdjointObserver
        if not hasattr(self, "_observer"):
            self._observer = AdjointObserver()
        return self._observer.collect()

    def _derivative(self, name, phase, start, derivative, value=None, forward_seconds=None,
                    aux=None, adjoints=()):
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
        if adjoints:
            # Observations do not certify coverage of every component of a loss.
            fields["observed_adjoint_solves"] = len(adjoints)
            fields["observed_adjoint_converged"] = all(x["adjoint_converged"] for x in adjoints)
            fields["max_observed_residual"] = max(x["residual_norm"] for x in adjoints)
        self._record("derivative", name, fields, arrays, adjoints=adjoints)

    def value_and_grad(self, fun, *args, name="value_and_grad", argnums=0, has_aux=False, **kwargs):
        """Run and record a single transformed evaluation. Return exactly JAX's result."""
        start = perf_counter()
        with self._observe_adjoint() as adjoints:
            result, gradient = jax.value_and_grad(fun, argnums=argnums, has_aux=has_aux)(*args, **kwargs)
        value, aux = result if has_aux else (result, None)
        self._derivative(name, "value_and_grad", start, gradient, value, aux=aux, adjoints=adjoints)
        return result, gradient

    def jvp(self, fun, primals, tangents, *, name="jvp"):
        start = perf_counter()
        value, tangent = jax.jvp(fun, primals, tangents)
        self._derivative(name, "jvp", start, tangent)
        return value, tangent

    def vjp(self, fun, primals, cotangent, *, name="vjp"):
        """Return the primal and the applied pullback, without materializing a Jacobian."""
        start = perf_counter()
        with self._observe_adjoint() as adjoints:
            value, pullback = jax.vjp(fun, *primals)
            elapsed = None
            if self.timings and not tracing():
                jax.block_until_ready(value)
                elapsed = perf_counter() - start
            result = pullback(cotangent)
        self._derivative(name, "vjp", start, result, forward_seconds=elapsed, adjoints=adjoints)
        return value, result

    def hessian(self, fun, primal, *, name="hessian"):
        """Compute an explicit Hessian only when requested."""
        start = perf_counter()
        with self._observe_adjoint() as adjoints:
            matrix = jax.hessian(fun)(primal)
        self._derivative(name, "hessian", start, matrix, adjoints=adjoints)
        return matrix

    def hvp(self, fun, primal, tangent, *, name="hvp"):
        start = perf_counter()
        with self._observe_adjoint() as adjoints:
            _, product = jax.jvp(jax.grad(fun), (primal,), (tangent,))
        self._derivative(name, "hvp", start, product, adjoints=adjoints)
        return product

    def adjoint(self, result, *, name="adjoint"):
        """Record a returned LinearResult for an explicitly solved adjoint."""
        if not tracing():
            self._record("derivative", name, dict(phase="adjoint",
                         adjoint_converged=result.converged, residual_norm=result.residual_norm,
                         status=result.status), {})
        return result
