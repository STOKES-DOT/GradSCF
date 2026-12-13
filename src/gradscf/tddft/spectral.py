"""Local real full-TDDFT energy derivatives in a complete RPA frame."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ..solvers import EigenSolverConfig, solve_stable_rpa
from .types import _pytree_dataclass


@_pytree_dataclass
@dataclass(frozen=True)
class RPAEnergyResponse:
    """First and second derivatives of fixed weighted sums of RPA frequencies.

    Construct on the host at a converged anchor, then pass this pytree to JIT
    as a dynamic argument. Only differentiate the operator evaluated on
    ``rows``. The frame and weights stay fixed during differentiation. Rebuild
    the response whenever the reference point or the requested weights change.

    ``weights`` at construction has shape (targets, roots), with omitted
    trailing columns interpreted as zero. Each unresolved cluster must have
    equal weights within every target. Different clusters may have different
    weights. Only the nonzero columns are stored, indexed by ``indices``.
    ``energies`` contains weighted excitation energies at the anchor.

    The complete positive spectrum supplies the complement for second-order
    response. This is a dense-spectrum method for bounded problems. The
    live TDHF action only sees the union of the selected roots.
    """

    rows: Array
    indices: Array
    weights: Array
    energies: Array
    _omega: Array
    _plus: Array
    _minus: Array
    _positive_inverse: Array
    _negative_inverse: Array

    @classmethod
    def from_matrices(cls, a, b, weights, *, gap_tol=1e-8, residual_tol=1e-7,
                      max_dense=2048):
        """Use the existing bounded stable real RPA solver at the anchor."""
        if np.ndim(a) != 2:
            raise ValueError("A must be a square matrix")
        config = EigenSolverConfig(method="dense", nroots=np.shape(a)[0],
                                   atol=residual_tol, max_dense=max_dense)
        return cls.from_result(solve_stable_rpa(a, b, config=config), weights,
                               gap_tol=gap_tol, residual_tol=residual_tol)

    @classmethod
    def from_result(cls, result, weights, *, gap_tol=1e-8, residual_tol=1e-7):
        """Accept a complete RPAResult, checking cluster and single-root gaps."""
        return cls.from_spectrum(
            result.values, result.x, result.y, weights, stable=result.stable,
            converged=result.converged, residual_norms=result.residual_norms,
            gap_tol=gap_tol, residual_tol=residual_tol,
        )

    @classmethod
    def from_spectrum(cls, omega, x, y, weights, *, residual_norms, converged,
                      stable, gap_tol=1e-8, residual_tol=1e-7):
        """Build from all positive roots, X/Y columns and solver diagnostics.

        The caller supplies the stability and residual checks for this same
        physical operator. The metric normalization may be 1 or 1/2. Gap
        and residual tolerances are in the same energy units as omega.
        """
        if not all(np.isfinite(t) and t > 0 for t in (gap_tol, residual_tol)):
            raise ValueError("Gap and residual tolerances must be finite and positive")
        omega, x, y, residual = map(np.asarray, (omega, x, y, residual_norms))
        n = omega.size
        if n == 0 or omega.shape != (n,) or x.shape != (n, n) or y.shape != (n, n):
            raise ValueError("Need the complete positive spectrum and square X/Y columns")
        if np.shape(stable) != () or np.asarray(stable).dtype != bool or not stable:
            raise ValueError("RPA reference must be stable")
        converged = np.asarray(converged)
        if converged.dtype != bool or converged.shape not in ((), (n,)) or not converged.all():
            raise ValueError("All RPA roots must have converged")
        if (residual.shape != (n,) or np.iscomplexobj(residual)
                or not np.all((residual >= 0) & (residual <= residual_tol))):
            raise ValueError("Invalid or excessive RPA residual norms")
        if any(v.dtype.kind != 'f' or not np.isfinite(v).all() for v in (omega, x, y)):
            raise ValueError("Real finite floating-point RPA data are required")
        # Re-evaluating Ritz quotients may swap the order of unresolved
        # partners by roundoff. Keep the supplied frame and weight ordering.
        ordering_tol = gap_tol + residual[:-1] + residual[1:]
        if np.any(omega <= gap_tol + residual) or np.any(np.diff(omega) < -ordering_tol):
            raise ValueError("RPA frequencies must be positive, resolved from zero and sorted")

        # (X-Y).T (X+Y) = I checks both the positive metric Gram matrix
        # and orthogonality to the negative-frequency partners (Y, X).
        plus, minus = x + y, x - y
        gram = minus.T @ plus
        norm = .5 if gram[0, 0] < .75 else 1.
        precision = max(1e-9, 64 * np.finfo(gram.dtype).eps)
        if not np.allclose(gram, norm*np.eye(n), atol=precision, rtol=0.):
            raise ValueError("Invalid RPA metric normalization or frame orthogonality")
        scale = np.sqrt(norm)
        w = np.asarray(weights)
        if (w.ndim != 2 or not 0 < w.shape[1] <= n or w.dtype.kind not in 'fiu'
                or not np.isfinite(w).all() or not np.any(w)):
            raise ValueError("Expected finite nonzero weights of shape (targets, 1..n)")
        w = np.pad(w, ((0, 0), (0, n-w.shape[1])))
        indices = np.flatnonzero(np.any(w != 0, axis=0))
        gaps = omega[indices, None] - omega[None, :]
        threshold = gap_tol + residual[indices, None] + residual[None, :]
        # Equal-weight positive pairs cancel identically by symmetry. Remove
        # them before division, including all internal degeneracies. Column
        # labels avoid a targets x active x spectrum comparison tensor.
        labels = np.unique(w.T, axis=0, return_inverse=True)[1].reshape(n)
        distinct = labels[indices, None] != labels[None, :]
        if np.any(distinct & (np.abs(gaps) <= threshold)):
            raise ValueError("Unresolved RPA clusters require equal weights on every member")
        positive = np.divide(1., gaps, out=np.zeros_like(gaps), where=distinct)
        negative = -1. / (omega[indices, None] + omega[None, :])
        rows = np.concatenate([x[:, indices].T, y[:, indices].T], axis=1)
        dtype = np.result_type(omega, x, y)
        active = w[:, indices].astype(dtype)
        return cls(
            jnp.asarray(rows/scale, dtype=dtype), jnp.asarray(indices), jnp.asarray(active),
            jnp.asarray(active @ omega[indices]), jnp.asarray(omega[indices], dtype=dtype),
            jnp.asarray(plus/scale, dtype=dtype), jnp.asarray(minus/scale, dtype=dtype),
            jnp.asarray(positive, dtype=dtype), jnp.asarray(negative, dtype=dtype),
        )

    def local_energies(self, applied, *, order=2):
        """Return a local energy model with derivatives through the given order.

        Supply ``vind(response.rows)`` using the row convention [AX+BY, -BX-AY].
        The model and its derivatives are valid only at the anchor. It does
        not solve the excited states at displaced geometries. Use order=1 for
        gradients and order=2 for Hessian-vector products.
        """
        if order not in (1, 2) or isinstance(order, bool):
            raise ValueError("Response order must be 1 or 2")
        applied = jnp.asarray(applied)
        if applied.shape != self.rows.shape or not jnp.issubdtype(applied.dtype, jnp.floating):
            raise ValueError("TDHF action must be real with the same shape as rows")
        x, y = jnp.split(self.rows, 2, axis=1)
        top, bottom = jnp.split(applied, 2, axis=1)
        energy = jnp.sum(x*top - y*bottom, axis=1)
        if order == 2:
            # In H z_i = omega_i J z_i, the residual vanishes at the anchor.
            # Its quadratic form in the signed reduced resolvent contributes
            # the missing eigenvector response without differentiating a frame.
            u = top - self._omega[:, None]*x
            v = self._omega[:, None]*y - bottom
            p = (u+v) @ self._plus
            m = (u-v) @ self._minus
            energy += .25*jnp.sum(self._positive_inverse*(p+m)**2
                                  + self._negative_inverse*(p-m)**2, axis=1)
        return self.weights @ energy
