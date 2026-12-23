"""Local multistate linear vibronic coupling models."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ._arrays import ArrayTree, real_array


def _symmetric(value, name, shape):
    x = real_array(value, name)
    if x.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not isinstance(x, jax.core.Tracer):
        a = np.asarray(x)
        if not np.allclose(a, a.swapaxes(-1, -2), atol=1.e-12, rtol=1.e-12):
            raise ValueError(f"{name} must be symmetric")
    return x


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LVC(ArrayTree):
    """Real electronic states in a fixed electronic frame, with displacements in bohr.

    The (n,n) offset is in Ha and gradients[k] is dH/dq_k in Ha/bohr.
    An optional common nuclear Hessian adds the same quadratic potential
    to all states. Neither a reference force nor a curvature is inferred.
    """
    offset: jax.Array
    gradients: jax.Array
    curvature: jax.Array | None = None

    def __post_init__(self):
        g = jnp.asarray(self.gradients)
        if g.ndim != 3 or not g.shape[0] or g.shape[1] < 2 or g.shape[1] != g.shape[2]:
            raise ValueError("gradients must have shape (d,n,n) with d positive and n >= 2")
        d, n, _ = g.shape
        object.__setattr__(self, "offset", _symmetric(self.offset, "offset", (n, n)))
        object.__setattr__(self, "gradients", _symmetric(g, "gradients", (d, n, n)))
        if self.curvature is not None:
            c = _symmetric(self.curvature, "curvature", (d, d))
            object.__setattr__(self, "curvature", c)

    @classmethod
    def cone(cls, kappa):
        """Isotropic two-mode intersection with gap slope 2*abs(kappa)."""
        k = real_array(kappa, "kappa")
        if k.ndim:
            raise ValueError("kappa must be scalar")
        return cls(jnp.zeros((2, 2)), k*jnp.array([[[1., 0.], [0., -1.]],
                                                   [[0., 1.], [1., 0.]]]))

    @classmethod
    def from_subspace(cls, block, directions=None, *, offset=None, curvature=None):
        """Project one valid nac.subspace block into a displacement basis.

        The source axes are (state, state, *coordinates). Unit Cartesian
        directions have shape (d, *coordinates). Omit them to retain all
        Cartesian components in flat order. At a degeneracy the common
        energy can be set to zero. Else provide the full offset in
        the same Ritz frame as the derivative.
        """
        valid = jnp.asarray(block.valid)
        if valid.shape or valid.dtype != jnp.bool_ or (
                not isinstance(valid, jax.core.Tracer) and not bool(valid)):
            raise ValueError("A valid subspace is required")
        g = real_array(block.projected_derivative, "projected_derivative")
        if g.ndim < 3 or g.shape[0] < 2 or g.shape[0] != g.shape[1]:
            raise ValueError("Expected a square projected_derivative with at least two states")
        n = g.shape[0]
        gradients = g.reshape(n, n, -1).transpose(2, 0, 1)
        if directions is not None:
            axes = real_array(directions, "directions")
            if axes.ndim != g.ndim-1 or axes.shape[1:] != g.shape[2:] or not len(axes):
                raise ValueError("Expected directions of shape (d, *coordinates)")
            vectors = axes.reshape(len(axes), -1)
            unit = jnp.allclose(jnp.sum(vectors**2, axis=1), 1., rtol=0., atol=1.e-10)
            if not isinstance(unit, jax.core.Tracer) and not bool(unit):
                raise ValueError("Each direction must have unit length")
            valid = valid & unit
            gradients = jnp.einsum("ka,aij->kij", vectors, gradients)
        if offset is None:
            offset = jnp.zeros((n, n))
        return cls(offset, jnp.where(valid, gradients, jnp.nan), curvature)

    def hamiltonian(self, q):
        """Return the diabatic matrix at one or more points (..., d)."""
        q = real_array(q, "q")
        if q.ndim == 0 or q.shape[-1] != self.gradients.shape[0]:
            raise ValueError("Displacements must have shape (..., d)")
        h = self.offset + jnp.einsum("...k,kij->...ij", q, self.gradients)
        if self.curvature is not None:
            potential = .5*jnp.sum((q @ self.curvature)*q, axis=-1)
            h = h + potential[..., None, None]*jnp.eye(self.offset.shape[0])
        return h
