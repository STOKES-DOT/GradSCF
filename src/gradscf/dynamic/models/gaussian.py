"""Minimum-uncertainty initial nuclear packet and its Wigner samples."""
from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from ._arrays import ArrayTree, real_array


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Gaussian(ArrayTree):
    """Product Gaussian in atomic units. Sigma is the position standard deviation."""
    position: jax.Array
    momentum: jax.Array
    sigma: jax.Array

    def __post_init__(self):
        for name in ("position", "momentum", "sigma"):
            x = real_array(getattr(self, name), name)
            if x.ndim != 1 or not x.size or (name != "position" and x.shape != self.position.shape):
                raise ValueError("position, momentum and sigma must have the same nonempty vector shape")
            object.__setattr__(self, name, x)
        if not isinstance(self.sigma, jax.core.Tracer) and np.any(np.asarray(self.sigma) <= 0):
            raise ValueError("sigma must be positive")

    def sample(self, key, count):
        """Return Wigner-distributed (q,p) arrays of shape (count,d)."""
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
            raise ValueError("count must be a positive integer")
        qkey, pkey = jax.random.split(key)
        shape = (count, self.position.size)
        q = jax.random.normal(qkey, shape, dtype=self.position.dtype)
        p = jax.random.normal(pkey, shape, dtype=self.momentum.dtype)
        sigma = jnp.where((self.sigma > 0) & jnp.isfinite(self.sigma), self.sigma, jnp.nan)
        return self.position + sigma*q, self.momentum + .5*p/sigma
