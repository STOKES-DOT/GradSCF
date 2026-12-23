"""FP64 input and pytree conventions for differentiable model parameters."""
from dataclasses import fields

import jax
import jax.numpy as jnp
import numpy as np


def check(condition, message):
    """Validate eagerly and retain a validity mask for traced parameters."""
    if not isinstance(condition, jax.core.Tracer) and not bool(condition):
        raise ValueError(message)
    return condition


def real_array(value, name):
    if not jax.config.x64_enabled:
        raise ValueError("Dynamics requires JAX float64")
    x = jnp.asarray(value)
    if not jnp.issubdtype(x.dtype, jnp.number) or jnp.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    if not isinstance(x, jax.core.Tracer) and not np.isfinite(np.asarray(x)).all():
        raise ValueError(f"{name} must be finite")
    return x.astype(jnp.float64)


class ArrayTree:
    def tree_flatten(self):
        return tuple(getattr(self, f.name) for f in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        # AD cotangents need not be symmetric or have positive packet widths.
        obj = object.__new__(cls)
        for f, x in zip(fields(cls), children, strict=True):
            object.__setattr__(obj, f.name, x)
        return obj
