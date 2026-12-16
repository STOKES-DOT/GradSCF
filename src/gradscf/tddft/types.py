from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import jax
from jaxtyping import Array


def _pytree_dataclass(cls):
    def tree_flatten(self):
        children = tuple(getattr(self, field.name) for field in fields(self))
        return children, None

    @classmethod
    def tree_unflatten(cls_, aux_data, children):
        del aux_data
        return cls_(*children)

    cls.tree_flatten = tree_flatten
    cls.tree_unflatten = tree_unflatten
    return jax.tree_util.register_pytree_node_class(cls)


@_pytree_dataclass
@dataclass(frozen=True)
class TDAResult:
    """Excitation energies and amplitudes from TDA."""

    excitation_energies: Array
    amplitudes: Array
    posthoc_correction: Optional[Array] = None
    converged: Array | bool = True


@_pytree_dataclass
@dataclass(frozen=True)
class TDDFTResult:
    """Casida energies and amplitudes with optional shared RPA diagnostics.

    Per-root diagnostics refer to the solver's original normalization before
    amplitude rescaling or posthoc corrections. Filtered slots have infinite
    residuals and false flags. Legacy solvers omit the diagnostics.
    """

    excitation_energies: Array
    x_amplitudes: Array
    y_amplitudes: Array
    posthoc_correction: Optional[Array] = None
    converged: Array | bool = True
    residual_norms: Array | None = None
    root_converged: Array | None = None
    response_valid: Array | None = None
