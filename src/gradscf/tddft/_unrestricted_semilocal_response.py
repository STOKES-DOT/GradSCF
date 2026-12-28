from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..tools.features import grid_features_with_spin_gradients_for_molecule, molecule_grid_block
from ..dft.xc import parse_recipe
from ..dft.xc.evaluate import grid_hessian
from .response import (
    _checkpoint_grid_block,
    _gga_projection,
    _gga_tile_size,
    _project_grid_response_to_restricted_transition,
    _project_restricted_transition_to_grid,
    _project_full_grid_to_transition,
    _project_transition_to_full_grid,
    _restricted_response_factors,
)


SpinGridHVP = Callable[[Any, Array, Array], tuple[Array, Array]]


def _validate_spin_tangent(
    tangent: Array,
    *,
    nfeatures: int,
    ngrids: int,
    label: str,
) -> Array:
    array = jnp.asarray(tangent)
    expected_tail = (int(nfeatures), int(ngrids))
    if array.ndim != 3 or array.shape[1:] != expected_tail:
        raise ValueError(
            f"{label} must have shape (batch, {nfeatures}, {ngrids}), "
            f"got {array.shape}."
        )
    return array


def pack_spin_grid_tangents(
    tangent_a: Array,
    tangent_b: Array,
    *,
    ngrids: int,
    dtype: Any,
    trailing_zeros: int = 0,
) -> Array:
    nfeatures = jnp.asarray(tangent_a).shape[1]
    if nfeatures not in {4, 5}:
        raise ValueError("Spin-gradient tangents require four GGA or five MGGA features.")
    tangent_a = _validate_spin_tangent(
        jnp.asarray(tangent_a, dtype=dtype),
        nfeatures=nfeatures,
        ngrids=ngrids,
        label="tangent_a",
    )
    tangent_b = _validate_spin_tangent(
        jnp.asarray(tangent_b, dtype=dtype),
        nfeatures=nfeatures,
        ngrids=ngrids,
        label="tangent_b",
    )
    if tangent_a.shape[0] != tangent_b.shape[0]:
        raise ValueError("Alpha and beta spin-grid tangents must share a batch size.")
    channels = [
        tangent_a[:, 0:1],
        tangent_b[:, 0:1],
        tangent_a[:, 1:4],
        tangent_b[:, 1:4],
    ]
    if nfeatures == 5:
        channels.extend([tangent_a[:, 4:5], tangent_b[:, 4:5]])
    if trailing_zeros:
        channels.append(
            jnp.zeros(
                (tangent_a.shape[0], int(trailing_zeros), int(ngrids)),
                dtype=dtype,
            )
        )
    return jnp.concatenate(channels, axis=1).transpose(0, 2, 1)


def unpack_spin_grid_response(response: Array, *, include_tau: bool = False) -> tuple[Array, Array]:
    response = jnp.asarray(response).transpose(0, 2, 1)
    if response.shape[1] < 8:
        raise ValueError(
            "Spin-grid response must contain rho_a, rho_b, and both gradient blocks."
        )
    alpha = [response[:, 0:1], response[:, 2:5]]
    beta = [response[:, 1:2], response[:, 5:8]]
    if include_tau:
        if response.shape[1] != 10:
            raise ValueError("MGGA spin response requires both kinetic-density channels.")
        alpha.append(response[:, 8:9])
        beta.append(response[:, 9:10])
    return jnp.concatenate(alpha, axis=1), jnp.concatenate(beta, axis=1)


def build_spin_transition_factors(
    molecule: Any,
    orbo: Array,
    orbv: Array,
    *,
    feature_kind: str,
    dtype: Any,
    grid_start: Any = 0,
    grid_size: int | None = None,
):
    return _restricted_response_factors(
        molecule,
        orbo,
        orbv,
        feature_kind=str(feature_kind).upper(),
        dtype=dtype,
        grid_start=grid_start,
        grid_size=grid_size,
    )


def project_spin_transition_to_grid(factors: Any, values: Array) -> Array:
    return _project_restricted_transition_to_grid(factors, values)


def project_grid_response_to_spin_transition(factors: Any, values: Array) -> Array:
    return _project_grid_response_to_restricted_transition(factors, values)


def _build_blocked_spin_response_action(
    molecule: Any,
    orbo_a: Array,
    orbv_a: Array,
    orbo_b: Array,
    orbv_b: Array,
    block_hvp: Callable[..., tuple[Array, Array]],
    *,
    feature_kind: str,
    dtype: Any,
    block_size: int,
    local_view: bool = False,
) -> Callable[[Array, Array], tuple[Array, Array]]:
    """Reduce local spin-field responses without retaining grid-by-OV arrays."""
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    weights = jnp.asarray(molecule.grid.weights, dtype=dtype)
    ngrids = int(weights.shape[0])
    width = min(int(block_size), max(1, ngrids))
    provider = getattr(molecule, "grid_ao", None)
    if provider is not None and not getattr(provider, "adaptive", False):
        width = min(width, provider.block_size)
    full_blocks, tail = divmod(ngrids, width)

    def project(factors, values, size):
        if tile := _gga_tile_size(size, values, feature_kind):
            fields, transpose = _gga_projection(factors, values, tile, spin=True)
            return fields.transpose(2, 0, 1), lambda w: transpose(w.transpose(1, 2, 0))
        return (project_spin_transition_to_grid(factors, values),
                lambda w: project_grid_response_to_spin_transition(factors, w))

    def contribution(start, size, alpha, beta):
        view = molecule_grid_block(
            molecule, start, size, deriv=0 if feature_kind == "LDA" else 1)
        factors_a = build_spin_transition_factors(
            view, orbo_a, orbv_a, feature_kind=feature_kind, dtype=dtype,
        )
        factors_b = build_spin_transition_factors(
            view, orbo_b, orbv_b, feature_kind=feature_kind, dtype=dtype,
        )
        tangent_a, back_a = project(factors_a, alpha, size)
        tangent_b, back_b = project(factors_b, beta, size)
        response_a, response_b = (block_hvp(view, tangent_a, tangent_b) if local_view else
                                  block_hvp(start, size, tangent_a, tangent_b))
        block_weights = view.grid.weights[None, None, :]
        return (back_a(jnp.asarray(response_a, dtype=dtype) * block_weights),
                back_b(jnp.asarray(response_b, dtype=dtype) * block_weights))

    rematerialized = _checkpoint_grid_block(contribution, width)
    remainder = _checkpoint_grid_block(contribution, tail) if tail else None

    def action(alpha: Array, beta: Array) -> tuple[Array, Array]:
        alpha, beta = jnp.asarray(alpha, dtype=dtype), jnp.asarray(beta, dtype=dtype)

        def add_block(index, total):
            da, db = rematerialized(index*width, alpha, beta)
            return total[0] + da, total[1] + db

        out_a, out_b = jax.lax.fori_loop(
            0, full_blocks, add_block, (jnp.zeros_like(alpha), jnp.zeros_like(beta)))
        if remainder is not None:
            da, db = remainder(full_blocks*width, alpha, beta)
            out_a, out_b = out_a + da, out_b + db
        return out_a, out_b

    return action


def _prepare_spin_grid_hessian(molecule, functional, *, block_size, dtype):
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    ngrids = len(molecule.grid.weights)
    width = min(int(block_size), max(1, ngrids))
    provider = getattr(molecule, "grid_ao", None)
    if provider is not None and not getattr(provider, "adaptive", False):
        width = min(width, provider.block_size)
    full_blocks, tail = divmod(ngrids, width)
    kind = functional.response_feature_kind
    spin_width = {"LDA": 2, "GGA": 8, "MGGA": 10}[kind]

    def evaluate(start, size):
        view = molecule_grid_block(molecule, start, size, deriv=0 if kind == "LDA" else 1)
        return functional.spin_grid_response_tensor(view)

    # Recompute only block-local AO/features in the transpose, preserving
    # higher density/geometry derivatives without retaining their forward tape.
    if full_blocks:
        full = _checkpoint_grid_block(evaluate, width)
        _, blocks = jax.lax.scan(lambda carry, index: (carry, full(index * width)),
                                 None, jnp.arange(full_blocks))
        hessian = blocks.reshape(full_blocks*width, spin_width, spin_width)
    else:
        hessian = jnp.zeros((0, spin_width, spin_width), dtype=dtype)
    if tail:
        last = _checkpoint_grid_block(evaluate, tail)(full_blocks * width)
        hessian = jnp.concatenate((hessian, last), axis=0)
    return hessian


def _apply_spin_grid_hessian(hessian, tangent_a, tangent_b, kind):
    ngrids = int(hessian.shape[0])
    nfeatures = {"LDA": 1, "GGA": 4, "MGGA": 5}[kind]
    tangent_a = _validate_spin_tangent(tangent_a, nfeatures=nfeatures,
                                     ngrids=ngrids, label="tangent_a")
    tangent_b = _validate_spin_tangent(tangent_b, nfeatures=nfeatures,
                                     ngrids=ngrids, label="tangent_b")
    if tangent_a.shape[0] != tangent_b.shape[0]:
        raise ValueError("Alpha and beta spin-grid tangents must share a batch size.")
    if kind == "LDA":
        tangent = jnp.stack([tangent_a[:, 0], tangent_b[:, 0]], axis=-1)
    else:
        tangent = pack_spin_grid_tangents(tangent_a, tangent_b, ngrids=ngrids, dtype=hessian.dtype)
    response = jnp.einsum("gij,ngj->ngi", hessian, tangent)
    if kind == "LDA":
        response = response.transpose(0, 2, 1)
        return response[:, 0:1], response[:, 1:2]
    return unpack_spin_grid_response(response, include_tau=kind == "MGGA")


def build_unrestricted_semilocal_response_action(
    molecule: Any,
    orbo_a: Array,
    orbv_a: Array,
    orbo_b: Array,
    orbv_b: Array,
    response_hvp: SpinGridHVP,
    *,
    feature_kind: str,
    dtype: Any,
    block_size: int | None = None,
) -> Callable[[Array, Array], tuple[Array, Array]]:
    kind = str(feature_kind).upper()
    if kind not in {"LDA", "GGA", "MGGA"}:
        raise NotImplementedError(
            "Unrestricted semilocal response projection supports LDA/GGA/tau-dependent MGGA."
        )
    if (block_size is not None
            and type(getattr(response_hvp, "__self__", None)) is UnrestrictedSemilocalResponseFunctional):
        functional = response_hvp.__self__
        if functional.response_feature_kind == "MGGA":
            # Keep the original block-local HVP: full-grid higher-order MGGA
            # preparation has not passed the bounded AD validation campaign.
            return _build_blocked_spin_response_action(
                molecule, orbo_a, orbv_a, orbo_b, orbv_b, response_hvp,
                feature_kind=kind, dtype=dtype, block_size=block_size, local_view=True)
        if parse_recipe(functional.xc_spec).kind == "HF":
            if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
                raise ValueError("block_size must be a positive integer.")
            # HF has no local Hessian and receives no full-grid reservation.
            return lambda alpha, beta: (jnp.zeros_like(alpha, dtype=dtype),
                                        jnp.zeros_like(beta, dtype=dtype))
        # The planner already reserves two complete joint spin Hessians.
        # Prepare one from bounded AO blocks, without padded grid points or
        # grid-by-OV tensors. All reference/geometry leaves remain dynamic.
        hessian = _prepare_spin_grid_hessian(
            molecule, functional, block_size=block_size, dtype=dtype)

        def block_hvp(start, size, tangent_a, tangent_b):
            local = jax.lax.dynamic_slice_in_dim(hessian, start, size)
            return _apply_spin_grid_hessian(local, tangent_a, tangent_b, kind)

        return _build_blocked_spin_response_action(
            molecule, orbo_a, orbv_a, orbo_b, orbv_b, block_hvp,
            feature_kind=kind, dtype=dtype, block_size=block_size,
        )
    if getattr(molecule, "grid_ao", None) is not None:
        weights = jnp.asarray(molecule.grid.weights, dtype=dtype)

        def action(alpha, beta):
            tangent_a = _project_transition_to_full_grid(
                molecule, orbo_a, orbv_a, alpha, feature_kind=kind, dtype=dtype,
                block_size=block_size)
            tangent_b = _project_transition_to_full_grid(
                molecule, orbo_b, orbv_b, beta, feature_kind=kind, dtype=dtype,
                block_size=block_size)
            response_a, response_b = response_hvp(molecule, tangent_a, tangent_b)
            return (
                _project_full_grid_to_transition(
                    molecule, orbo_a, orbv_a, jnp.asarray(response_a, dtype=dtype) * weights[None, None],
                    feature_kind=kind, dtype=dtype, block_size=block_size),
                _project_full_grid_to_transition(
                    molecule, orbo_b, orbv_b, jnp.asarray(response_b, dtype=dtype) * weights[None, None],
                    feature_kind=kind, dtype=dtype, block_size=block_size),
            )

        return action
    factors_a = build_spin_transition_factors(
        molecule,
        orbo_a,
        orbv_a,
        feature_kind=kind,
        dtype=dtype,
    )
    factors_b = build_spin_transition_factors(
        molecule,
        orbo_b,
        orbv_b,
        feature_kind=kind,
        dtype=dtype,
    )
    weights = jnp.asarray(molecule.grid.weights, dtype=dtype)

    def action(alpha: Array, beta: Array) -> tuple[Array, Array]:
        tangent_a = project_spin_transition_to_grid(factors_a, alpha)
        tangent_b = project_spin_transition_to_grid(factors_b, beta)
        response_a, response_b = response_hvp(molecule, tangent_a, tangent_b)
        weighted_a = jnp.asarray(response_a, dtype=dtype) * weights[None, None, :]
        weighted_b = jnp.asarray(response_b, dtype=dtype) * weights[None, None, :]
        return (
            project_grid_response_to_spin_transition(factors_a, weighted_a),
            project_grid_response_to_spin_transition(factors_b, weighted_b),
        )

    return action


@dataclass(frozen=True)
class UnrestrictedSemilocalResponseFunctional:
    """Spin-polarized local-field Hessian with complete tau-dependent MGGA response."""

    xc_spec: str

    def __post_init__(self) -> None:
        spec = str(self.xc_spec).lower()
        recipe = parse_recipe(spec)
        kind = recipe.kind
        if kind not in {"HF", "LDA", "GGA", "MGGA"} or recipe.needs_laplacian:
            raise NotImplementedError(
                "Unrestricted response supports HF/LDA/GGA and tau-dependent MGGA."
            )
        object.__setattr__(self, "xc_spec", spec)
        coefficients = recipe.to_range_separated_hybrid_coefficients()
        object.__setattr__(self, "range_separated_coefficients", coefficients)
        object.__setattr__(self, "exact_exchange_fraction", float(
            recipe.exact_exchange.full_range if coefficients is None else coefficients[2]))
        object.__setattr__(self, "response_feature_kind", "LDA" if kind == "HF" else kind)

    def spin_grid_response_tensor(self, molecule: Any) -> Array:
        """Joint local-field Hessian, including alpha/beta cross derivatives."""
        recipe = parse_recipe(self.xc_spec)
        recipe.require_complete_support(provided=() if getattr(molecule, "dispersion_energy", None) is None
                                        else ("dispersion",))
        if recipe.kind == "HF":
            return jnp.zeros((len(molecule.grid.weights), 2, 2),
                             dtype=jnp.asarray(molecule.grid.weights).dtype)
        if self.response_feature_kind == "LDA":
            provider = getattr(molecule, "grid_ao", None)
            if provider is None:
                density = jnp.einsum("spq,gp,gq->gs", molecule.rdm1, molecule.ao, molecule.ao)
            else:
                density = provider.map(lambda ao, dao, lap, coords, weights:
                    jnp.einsum("spq,gp,gq->gs", molecule.rdm1, ao, ao), deriv=0)
            total_density = density.sum(axis=-1)
            base = density
        else:
            features, grad_a, grad_b = grid_features_with_spin_gradients_for_molecule(molecule)
            total_density = features.rho
            base = jnp.concatenate(
                [features.rho_a[:, None], features.rho_b[:, None], grad_a, grad_b], axis=-1)
            if self.response_feature_kind == "MGGA":
                base = jnp.concatenate([base, features.tau_a[:, None], features.tau_b[:, None]], axis=-1)
        active = total_density > getattr(molecule, "xc_density_floor", 1e-12)
        base = jnp.where(active[:, None], base, jnp.ones_like(base))
        hessian = grid_hessian(self.xc_spec, self.response_feature_kind)(base)
        return jnp.where(active[:, None, None], hessian, 0.)

    def spin_grid_response_hvp(
        self,
        molecule: Any,
        tangent_a: Array,
        tangent_b: Array,
    ) -> tuple[Array, Array]:
        if parse_recipe(self.xc_spec).kind == "HF":
            return jnp.zeros_like(tangent_a), jnp.zeros_like(tangent_b)
        return _apply_spin_grid_hessian(
            self.spin_grid_response_tensor(molecule), tangent_a, tangent_b,
            self.response_feature_kind)


__all__ = [
    "SpinGridHVP",
    "UnrestrictedSemilocalResponseFunctional",
    "build_spin_transition_factors",
    "build_unrestricted_semilocal_response_action",
    "pack_spin_grid_tangents",
    "project_grid_response_to_spin_transition",
    "project_spin_transition_to_grid",
    "unpack_spin_grid_response",
]
