from __future__ import annotations

from dataclasses import dataclass, replace
from copy import copy
from types import SimpleNamespace
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax import Precision
from jaxtyping import Array

from ..tools.features import (
    infer_response_feature_kind,
    molecule_grid_block,
    normalize_response_feature_kind,
)
from ._utils import (
    _density_on_grid,
    _resolve_xc_functional,
    _restricted_orbital_data,
)
from .lowrank_response import build_restricted_lowrank_mo_response_action
from .response_options import (
    ResponseKernelOptions,
    _MAX_RESPONSE_BATCH,
    _grid_workspace_elements,
    normalize_response_kernel_options,
    plan_response_memory,
    _response_memory_inputs,
)
from .._memory import DEFAULT_MAX_MEMORY_MB


_RESPONSE_FEATURE_COUNTS = {
    "LDA": 1,
    "GGA": 4,
    "MGGA": 5,
    "MGGA_LAPL": 6,
}


@dataclass(frozen=True)
class _RestrictedResponseOperatorData:
    delta_eps: Array
    orbo: Array
    orbv: Array
    ao_response_action_fn: Callable[[Array], Array]
    ao_mo_response_action_fn: Callable[..., Array] | None = None
    xc_response_action_fn: Callable[[Array], Array] | None = None
    hybrid_fraction: Array | float = 0.0
    nonlocal_xc_a_action_fn: Callable[[Array], Array] | None = None
    nonlocal_xc_b_action_fn: Callable[[Array], Array] | None = None
    fock_occupied: Array | None = None
    fock_virtual: Array | None = None
    memory_plan: Any | None = None
    linear_xc_response: bool = False
    reuse_linear_action: bool = False


def _assert_finite(values: Array, *, label: str) -> None:
    arr = jnp.asarray(values)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(arr)):
        from .validation import record_finite_check
        record_finite_check(arr)
        # Avoid host NumPy conversion for traced values in differentiable paths.
        return
    if not np.all(np.isfinite(np.asarray(arr))):
        raise ValueError(
            f"{label} contains non-finite values. Strict TDDFT response does not apply "
            "nan/inf sanitization."
        )


def _as_grid_values(values: Any, reference: Array, *, label: str) -> Array:
    arr = jnp.asarray(values, dtype=reference.dtype)
    if arr.ndim == 0:
        arr = jnp.full_like(reference, arr)
    elif arr.shape != reference.shape:
        raise ValueError(
            f"{label} must be scalar or have shape {reference.shape}, got {arr.shape}."
        )
    _assert_finite(arr, label=label)
    return arr


def _as_grid_response_tensor(values: Any, *, ngrids: int) -> Array:
    arr = jnp.asarray(values)
    if arr.ndim == 1:
        arr = arr[None, None, :]
    elif arr.ndim != 3:
        raise ValueError(
            "Strict response tensor must have shape (nfeat, nfeat, ngrids) "
            f"or (ngrids,), got {arr.shape}."
        )
    if arr.shape[-1] != ngrids:
        raise ValueError(
            "Strict response tensor grid axis must match the molecule grid "
            f"({ngrids}), got {arr.shape[-1]}."
        )
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(
            "Strict response tensor must be square in the feature dimensions, "
            f"got {arr.shape}."
        )
    _assert_finite(arr, label="Strict response tensor")
    return arr


def _strict_hybrid_fraction(
    resolved_xc: Any | None,
    molecule: Any,
    total_density: Array | None,
) -> Array:
    if resolved_xc is None:
        return jnp.asarray(0.0)

    alpha_raw = getattr(resolved_xc, "exact_exchange_fraction", 0.0)
    alpha_is_zero_scalar = (
        isinstance(alpha_raw, (int, float, np.number))
        and abs(float(alpha_raw)) <= 1e-14
    )
    alpha = jnp.asarray(alpha_raw)
    if alpha.ndim > 0 and alpha.size != 1:
        raise ValueError(
            "exact_exchange_fraction must be a scalar for strict PySCF-aligned TDDFT."
        )
    alpha = alpha.reshape(())
    _assert_finite(alpha, label="exact_exchange_fraction")

    if total_density is None:
        return alpha

    alpha_grid = None
    grid_hf_fraction = getattr(resolved_xc, "grid_hf_fraction", None)
    if callable(grid_hf_fraction):
        alpha_grid = _as_grid_values(
            grid_hf_fraction(molecule),
            total_density,
            label="grid_hf_fraction",
        )
    else:
        local_hf_fraction = getattr(resolved_xc, "local_hf_fraction", None)
        if callable(local_hf_fraction):
            alpha_grid = _as_grid_values(
                local_hf_fraction(total_density),
                total_density,
                label="local_hf_fraction",
            )

    if alpha_grid is None:
        # A declared Python coefficient is structural, unlike a learned JAX
        # scalar. Preserve that distinction under an outer response JIT so
        # a pure functional does not acquire a needless exchange contraction.
        return alpha_raw if isinstance(alpha_raw, (int, float, np.number)) else alpha

    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(alpha_grid)):
        # Constant-grid validation uses NumPy host checks; skip it in traced mode.
        # Downstream strict logic still uses a scalar hybrid fraction.
        if alpha_is_zero_scalar:
            return 0.0
        return jnp.reshape(alpha_grid, (-1,))[0]

    alpha_grid_np = np.asarray(alpha_grid).reshape(-1)
    alpha0 = float(alpha_grid_np[0])
    if not np.allclose(alpha_grid_np, alpha0, atol=1e-12, rtol=0.0):
        raise ValueError(
            "Spatially varying local HF fractions are not supported in strict "
            "PySCF-aligned TDDFT response. Provide a scalar exact_exchange_fraction "
            "or a constant grid_hf_fraction/local_hf_fraction."
        )
    return jnp.asarray(alpha0, dtype=total_density.dtype)


def _needs_exchange_terms(value: Any) -> bool:
    if isinstance(value, (int, float, np.number)):
        return bool(abs(float(value)) > 1e-14)
    arr = jnp.asarray(value)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(arr)):
        return True
    return bool(abs(float(np.asarray(arr).reshape(()))) > 1e-14)


def _raise_if_strict_local_hf_response(resolved_xc: Any | None) -> None:
    if resolved_xc is None:
        return
    mode = str(getattr(resolved_xc, "response_hf_mode", "approx")).lower()
    if mode == "strict":
        raise NotImplementedError(
            "strict local-HF TDDFT response requires chi/fxx-based second-response "
            "contractions and is not implemented. Use response_hf_mode='approx'."
        )


def _restricted_response_features(
    molecule: Any,
    orbo: Array,
    orbv: Array,
    *,
    feature_kind: str,
    dtype: Any,
) -> Array:
    ao = jnp.asarray(molecule.ao, dtype=dtype)
    rho_o = jnp.einsum("gp,pi->gi", ao, orbo, precision=Precision.HIGHEST)
    rho_v = jnp.einsum("gp,pa->ga", ao, orbv, precision=Precision.HIGHEST)
    rho_ov = jnp.einsum("gi,ga->gia", rho_o, rho_v, precision=Precision.HIGHEST)
    if feature_kind == "LDA":
        return rho_ov[None, ...]

    ao_deriv1 = getattr(molecule, "ao_deriv1", None)
    if ao_deriv1 is None:
        raise AttributeError(
            "Molecule-like object must define ao_deriv1 for GGA/meta-GGA transition features."
        )
    ao_deriv1 = jnp.asarray(ao_deriv1, dtype=dtype)
    if ao_deriv1.shape[0] < 4:
        raise ValueError("ao_deriv1 must contain AO values plus first derivatives.")
    rho_o_full = jnp.einsum(
        "xgp,pi->xgi",
        ao_deriv1[:4],
        orbo,
        precision=Precision.HIGHEST,
    )
    rho_v_full = jnp.einsum(
        "xgp,pa->xga",
        ao_deriv1[:4],
        orbv,
        precision=Precision.HIGHEST,
    )
    gga_features = jnp.einsum(
        "xgi,ga->xgia",
        rho_o_full,
        rho_v_full[0],
        precision=Precision.HIGHEST,
    )
    gga_features = gga_features.at[1:4].add(
        jnp.einsum(
            "gi,xga->xgia",
            rho_o_full[0],
            rho_v_full[1:4],
            precision=Precision.HIGHEST,
        )
    )
    if feature_kind == "GGA":
        return gga_features

    tau_ov = 0.5 * jnp.einsum(
        "xgi,xga->gia",
        rho_o_full[1:4],
        rho_v_full[1:4],
        precision=Precision.HIGHEST,
    )
    mgga_features = jnp.concatenate([gga_features, tau_ov[None, ...]], axis=0)
    if feature_kind == "MGGA":
        return mgga_features
    if feature_kind != "MGGA_LAPL":
        raise ValueError(f"Unsupported response_feature_kind={feature_kind!r}.")

    ao_laplacian = getattr(molecule, "ao_laplacian", None)
    if ao_laplacian is None:
        raise AttributeError(
            "Molecule-like object must define ao_laplacian for MGGA_LAPL transition features."
        )
    ao_laplacian = jnp.asarray(ao_laplacian, dtype=dtype)
    lapl_o = jnp.einsum("gp,pi->gi", ao_laplacian, orbo, precision=Precision.HIGHEST)
    lapl_v = jnp.einsum("gp,pa->ga", ao_laplacian, orbv, precision=Precision.HIGHEST)
    lapl_ov = (
        jnp.einsum("gi,ga->gia", lapl_o, rho_v, precision=Precision.HIGHEST)
        + 2.0
        * jnp.einsum(
            "xgi,xga->gia",
            rho_o_full[1:4],
            rho_v_full[1:4],
            precision=Precision.HIGHEST,
        )
        + jnp.einsum("gi,ga->gia", rho_o, lapl_v, precision=Precision.HIGHEST)
    )
    return jnp.concatenate([mgga_features, lapl_ov[None, ...]], axis=0)


@dataclass(frozen=True)
class _RestrictedResponseFactors:
    feature_kind: str
    channels: tuple[tuple[tuple[float, Array, Array], ...], ...]


def _response_grid_view(molecule, block_size, *, native_private_output_bytes=None):
    """Bind action work without mutating the reference or its physical leaves."""
    provider = getattr(molecule, "grid_ao", None)
    updates = {}
    if provider is not None and 0 < block_size < provider.block_size:
        updates['grid_ao'] = replace(provider, block_size=int(block_size))
    if native_private_output_bytes is not None:
        from ..integrals.backends.native.jk import NativeDirectBasis
        basis = getattr(molecule, 'direct_basis', None)
        if type(basis) is NativeDirectBasis:
            updates['direct_basis'] = replace(basis, private_output_bytes=native_private_output_bytes)
    if not updates:
        return molecule
    view = copy(molecule)
    for name, value in updates.items():
        object.__setattr__(view, name, value)
    return view


def _orbital_factor_channels(rho_o_full, rho_v_full, *, with_tau):
    # AO values and derivative[0] can be independent leaves in dense fixtures.
    # GGA uses the latter, exactly as the original block projection does.
    rho_o, rho_v = rho_o_full[0], rho_v_full[0]
    channels = [((1.0, rho_o, rho_v),)]
    channels.extend(((1.0, rho_o_full[axis], rho_v),
                     (1.0, rho_o, rho_v_full[axis])) for axis in range(1, 4))
    if with_tau:
        channels.append(tuple((0.5, rho_o_full[axis], rho_v_full[axis])
                              for axis in range(1, 4)))
    return channels


def _restricted_response_factors(
    molecule: Any,
    orbo: Array,
    orbv: Array,
    *,
    feature_kind: str,
    dtype: Any,
    grid_start: Any = 0,
    grid_size: int | None = None,
) -> _RestrictedResponseFactors:
    if getattr(molecule, "grid_ao", None) is not None:
        if grid_size is None:
            raise ValueError("Streamed AO response factors require a grid block size.")
        molecule = molecule_grid_block(
            molecule, grid_start, grid_size,
            deriv=0 if feature_kind == "LDA" else 2 if feature_kind == "MGGA_LAPL" else 1,
        )
        grid_size = None

    def on_grid(value, axis=0):
        array = jnp.asarray(value)
        if grid_size is not None:
            array = jax.lax.dynamic_slice_in_dim(array, grid_start, grid_size, axis=axis)
        return jnp.asarray(array, dtype=dtype)

    if feature_kind == "LDA":
        ao = on_grid(molecule.ao)
        rho_o = jnp.einsum("gp,pi->gi", ao, orbo, precision=Precision.HIGHEST)
        rho_v = jnp.einsum("gp,pa->ga", ao, orbv, precision=Precision.HIGHEST)
        return _RestrictedResponseFactors(feature_kind, (((1.0, rho_o, rho_v),),))

    ao_deriv1 = getattr(molecule, "ao_deriv1", None)
    if ao_deriv1 is None:
        raise AttributeError(
            "Molecule-like object must define ao_deriv1 for GGA/meta-GGA transition features."
        )
    ao_deriv1 = on_grid(ao_deriv1, axis=1)
    if ao_deriv1.shape[0] < 4:
        raise ValueError("ao_deriv1 must contain AO values plus first derivatives.")
    rho_o_full = jnp.einsum(
        "xgp,pi->xgi",
        ao_deriv1[:4],
        orbo,
        precision=Precision.HIGHEST,
    )
    rho_v_full = jnp.einsum(
        "xgp,pa->xga",
        ao_deriv1[:4],
        orbv,
        precision=Precision.HIGHEST,
    )
    channels = _orbital_factor_channels(rho_o_full, rho_v_full,
                                         with_tau=feature_kind != "GGA")
    if feature_kind in {"GGA", "MGGA"}:
        return _RestrictedResponseFactors(feature_kind, tuple(channels))
    if feature_kind != "MGGA_LAPL":
        raise ValueError(f"Unsupported response_feature_kind={feature_kind!r}.")

    ao_laplacian = getattr(molecule, "ao_laplacian", None)
    if ao_laplacian is None:
        raise AttributeError(
            "Molecule-like object must define ao_laplacian for MGGA_LAPL transition features."
        )
    ao_laplacian = on_grid(ao_laplacian)
    lapl_o = jnp.einsum("gp,pi->gi", ao_laplacian, orbo, precision=Precision.HIGHEST)
    lapl_v = jnp.einsum("gp,pa->ga", ao_laplacian, orbv, precision=Precision.HIGHEST)
    ao = on_grid(molecule.ao)
    ao_o = jnp.einsum("gp,pi->gi", ao, orbo, precision=Precision.HIGHEST)
    ao_v = jnp.einsum("gp,pa->ga", ao, orbv, precision=Precision.HIGHEST)
    lapl_terms = [(1.0, lapl_o, ao_v)]
    lapl_terms.extend((2.0, rho_o_full[axis], rho_v_full[axis]) for axis in range(1, 4))
    lapl_terms.append((1.0, ao_o, lapl_v))
    channels.append(tuple(lapl_terms))
    return _RestrictedResponseFactors(feature_kind, tuple(channels))


def _project_restricted_transition_to_grid(
    factors: _RestrictedResponseFactors,
    values: Array,
) -> Array:
    # _orbital_factor_channels puts the undifferentiated virtual field
    # first in each GGA channel. Reuse X @ V0.T for rho and all three
    # derivatives, including when the cached fields were sliced separately.
    common = None
    projected = []
    for channel in factors.channels:
        total = None
        for index, (coefficient, left, right) in enumerate(channel):
            shared = factors.feature_kind == "GGA" and index == 0
            contracted = common if shared else None
            if contracted is None:
                contracted = jnp.einsum(
                    "nia,ga->ngi", values, right, precision=Precision.HIGHEST,
                )
                if shared:
                    common = contracted
            term = coefficient * jnp.einsum(
                "gi,ngi->ng",
                left,
                contracted,
                precision=Precision.HIGHEST,
            )
            total = term if total is None else total + term
        projected.append(total)
    return jnp.stack(projected, axis=1)


def _project_grid_response_to_restricted_transition(
    factors: _RestrictedResponseFactors,
    weighted: Array,
) -> Array:
    first_left = factors.channels[0][0][1]
    first_right = factors.channels[0][0][2]
    out = jnp.zeros(
        (int(weighted.shape[0]), int(first_left.shape[1]), int(first_right.shape[1])),
        dtype=weighted.dtype,
    )
    common = None
    for channel_idx, channel in enumerate(factors.channels):
        channel_weight = weighted[:, channel_idx, :]
        for index, (coefficient, left, right) in enumerate(channel):
            scaled = jnp.einsum(
                "gi,ng->ngi", left, channel_weight, precision=Precision.HIGHEST,
            )
            if factors.feature_kind == "GGA" and index == 0:
                # Transpose the shared projection after summing w_k O_k.
                term = coefficient * scaled
                common = term if common is None else common + term
                continue
            out = out + coefficient * jnp.einsum(
                "ngi,ga->nia",
                scaled,
                right,
                precision=Precision.HIGHEST,
            )
    if common is not None:
        out = out + jnp.einsum("ngi,ga->nia", common, first_right, precision=Precision.HIGHEST)
    return out


def _gga_tile_size(size: int, values: Array, kind: str = "GGA") -> int:
    """Admit packed GGA and tau-MGGA projections within the per-spin budget."""
    batch, nocc, nvir = values.shape
    if kind not in {"GGA", "MGGA"} or not nocc or not nvir:
        return 0
    # Allow for an outer vmap of response vectors. Count four MO fields,
    # three four-field occupied panels and the per-vector Hessian work.
    nmo = nocc + nvir
    nf = _RESPONSE_FEATURE_COUNTS[kind]
    scratch = 4 * nmo + _MAX_RESPONSE_BATCH * (12 * nocc + nf * (nf + 2))
    # Each partial OV result must fit in its input occupied panel.
    # Narrow adjoint batches benefit from more independent reductions.
    tile = 128 if size >= 1024 and batch <= 2 and nvir <= 128 else max(512, nvir)
    if (values.dtype != jnp.float64 or not 1 <= batch <= _MAX_RESPONSE_BATCH
            or scratch > _grid_workspace_elements(nmo) or 4 * size < 2 * tile):
        return 0
    return tile


def _gga_projection(factors: _RestrictedResponseFactors, values: Array, tile: int, *, spin=False):
    """Return F X and its transpose action in (feature, grid, batch) order."""
    batch, nocc, nvir = values.shape
    # _orbital_factor_channels stores (O_k,V_0) then (O_0,V_k).
    channels = factors.channels[:4]
    occupied = jnp.stack([c[0][1] for c in channels])
    virtual = jnp.stack([channels[0][0][2], *(c[1][2] for c in channels[1:])])
    size = occupied.shape[1]
    v = virtual.reshape(4 * size, nvir)
    with_tau = factors.feature_kind == "MGGA"

    def project(values):
        projected = jnp.matmul(v, values.reshape(-1, nvir).T, precision=Precision.HIGHEST)
        u = projected.reshape(4, size, batch, nocc)
        rho = jnp.sum(occupied[0, :, None, :] * u[0], axis=-1)
        grad = jnp.sum(occupied[1:, :, None, :] * u[0] + occupied[0, :, None, :] * u[1:], axis=-1)
        features = jnp.concatenate((rho[None], grad), axis=0)
        if with_tau:
            tau = 0.5 * jnp.sum(occupied[1:, :, None, :] * u[1:], axis=(0, 3))
            features = jnp.concatenate((features, tau[None]), axis=0)
        return features

    def transpose(weight):
        # Tau pairs equal Cartesian derivatives and reuses the same four fields.
        common = jnp.sum(weight[:4, ..., None] * occupied[:, :, None, :], axis=0)
        deriv = weight[1:4, :, :, None] * occupied[0, :, None, :]
        if with_tau:
            deriv = deriv + 0.5 * weight[4, :, :, None] * occupied[1:, :, None, :]
        # Split the long grid reduction so even one trial vector exposes parallelism.
        left = jnp.concatenate((common[None], deriv), axis=0).reshape(4 * size, -1)
        stop = (4 * size // tile) * tile
        blocks = left[:stop].reshape(-1, tile, batch * nocc).swapaxes(1, 2)
        partial = jnp.matmul(blocks, v[:stop].reshape(-1, tile, nvir), precision=Precision.HIGHEST)
        result = jnp.sum(partial, axis=0)
        if stop < 4 * size:
            result = result + jnp.matmul(left[stop:].T, v[stop:], precision=Precision.HIGHEST)
        return result.reshape(values.shape)

    # For a few CPU vectors, the channel-wise products avoid packing costs.
    if batch <= 2 and (spin or with_tau):
        def cpu_project(x):
            return _project_restricted_transition_to_grid(factors, x).transpose(1, 2, 0)

        def cpu_transpose(w):
            return _project_grid_response_to_restricted_transition(factors, w.transpose(2, 0, 1))

        fields = jax.lax.platform_dependent(values, cpu=cpu_project, default=project)
        return fields, lambda w: jax.lax.platform_dependent(w, cpu=cpu_transpose, default=transpose)
    return project(values), transpose


def _checkpoint_grid_block(fn, size):
    # Bind the size lexically. The static_argnums cache in JAX 0.8.1 can
    # otherwise keep the block's captured orbital and kernel tracers alive.
    return jax.checkpoint(lambda start, *args: fn(start, size, *args))


def _restricted_grid_xc_response(
    molecule: Any,
    orbo: Array,
    orbv: Array,
    weighted_hessian: Array,
    *,
    feature_kind: str,
    dtype: Any,
    block_size: int = 256,
    compute_diagonal: bool = True,
    cache_orbitals: bool = False,
) -> tuple[Callable[[Array], Array], Array | None]:
    weighted_hessian = jnp.asarray(weighted_hessian, dtype=dtype)
    nocc = int(orbo.shape[1])
    nvir = int(orbv.shape[1])
    if (isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer))
            or block_size < 1):
        raise ValueError("block_size must be a positive integer.")
    ngrids = int(weighted_hessian.shape[-1])
    width = min(int(block_size), max(1, ngrids))
    provider = getattr(molecule, "grid_ao", None)
    if provider is not None and not getattr(provider, "adaptive", False):
        width = min(width, provider.block_size)
    full_blocks, tail = divmod(ngrids, width)
    cached = None
    if cache_orbitals:
        if provider is None:
            cached = _restricted_response_factors(
                molecule, orbo, orbv, feature_kind=feature_kind, dtype=dtype)
        elif feature_kind in {"LDA", "GGA", "MGGA"}:
            from .grid_orbitals import streamed_orbital_fields
            occupied, virtual = streamed_orbital_fields(
                provider, orbo, orbv, feature_kind=feature_kind,
                dtype=dtype, block_size=width)
            channels = ([((1.0, occupied[0], virtual[0]),)] if feature_kind == "LDA"
                        else _orbital_factor_channels(occupied, virtual,
                                                      with_tau=feature_kind == "MGGA"))
            cached = _RestrictedResponseFactors(feature_kind, tuple(channels))

    def block_factors(start, size):
        if cached is not None:
            return _RestrictedResponseFactors(feature_kind, tuple(tuple(
                (coefficient, jax.lax.dynamic_slice_in_dim(left, start, size),
                 jax.lax.dynamic_slice_in_dim(right, start, size))
                for coefficient, left, right in channel) for channel in cached.channels))
        return _restricted_response_factors(
            molecule, orbo, orbv, feature_kind=feature_kind, dtype=dtype,
            grid_start=start, grid_size=size,
        )

    def contribution(start, size, values):
        factors = block_factors(start, size)
        hessian = jax.lax.dynamic_slice_in_dim(weighted_hessian, start, size, axis=2)
        if tile := _gga_tile_size(size, values, feature_kind):
            features, transpose = _gga_projection(factors, values, tile)
            return 2.0 * transpose(jnp.sum(hessian[..., None] * features[None], axis=1))
        projected = _project_restricted_transition_to_grid(factors, values)
        weighted = jnp.einsum("xyg,nyg->nxg", hessian, projected, precision=Precision.HIGHEST)
        return 2.0 * _project_grid_response_to_restricted_transition(factors, weighted)

    # Rebuild block-local factors in the transpose. The OV reduction remains
    # outside checkpoint, so no grid-block stack of OV contributions is kept.
    rematerialized = _checkpoint_grid_block(contribution, width)
    remainder = _checkpoint_grid_block(contribution, tail) if tail else None

    def action(x: Array) -> Array:
        original_shape = jnp.asarray(x).shape
        values = jnp.asarray(x, dtype=dtype).reshape(-1, nocc, nvir)
        out = jax.lax.fori_loop(
            0, full_blocks,
            lambda index, total: total + rematerialized(index * width, values),
            jnp.zeros_like(values),
        )
        if remainder is not None:
            out = out + remainder(full_blocks * width, values)
        return out.reshape(original_shape)

    def diagonal_contribution(start, size):
        factors = block_factors(start, size)
        hessian = jax.lax.dynamic_slice_in_dim(weighted_hessian, start, size, axis=2)
        out = jnp.zeros((nocc, nvir), dtype=dtype)
        for x, left_channel in enumerate(factors.channels):
            for y, right_channel in enumerate(factors.channels):
                weight = hessian[x, y, :, None]
                for c1, left1, right1 in left_channel:
                    for c2, left2, right2 in right_channel:
                        out = out + (2.0 * c1 * c2) * jnp.matmul(
                            (left1 * left2).T, weight * (right1 * right2),
                            precision=Precision.HIGHEST,
                        )
        return out

    diagonal = None
    if compute_diagonal:
        rematerialized_diagonal = _checkpoint_grid_block(diagonal_contribution, width)
        diagonal = jax.lax.fori_loop(
            0, full_blocks,
            lambda index, total: total + rematerialized_diagonal(index * width),
            jnp.zeros((nocc, nvir), dtype=dtype),
        )
        if tail:
            diagonal = diagonal + _checkpoint_grid_block(diagonal_contribution, tail)(full_blocks * width)
    return action, diagonal


def _restricted_grid_xc_response_hvp(
    molecule: Any,
    orbo: Array,
    orbv: Array,
    response_hvp: Callable[..., Array],
    *,
    feature_kind: str,
    dtype: Any,
    block_size: int | None = None,
) -> Callable[[Array], Array]:
    weights = jnp.asarray(molecule.grid.weights, dtype=dtype)
    nocc = int(orbo.shape[1])
    nvir = int(orbv.shape[1])
    factors = None
    if getattr(molecule, "grid_ao", None) is None:
        factors = _restricted_response_factors(
            molecule, orbo, orbv, feature_kind=feature_kind, dtype=dtype)

    def action(x: Array) -> Array:
        original_shape = jnp.asarray(x).shape
        values = jnp.asarray(x, dtype=dtype).reshape(-1, nocc, nvir)
        projected = (_project_restricted_transition_to_grid(factors, values) if factors is not None else
                     _project_transition_to_full_grid(
                         molecule, orbo, orbv, values, feature_kind=feature_kind, dtype=dtype,
                         block_size=block_size))
        weighted = response_hvp(molecule, projected)
        weighted = jnp.asarray(weighted, dtype=dtype) * weights[None, None, :]
        out = 2.0 * (_project_grid_response_to_restricted_transition(factors, weighted)
                     if factors is not None else _project_full_grid_to_transition(
                         molecule, orbo, orbv, weighted, feature_kind=feature_kind, dtype=dtype,
                         block_size=block_size))
        return out.reshape(original_shape)

    return action


def _project_transition_to_full_grid(molecule, orbo, orbv, values, *, feature_kind, dtype,
                                     block_size=None):
    """Preserve a global callback's complete field without retaining full AO."""
    provider = getattr(molecule, "grid_ao", None)
    if provider is None:
        factors = _restricted_response_factors(
            molecule, orbo, orbv, feature_kind=feature_kind, dtype=dtype)
        return _project_restricted_transition_to_grid(factors, values)

    if block_size is not None:
        width = (int(block_size) if getattr(provider, "adaptive", False)
                 else min(provider.block_size, int(block_size)))
        provider = replace(provider, block_size=width)

    def project(ao, dao, lap, coords, weights):
        view = SimpleNamespace(ao=ao, ao_deriv1=dao, ao_laplacian=lap)
        factors = _restricted_response_factors(
            view, orbo, orbv, feature_kind=feature_kind, dtype=dtype)
        return _project_restricted_transition_to_grid(factors, values).transpose(2, 0, 1)

    deriv = 0 if feature_kind == "LDA" else 2 if feature_kind == "MGGA_LAPL" else 1
    return provider.map(project, deriv=deriv).transpose(1, 2, 0)


def _project_full_grid_to_transition(molecule, orbo, orbv, weighted, *, feature_kind, dtype,
                                     block_size=None):
    provider = getattr(molecule, "grid_ao", None)
    if provider is None:
        factors = _restricted_response_factors(
            molecule, orbo, orbv, feature_kind=feature_kind, dtype=dtype)
        return _project_grid_response_to_restricted_transition(factors, weighted)
    ngrids = int(weighted.shape[-1])
    width = provider.block_size if block_size is None else int(block_size)
    if not getattr(provider, "adaptive", False):
        width = min(width, provider.block_size)
    width = min(width, max(1, ngrids))
    full_blocks, tail = divmod(ngrids, width)

    def contribution(start, size):
        factors = _restricted_response_factors(
            molecule, orbo, orbv, feature_kind=feature_kind, dtype=dtype,
            grid_start=start, grid_size=size)
        block = jax.lax.dynamic_slice_in_dim(weighted, start, size, axis=2)
        return _project_grid_response_to_restricted_transition(factors, block)

    rematerialized = _checkpoint_grid_block(contribution, width)
    initial = jnp.zeros((weighted.shape[0], orbo.shape[1], orbv.shape[1]), dtype=dtype)
    result = jax.lax.fori_loop(
        0, full_blocks,
        lambda index, total: total + rematerialized(index * width), initial)
    if tail:
        result = result + _checkpoint_grid_block(contribution, tail)(full_blocks * width)
    return result


def _as_nonlocal_response_diagonal(
    values: Any,
    *,
    delta_eps: Array,
    label: str = "Nonlocal response diagonal",
) -> Array:
    nocc, nvir = delta_eps.shape
    arr = jnp.asarray(values, dtype=delta_eps.dtype)
    if arr.shape == delta_eps.shape:
        diagonal = arr
    elif arr.shape == (int(nocc * nvir),):
        diagonal = arr.reshape(nocc, nvir)
    else:
        raise ValueError(
            f"{label} must have shape {delta_eps.shape} or {(int(nocc * nvir),)}, "
            f"got {arr.shape}."
        )
    _assert_finite(diagonal, label=label)
    return diagonal


def _optional_response_method(
    resolved_xc: Any,
    method_name: str,
    callback_attr: str,
) -> Callable[..., Any] | None:
    method = getattr(resolved_xc, method_name, None)
    if not callable(method):
        return None
    if hasattr(resolved_xc, callback_attr) and getattr(resolved_xc, callback_attr) is None:
        return None
    return method


def _resolve_nonlocal_response_action_pair(
    resolved_xc: Any,
    molecule: Any,
    *,
    delta_eps: Array,
    occupation_tolerance: float,
    need_b_terms: bool = True,
) -> tuple[Callable[[Array], Array] | None, Callable[[Array], Array] | None, Array | None]:
    if resolved_xc is None:
        return None, None, None

    action_a_raw = _optional_response_method(
        resolved_xc,
        "nonlocal_response_a_action",
        "nonlocal_response_action_fn",
    )
    if action_a_raw is None:
        action_a_raw = _optional_response_method(
            resolved_xc,
            "nonlocal_response_action",
            "nonlocal_response_action_fn",
        )
    action_b_raw = _optional_response_method(
        resolved_xc,
        "nonlocal_response_b_action",
        "nonlocal_response_b_action_fn",
    )
    if action_a_raw is None or (need_b_terms and action_b_raw is None):
        return None, None, None

    def _wrap_action(action_fn: Callable[..., Any], label: str) -> Callable[[Array], Array]:
        def action(values: Array) -> Array:
            out = jnp.asarray(
                action_fn(
                    molecule,
                    values,
                    occupation_tolerance=occupation_tolerance,
                ),
                dtype=delta_eps.dtype,
            )
            if out.shape != jnp.asarray(values).shape:
                raise ValueError(
                    f"{label} must preserve the transition-amplitude shape "
                    f"{jnp.asarray(values).shape}, got {out.shape}."
                )
            _assert_finite(out, label=label)
            return out

        return action

    diagonal = None
    diagonal_fn = _optional_response_method(
        resolved_xc,
        "nonlocal_response_diagonal",
        "nonlocal_response_diagonal_fn",
    )
    if callable(diagonal_fn):
        diagonal = _as_nonlocal_response_diagonal(
            diagonal_fn(molecule, occupation_tolerance=occupation_tolerance),
            delta_eps=delta_eps,
            label="Nonlocal A response diagonal",
        )

    return (
        _wrap_action(action_a_raw, "Nonlocal A response action"),
        _wrap_action(action_b_raw, "Nonlocal B response action")
        if need_b_terms and action_b_raw is not None
        else None,
        diagonal,
    )


def _restricted_transition_density(orbo: Array, orbv: Array, values: Array, *, bottom: bool) -> Array:
    values = jnp.asarray(values)
    if bottom:
        return 2.0 * jnp.einsum(
            "nia,pi,qa->npq",
            values,
            orbo,
            orbv,
            precision=Precision.HIGHEST,
        )
    return 2.0 * jnp.einsum(
        "nia,pa,qi->npq",
        values,
        orbv,
        orbo,
        precision=Precision.HIGHEST,
    )


def _restricted_project_response(
    response_ao: Array,
    orbo: Array,
    orbv: Array,
    *,
    bottom: bool,
) -> Array:
    if bottom:
        return jnp.einsum(
            "npq,pi,qa->nia",
            response_ao,
            orbo,
            orbv,
            precision=Precision.HIGHEST,
        )
    return jnp.einsum(
        "npq,qi,pa->nia",
        response_ao,
        orbo,
        orbv,
        precision=Precision.HIGHEST,
    )


def _jk_from_full_eri(eri: Array, density: Array) -> tuple[Array, Array]:
    j_mat = jnp.einsum("pqrs,nrs->npq", eri, density, precision=Precision.HIGHEST)
    k_mat = jnp.einsum("prqs,nrs->npq", eri, density, precision=Precision.HIGHEST)
    return j_mat, k_mat


def _j_from_full_eri(eri: Array, density: Array) -> Array:
    return jnp.einsum("pqrs,nrs->npq", eri, density, precision=Precision.HIGHEST)


def _rsh_df_jk(factors, factors_lr, density, coefficients):
    """Full J and sr K + (lr - sr) K_lr for ordered transition densities."""
    from ..scf.rsh import _combine_df_jk
    return _combine_df_jk(factors, factors_lr, coefficients,
                          lambda b: _jk_from_df_factors(b, density),
                          lambda b: _j_from_df_factors(b, density))


def _jk_from_df_factors(df_factors: Array, density: Array) -> tuple[Array, Array]:
    if df_factors.ndim == 2:
        from ..integrals.molecular.jk import build_jk_from_df
        return jax.lax.map(lambda d: build_jk_from_df(df_factors, d, symmetrize=False), density)
    rho_aux = jnp.einsum("Qpq,npq->nQ", df_factors, density, precision=Precision.HIGHEST)
    j_mat = jnp.einsum("nQ,Qpq->npq", rho_aux, df_factors, precision=Precision.HIGHEST)
    k_mat = jnp.einsum(
        "Qpr,Qqs,nrs->npq",
        df_factors,
        df_factors,
        density,
        precision=Precision.HIGHEST,
    )
    return j_mat, k_mat


def _j_from_df_factors(df_factors: Array, density: Array) -> Array:
    if df_factors.ndim == 2:
        from ..integrals.molecular.jk import build_j_from_df
        return jax.lax.map(lambda d: build_j_from_df(df_factors, d), density)
    rho_aux = jnp.einsum("Qpq,npq->nQ", df_factors, density, precision=Precision.HIGHEST)
    return jnp.einsum("nQ,Qpq->npq", rho_aux, df_factors, precision=Precision.HIGHEST)


def _jk_from_eri_pair_matrix(eri_pair_matrix: Array, density: Array, *, max_memory=None) -> tuple[Array, Array]:
    from ..integrals.molecular.jk import build_jk_from_packed
    return build_jk_from_packed(eri_pair_matrix, density, max_memory=max_memory)


def _j_from_eri_pair_matrix(eri_pair_matrix: Array, density: Array, *, max_memory=None) -> Array:
    from ..integrals.molecular.jk import build_jk_from_packed
    return build_jk_from_packed(eri_pair_matrix, density, with_k=False, max_memory=max_memory)[0]


def _restricted_df_mo_response_action(
    df_factors: Array,
    orbo: Array,
    orbv: Array,
    hybrid_fraction: Any,
    *,
    include_exchange: bool,
    dtype: Any,
    cache_half: bool = False,
) -> Callable[..., Array]:
    return build_restricted_lowrank_mo_response_action(
        df_factors,
        df_factors,
        orbo,
        orbv,
        hybrid_fraction,
        include_exchange=include_exchange,
        dtype=dtype, cache_half=cache_half,
    )


def _restricted_ao_response_action(
    molecule: Any,
    hybrid_fraction: Any,
    *,
    include_exchange: bool,
    dtype: Any,
    two_electron_mode: str = "auto",
    include_coulomb: bool = True,
    eri_cache_bytes: int = 0,
    direct_tol: float = 0.0,
    direct_workers: int = 8,
    packed_max_memory: float | None = None,
) -> Callable[[Array], Array]:
    alpha = jnp.asarray(hybrid_fraction, dtype=dtype)
    rsh = _restricted_rsh_coefficients(molecule)
    eri_lr = None
    mode = str(two_electron_mode).lower()
    direct_basis = getattr(molecule, "direct_basis", None)
    use_direct = mode in {"auto", "direct"} and direct_basis is not None
    if rsh is not None:
        _validate_restricted_rsh_mode(molecule, two_electron_mode)
        _, long_range, short_range = rsh
        alpha = jnp.asarray(short_range, dtype=dtype)
        if not use_direct and getattr(molecule, "df_factors_lr", None) is None:
            eri_lr = jnp.asarray(molecule.eri_lr, dtype=dtype)
        include_exchange = True
    df_factors = getattr(molecule, "df_factors", None)
    if mode == "df" and (df_factors is None or int(jnp.asarray(df_factors).size) == 0):
        raise ValueError(
            'response_two_electron_mode="df" requires molecule.df_factors. '
            'Build the reference with response_df_mode="df" or jk_backend="df".'
        )
    if use_direct:
        if rsh is not None:
            from ..scf.rsh import _direct_rsh_jk
            # The shared SCF/response action already includes both exchange
            # coefficients. It streams LR exchange without a Coulomb cache.
            jk_fn = lambda density: _direct_rsh_jk(
                direct_basis, density, rsh, with_j=include_coulomb,
                screening_threshold=direct_tol, workers=direct_workers)
            alpha = jnp.asarray(1., dtype=dtype)
        else:
            from ..integrals.backends.native.jk import NativeDirectBasis, _selected_jk
            jk_fn = (direct_basis.prepare_jk(cache_bytes=eri_cache_bytes,
                                            screening_threshold=direct_tol, workers=direct_workers,
                                            with_j=include_coulomb, with_k=include_exchange)
                     if type(direct_basis) is NativeDirectBasis else
                     lambda density: _selected_jk(
                         direct_basis, density, with_j=include_coulomb, with_k=include_exchange,
                         screening_threshold=direct_tol, workers=direct_workers))
        j_fn = lambda density: jk_fn(density)[0]
    elif mode in {"auto", "df"} and df_factors is not None and int(jnp.asarray(df_factors).size) > 0:
        source = jnp.asarray(df_factors, dtype=dtype)
        if rsh is None:
            jk_fn = lambda density: _jk_from_df_factors(source, density)
        else:
            lr = jnp.asarray(molecule.df_factors_lr, dtype=dtype)
            jk_fn = lambda density: _rsh_df_jk(source, lr, density, rsh)
            alpha = jnp.asarray(1., dtype=dtype)
        j_fn = lambda density: _j_from_df_factors(source, density)
    else:
        eri_pair_matrix = getattr(molecule, "eri_pair_matrix", None)
        if eri_pair_matrix is not None and int(jnp.asarray(eri_pair_matrix).size) > 0:
            source = jnp.asarray(eri_pair_matrix, dtype=dtype)
            jk_fn = lambda density: _jk_from_eri_pair_matrix(source, density, max_memory=packed_max_memory)
            j_fn = lambda density: _j_from_eri_pair_matrix(source, density, max_memory=packed_max_memory)
        else:
            rep_tensor = getattr(molecule, "rep_tensor", None)
            if rep_tensor is None or int(jnp.asarray(rep_tensor).size) == 0:
                raise ValueError(
                    "The molecule must provide rep_tensor or eri_pair_matrix for the AO "
                    "response action. response_two_electron_mode=\"df\" requires "
                    "df_factors."
                )
            source = jnp.asarray(rep_tensor, dtype=dtype)
            jk_fn = lambda density: _jk_from_full_eri(source, density)
            j_fn = lambda density: _j_from_full_eri(source, density)

    def action(density: Array) -> Array:
        original_shape = jnp.asarray(density).shape
        density_ao = jnp.asarray(density, dtype=dtype).reshape(-1, original_shape[-2], original_shape[-1])
        if not include_exchange:
            return j_fn(density_ao).reshape(original_shape)
        j_mat, k_mat = jk_fn(density_ao)
        exchange = alpha*k_mat
        if eri_lr is not None:
            _, k_lr = _jk_from_full_eri(eri_lr, density_ao)
            exchange = exchange+(long_range-short_range)*k_lr
        return ((j_mat if include_coulomb else jnp.zeros_like(j_mat)) - 0.5 * exchange).reshape(original_shape)

    return action


def _restricted_rsh_coefficients(molecule):
    from gradscf.scf.rsh import response_rsh_coefficients

    return response_rsh_coefficients(molecule)


def _validate_restricted_rsh_mode(molecule, two_electron_mode):
    mode = str(two_electron_mode).lower()
    if getattr(molecule, "df_factors_lr", None) is not None:
        if mode not in {"auto", "df"}:
            raise NotImplementedError("Paired range-separated RI requires auto or df response.")
        if any(getattr(molecule, name, None) is not None
               for name in ("response_df_factors_j", "response_df_factors_k")):
            raise ValueError("Separate response fits cannot override a paired range-separated RI reference.")
    elif mode not in {"auto", "direct"}:
        raise NotImplementedError("Use native direct J/K or full AO ERIs, or provide paired RI factors.")


def _unused_ao_response_action(_density: Array) -> Array:
    raise RuntimeError("AO response action is unavailable for the selected low-rank backend.")


def _fixed_native_direct(molecule, mode):
    """TD uses a fixed Schwarz mask, independent of the trial density."""
    from ..integrals.backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis

    provider = getattr(molecule, "direct_basis", None)
    if type(provider) is ProjectedNativeDirectBasis:
        provider = provider.primitive_basis
    return mode in {"auto", "direct"} and type(provider) is NativeDirectBasis


def _require_nonempty_factor(value: Any, *, name: str, mode_hint: str) -> Array:
    from ._ris_stream import StreamedFit

    if isinstance(value, StreamedFit):
        return value
    if value is None or int(jnp.asarray(value).size) == 0:
        raise ValueError(f"{name} is required. Build the reference with {mode_hint}.")
    return value


def _restricted_lowrank_response_action_for_options(
    molecule: Any,
    orbo: Array,
    orbv: Array,
    hybrid_fraction: Any,
    *,
    response_kernel_options: ResponseKernelOptions,
    include_exchange: bool,
    need_b_terms: bool,
    dtype: Any,
    cache_half: bool = False,
) -> Callable[..., Array] | None:
    mode = response_kernel_options.two_electron_mode
    if mode == "direct":
        return None

    if response_kernel_options.minimal:
        # An RSH parent can also hold standard SCF DF factors. Only a
        # response-specific fit of the combined interaction belongs here.
        metadata = getattr(molecule, "response_df_metadata", None)
        rsh = getattr(molecule, "range_separated_coefficients", None)
        window = None
        if isinstance(metadata, tuple) and len(metadata) == 3:
            signature, coefficients, window = metadata
            if signature != response_kernel_options.ris_signature or coefficients != rsh:
                raise ValueError("RIS factors do not match the requested response fit.")
        elif rsh is not None or response_kernel_options.ris_k_cutoff_ev is not None:
            raise ValueError("RIS range separation and K truncation require a prepared response fit.")
        j = _require_nonempty_factor(getattr(molecule, "response_df_factors_j", None),
            name="molecule.response_df_factors_j", mode_hint='response_df_mode="ris"')
        k = None
        if include_exchange:
            k = _require_nonempty_factor(getattr(molecule, "response_df_factors_k", None),
                name="molecule.response_df_factors_k", mode_hint='response_df_mode="ris"')
            if (rsh is None and response_kernel_options.ris_j_fit == response_kernel_options.ris_k_fit
                    and isinstance(metadata, tuple) and len(metadata) == 3):
                # A common numerical factor may re-enter a jitted driver as two leaves.
                k = j
        return build_restricted_lowrank_mo_response_action(
            j, k, orbo, orbv, hybrid_fraction, include_exchange=include_exchange,
            dtype=dtype, cache_half=cache_half, need_b_terms=need_b_terms,
            aux_chunk_size=response_kernel_options.ris_aux_chunk_size, exchange_window=window)

    df_factors = getattr(molecule, "df_factors", None)
    factors_lr = getattr(molecule, "df_factors_lr", None)
    if factors_lr is not None:
        _, lr, sr = molecule.range_separated_coefficients
        return build_restricted_lowrank_mo_response_action(
            df_factors, df_factors, orbo, orbv, sr, include_exchange=sr != 0.,
            dtype=dtype, cache_half=cache_half, lr_factors=factors_lr, lr_correction=lr-sr)
    if mode == "auto":
        if df_factors is None or int(jnp.asarray(df_factors).size) == 0:
            return None
        return _restricted_df_mo_response_action(
            df_factors,
            orbo,
            orbv,
            hybrid_fraction,
            include_exchange=include_exchange,
            dtype=dtype, cache_half=cache_half,
        )

    if mode == "df":
        response_j = getattr(molecule, "response_df_factors_j", None)
        response_k = getattr(molecule, "response_df_factors_k", None)
        if response_j is None or int(jnp.asarray(response_j).size) == 0:
            response_j = _require_nonempty_factor(
                df_factors,
                name="molecule.df_factors or molecule.response_df_factors_j",
                mode_hint='response_df_mode="df" or jk_backend="df"',
            )
        if response_k is None or int(jnp.asarray(response_k).size) == 0:
            response_k = response_j
        return build_restricted_lowrank_mo_response_action(
            response_j,
            response_k,
            orbo,
            orbv,
            hybrid_fraction,
            include_exchange=include_exchange,
            dtype=dtype, cache_half=cache_half,
        )

    raise ValueError(f"Unsupported response two-electron mode {mode!r}.")


def _build_restricted_response_operator_data(
    molecule: Any,
    xc_functional: Any | None = None,
    *,
    xc_params: Any | None = None,
    occupation_tolerance: float = 1e-8,
    need_b_terms: bool = True,
    response_kernel_options: ResponseKernelOptions | dict[str, Any] | None = None,
    singlet: bool = True,
    _memory_plan=None,
) -> _RestrictedResponseOperatorData:
    response_options = normalize_response_kernel_options(
        response_kernel_options,
        default_max_memory=getattr(molecule, "max_memory", DEFAULT_MAX_MEMORY_MB))
    resolved_xc = _resolve_xc_functional(molecule, xc_functional, xc_params)
    minimal = response_options.minimal
    if minimal and not singlet:
        raise NotImplementedError("Restricted RIS and RISP currently support singlets only.")
    if not singlet and getattr(resolved_xc, "xc_spec", None) != "hf":
        raise NotImplementedError("The triplet AO response option currently requires HF.")
    rsh = _restricted_rsh_coefficients(molecule)
    functional_rsh = getattr(resolved_xc, "range_separated_coefficients", None)
    if rsh is not None or functional_rsh is not None:
        if rsh is None or functional_rsh != rsh:
            raise ValueError("A full RSH reference requires a matching complete response functional.")
        from gradscf.scf.rsh import response_rsh_coefficients
        response_rsh_coefficients(molecule, xc_spec=getattr(resolved_xc, "xc_spec", None))
        if not minimal:
            _validate_restricted_rsh_mode(molecule, response_options.two_electron_mode)
    _raise_if_strict_local_hf_response(resolved_xc)
    weights = jnp.asarray(molecule.grid.weights)
    orbo, orbv, delta_eps, _ = _restricted_orbital_data(
        molecule,
        occupation_tolerance,
    )
    fock_occupied = fock_virtual = None
    fock = getattr(molecule, "fock_matrix", None)
    if fock is not None:
        fock = jnp.asarray(fock)
        if fock.shape != (orbo.shape[0], orbo.shape[0]) or jnp.iscomplexobj(fock):
            raise ValueError("Noncanonical restricted response requires a real AO fock_matrix of shape (nao, nao).")
        _assert_finite(fock, label="AO fock_matrix")
        fock_occupied = orbo.T @ fock @ orbo
        fock_virtual = orbv.T @ fock @ orbv
        # Diagonal entries remain useful as a preconditioner, while the action
        # below uses both complete blocks. No canonicalization is performed.
        delta_eps = jnp.diag(fock_virtual)[None, :] - jnp.diag(fock_occupied)[:, None]

    xc_response_action_fn = None
    linear_xc_response = False
    hybrid_fraction = 0.0
    nonlocal_xc_a_action_fn = None
    nonlocal_xc_b_action_fn = None

    from ._semilocal_response import SemilocalResponseFunctional
    standard_hf = isinstance(resolved_xc, SemilocalResponseFunctional) and resolved_xc.xc_spec == "hf"
    response_dtype = jnp.result_type(delta_eps, weights)
    memory_plan = _memory_plan or plan_response_memory(
        orbo.shape[0], delta_eps.size, 1, response_dtype, response_options.max_memory,
        rpa=need_b_terms,
        direct_basis=(getattr(molecule, "direct_basis", None)
                      if response_options.two_electron_mode in {"auto", "direct"} else None),
        integral_cache="none" if rsh is not None and getattr(molecule, "direct_basis", None) is not None
                       else response_options.integral_cache,
        direct_workers=response_options.direct_workers, direct_tol=response_options.direct_tol,
        grid_block_size=(response_options.grid_block_size
                         if not minimal and resolved_xc is not None and not standard_hf else 0),
        **_response_memory_inputs(
            molecule, resolved_xc, minimal=minimal, ri_batch=(orbo.shape[1], 64 if need_b_terms else 32)
            if minimal or response_options.two_electron_mode in {"auto", "df"} else None),
    )
    molecule = _response_grid_view(molecule, memory_plan.grid_block_size,
        native_private_output_bytes=memory_plan.native_private_output_bytes)
    if minimal:
        # Omit the explicit semilocal kernel. The parent KS state still
        # depends on the full functional, including its orbital response.
        if rsh is not None:
            hybrid_fraction = 1.0 if any(rsh[1:]) else 0.0
        elif resolved_xc is None:
            hybrid_fraction = getattr(molecule, "exact_exchange_fraction", 0.0)
        else:
            hybrid_fraction = getattr(resolved_xc, "exact_exchange_fraction", 0.0)
            if not isinstance(hybrid_fraction, (int, float, np.number)):
                hybrid_fraction = _strict_hybrid_fraction(resolved_xc, molecule, None)
    elif standard_hf:
        # HF has no quadrature contribution. Even a zero local kernel would
        # otherwise construct a useless grid-by-occupied-by-virtual tensor.
        hybrid_fraction = resolved_xc.exact_exchange_fraction
    elif resolved_xc is not None:
        # The standard adapter already evaluates density for its grid tensor
        # and declares a constant HF fraction. Arbitrary adapters may use the
        # density in local-kernel or local-HF callbacks, so retain it for them.
        if type(resolved_xc) is SemilocalResponseFunctional:
            total_density = None
            hybrid_fraction = resolved_xc.exact_exchange_fraction
        else:
            total_density = _density_on_grid(molecule)
            hybrid_fraction = _strict_hybrid_fraction(
                resolved_xc,
                molecule,
                total_density,
            )
        grid_response_tensor = getattr(resolved_xc, "grid_response_tensor", None)
        grid_response_hvp = getattr(resolved_xc, "grid_response_hvp", None)
        ao_kernel_action = getattr(resolved_xc, "ao_kernel_action", None)
        if callable(ao_kernel_action):
            def xc_response_action_fn(values):
                tangent = _restricted_transition_density(orbo, orbv, values, bottom=False)
                response = jax.vmap(lambda d: ao_kernel_action(molecule, d))(tangent)
                return _restricted_project_response(response, orbo, orbv, bottom=False)
        elif callable(grid_response_hvp):
            feature_kind = normalize_response_feature_kind(
                getattr(resolved_xc, "response_feature_kind", None),
                default="LDA",
                label="response_feature_kind",
            )
            xc_response_action_fn = _restricted_grid_xc_response_hvp(
                molecule,
                orbo,
                orbv,
                grid_response_hvp,
                feature_kind=str(feature_kind),
                dtype=jnp.asarray(weights).dtype,
                block_size=memory_plan.grid_block_size,
            )
        elif callable(grid_response_tensor):
            strict_tensor = _as_grid_response_tensor(
                grid_response_tensor(molecule),
                ngrids=int(weights.shape[0]),
            )
            feature_kind = getattr(resolved_xc, "response_feature_kind", None)
            if feature_kind is None:
                feature_kind = infer_response_feature_kind(strict_tensor)
            feature_kind = normalize_response_feature_kind(
                feature_kind,
                label="response_feature_kind",
            )
            expected_features = _RESPONSE_FEATURE_COUNTS[str(feature_kind)]
            if strict_tensor.shape[0] != expected_features:
                raise ValueError(
                    "Strict response tensor feature dimension must match the "
                    "transition-feature dimension "
                    f"(got {strict_tensor.shape[0]} vs {expected_features})."
                )
            xc_response_action_fn, _ = _restricted_grid_xc_response(
                molecule,
                orbo,
                orbv,
                strict_tensor * weights[None, None, :],
                feature_kind=str(feature_kind),
                dtype=jnp.asarray(weights).dtype,
                block_size=memory_plan.grid_block_size,
                compute_diagonal=False,
                cache_orbitals=bool(memory_plan.orbital_grid_cache_bytes),
            )
            linear_xc_response = True
        else:
            feature_kind = normalize_response_feature_kind(
                getattr(resolved_xc, "response_feature_kind", None),
                default="LDA",
                label="response_feature_kind",
            )
            if feature_kind != "LDA":
                raise ValueError(
                    "Strict PySCF-aligned TDDFT requires grid_response_tensor for "
                    f"{feature_kind} functionals. The scalar local-kernel projection "
                    "path is an approximation and is disabled."
                )
            grid_kernel = getattr(resolved_xc, "grid_kernel", None)
            if callable(grid_kernel):
                local_fxc = grid_kernel(molecule)
            else:
                local_fxc = resolved_xc.local_kernel(total_density)
            local_fxc = _as_grid_values(local_fxc, total_density, label="XC kernel")
            xc_response_action_fn, _ = _restricted_grid_xc_response(
                molecule,
                feature_kind="LDA",
                orbo=orbo,
                orbv=orbv,
                weighted_hessian=(weights * local_fxc)[None, None, :],
                dtype=jnp.asarray(weights).dtype,
                block_size=memory_plan.grid_block_size,
                compute_diagonal=False,
                cache_orbitals=bool(memory_plan.orbital_grid_cache_bytes),
            )
            linear_xc_response = True

        (
            pair_nonlocal_a_action,
            pair_nonlocal_b_action,
            _,
        ) = _resolve_nonlocal_response_action_pair(
            resolved_xc,
            molecule,
            delta_eps=delta_eps,
            occupation_tolerance=occupation_tolerance,
            need_b_terms=need_b_terms,
        )
        if pair_nonlocal_a_action is not None:
            nonlocal_xc_a_action_fn = pair_nonlocal_a_action
            if need_b_terms:
                nonlocal_xc_b_action_fn = pair_nonlocal_b_action

    include_exchange = _needs_exchange_terms(hybrid_fraction)
    use_ri = minimal or rsh is None or getattr(molecule, "df_factors_lr", None) is not None
    ao_mo_response_action_fn = None if not use_ri or not singlet else _restricted_lowrank_response_action_for_options(
        molecule,
        orbo,
        orbv,
        hybrid_fraction,
        response_kernel_options=response_options,
        include_exchange=include_exchange,
        need_b_terms=need_b_terms,
        dtype=response_dtype,
        cache_half=bool(memory_plan.ri_half_cache_bytes),
    )
    if ao_mo_response_action_fn is None:
        ao_response_action_fn = _restricted_ao_response_action(
            molecule,
            hybrid_fraction,
            include_exchange=include_exchange,
            dtype=response_dtype,
            two_electron_mode=response_options.two_electron_mode,
            include_coulomb=singlet,
            eri_cache_bytes=memory_plan.eri_cache_bytes,
            direct_tol=response_options.direct_tol,
            direct_workers=response_options.direct_workers,
            packed_max_memory=(memory_plan.packed_jk_workspace_bytes / 1_000_000
                               if memory_plan.packed_jk_workspace_bytes else None),
        )
    else:
        ao_response_action_fn = _unused_ao_response_action

    return _RestrictedResponseOperatorData(
        delta_eps=delta_eps,
        orbo=orbo,
        orbv=orbv,
        ao_response_action_fn=ao_response_action_fn,
        ao_mo_response_action_fn=ao_mo_response_action_fn,
        xc_response_action_fn=xc_response_action_fn,
        hybrid_fraction=hybrid_fraction,
        nonlocal_xc_a_action_fn=nonlocal_xc_a_action_fn,
        nonlocal_xc_b_action_fn=nonlocal_xc_b_action_fn,
        fock_occupied=fock_occupied,
        fock_virtual=fock_virtual,
        memory_plan=memory_plan,
        linear_xc_response=linear_xc_response,
        reuse_linear_action=(
            (ao_mo_response_action_fn is not None
             or _fixed_native_direct(molecule, response_options.two_electron_mode))
            and (resolved_xc is None or type(resolved_xc) is SemilocalResponseFunctional)
            and (xc_response_action_fn is None or linear_xc_response)
            and nonlocal_xc_a_action_fn is None and nonlocal_xc_b_action_fn is None
        ),
    )


def _restricted_xc_action(data: _RestrictedResponseOperatorData, x: Array) -> Array:
    out = jnp.zeros_like(x)
    if data.xc_response_action_fn is not None:
        out = out + data.xc_response_action_fn(x)
    return out


def _restricted_ao_mo_action(
    data: _RestrictedResponseOperatorData,
    x: Array,
    *,
    bottom_density: bool,
    bottom_projection: bool,
) -> Array:
    if data.ao_mo_response_action_fn is not None:
        return data.ao_mo_response_action_fn(
            x,
            bottom_density=bottom_density,
            bottom_projection=bottom_projection,
        )
    density = _restricted_transition_density(
        data.orbo,
        data.orbv,
        x,
        bottom=bottom_density,
    )
    response_ao = data.ao_response_action_fn(density)
    return _restricted_project_response(
        response_ao,
        data.orbo,
        data.orbv,
        bottom=bottom_projection,
    )


def _restricted_fock_action(data: _RestrictedResponseOperatorData, x: Array) -> Array:
    if data.fock_occupied is None:
        return x * data.delta_eps[None, :, :]
    return (jnp.einsum("nia,ab->nib", x, data.fock_virtual, precision=Precision.HIGHEST)
            - jnp.einsum("ij,nja->nia", data.fock_occupied, x, precision=Precision.HIGHEST))


def _restricted_a_action(data: _RestrictedResponseOperatorData, x: Array) -> Array:
    out = _restricted_fock_action(data, x) + _restricted_ao_mo_action(
        data,
        x,
        bottom_density=False,
        bottom_projection=False,
    )
    out = out + _restricted_xc_action(data, x)
    if data.nonlocal_xc_a_action_fn is not None:
        out = out + data.nonlocal_xc_a_action_fn(x)
    return out


def _restricted_b_action(data: _RestrictedResponseOperatorData, x: Array) -> Array:
    out = _restricted_ao_mo_action(
        data,
        x,
        bottom_density=True,
        bottom_projection=False,
    )
    out = out + _restricted_xc_action(data, x)
    if data.nonlocal_xc_b_action_fn is not None:
        out = out + data.nonlocal_xc_b_action_fn(x)
    return out


def _restricted_tda_diagonal(data: _RestrictedResponseOperatorData) -> Array:
    return data.delta_eps


def _restricted_tdhf_action(
    data: _RestrictedResponseOperatorData,
    x: Array,
    y: Array,
) -> tuple[Array, Array]:
    # Both TDHF rows contain the same local XC sum. Fixed grid tensors are
    # linear; opaque callbacks can clip or couple complete fields and must
    # retain their separate X/Y evaluations.
    xc_response = (_restricted_xc_action(data, x + y)
                   if data.linear_xc_response else
                   _restricted_xc_action(data, x) + _restricted_xc_action(data, y))
    pair = getattr(data.ao_mo_response_action_fn, "pair", None)
    if (pair is not None and data.nonlocal_xc_a_action_fn is None
            and data.nonlocal_xc_b_action_fn is None):
        upper, lower = pair(x, y)
        return (_restricted_fock_action(data, x) + upper + xc_response,
                _restricted_fock_action(data, y) + lower + xc_response)
    if (data.ao_mo_response_action_fn is None
            and data.nonlocal_xc_a_action_fn is None
            and data.nonlocal_xc_b_action_fn is None):
        # For ordinary real AO J/K, R(D.T)=R(D).T. Combining X and Y
        # densities shares one integral traversal between the two TDHF rows.
        density = (
            _restricted_transition_density(data.orbo, data.orbv, x, bottom=False)
            + _restricted_transition_density(data.orbo, data.orbv, y, bottom=True)
        )
        response = data.ao_response_action_fn(density)
        return (
            _restricted_fock_action(data, x) + _restricted_project_response(
                response, data.orbo, data.orbv, bottom=False) + xc_response,
            _restricted_fock_action(data, y) + _restricted_project_response(
                response, data.orbo, data.orbv, bottom=True) + xc_response,
        )
    data_without_xc = replace(data, xc_response_action_fn=None)
    return (
        _restricted_a_action(data_without_xc, x) + _restricted_b_action(data_without_xc, y) + xc_response,
        _restricted_b_action(data_without_xc, x) + _restricted_a_action(data_without_xc, y) + xc_response,
    )


def _map_response_vectors(action, values, batch_size):
    """Apply sequential vector microbatches; retain only the final OV rows."""
    count = values.shape[0]
    if count <= batch_size:
        return action(values)
    padded = ((count + batch_size - 1) // batch_size) * batch_size
    values = jnp.pad(values, ((0, padded - count),) + ((0, 0),) * (values.ndim - 1))
    blocks = values.reshape(-1, batch_size, *values.shape[1:])
    result = jax.lax.map(jax.checkpoint(action), blocks)
    return result.reshape(padded, *result.shape[2:])[:count]


def build_restricted_tda_operator(
    molecule: Any,
    xc_functional: Any | None = None,
    *,
    xc_params: Any | None = None,
    occupation_tolerance: float = 1e-8,
    response_kernel_options: ResponseKernelOptions | dict[str, Any] | None = None,
    singlet: bool = True,
    _memory_plan=None,
):
    data = _build_restricted_response_operator_data(
        molecule,
        xc_functional,
        xc_params=xc_params,
        occupation_tolerance=occupation_tolerance,
        need_b_terms=False,
        response_kernel_options=response_kernel_options,
        singlet=singlet,
        _memory_plan=_memory_plan,
    )
    delta_eps = data.delta_eps
    nocc, nvir = delta_eps.shape
    dim = int(nocc * nvir)

    diagonal = _restricted_tda_diagonal(data).reshape(-1)
    plan = data.memory_plan

    def vind(x: Array) -> Array:
        x = jnp.asarray(x).reshape(-1, nocc, nvir)
        return _map_response_vectors(lambda block: _restricted_a_action(data, block),
                                     x, plan.batch_size).reshape(-1, dim)

    vind.memory_plan = plan
    return vind, diagonal, delta_eps


def build_restricted_tdhf_operator(
    molecule: Any,
    xc_functional: Any | None = None,
    *,
    xc_params: Any | None = None,
    occupation_tolerance: float = 1e-8,
    response_kernel_options: ResponseKernelOptions | dict[str, Any] | None = None,
    _memory_plan=None,
):
    data = _build_restricted_response_operator_data(
        molecule,
        xc_functional,
        xc_params=xc_params,
        occupation_tolerance=occupation_tolerance,
        response_kernel_options=response_kernel_options,
        _memory_plan=_memory_plan,
    )
    delta_eps = data.delta_eps
    nocc, nvir = delta_eps.shape
    dim = int(nocc * nvir)
    plan = data.memory_plan

    def block_action(z: Array) -> Array:
        z = jnp.asarray(z).reshape(-1, 2 * dim)
        x = z[:, :dim].reshape(-1, nocc, nvir)
        y = z[:, dim:].reshape(-1, nocc, nvir)
        upper, lower = _restricted_tdhf_action(data, x, y)
        return jnp.concatenate(
            [upper.reshape(-1, dim), -lower.reshape(-1, dim)],
            axis=-1,
        )

    def vind(z: Array) -> Array:
        rows = jnp.asarray(z).reshape(-1, 2 * dim)
        return _map_response_vectors(block_action, rows, plan.batch_size)

    vind.memory_plan = plan
    vind.delta_eps = delta_eps
    vind.reuse_linear_action = data.reuse_linear_action
    return vind


def gen_tda_vind(
    molecule: Any,
    xc_functional: Any | None = None,
    *,
    xc_params: Any | None = None,
    occupation_tolerance: float = 1e-8,
    response_kernel_options: ResponseKernelOptions | dict[str, Any] | None = None,
):
    vind, _, _ = build_restricted_tda_operator(
        molecule,
        xc_functional,
        xc_params=xc_params,
        occupation_tolerance=occupation_tolerance,
        response_kernel_options=response_kernel_options,
    )
    return vind


def gen_tdhf_vind(
    molecule: Any,
    xc_functional: Any | None = None,
    *,
    xc_params: Any | None = None,
    occupation_tolerance: float = 1e-8,
    response_kernel_options: ResponseKernelOptions | dict[str, Any] | None = None,
    _memory_plan=None,
):
    return build_restricted_tdhf_operator(
        molecule,
        xc_functional,
        xc_params=xc_params,
        occupation_tolerance=occupation_tolerance,
        response_kernel_options=response_kernel_options,
        _memory_plan=_memory_plan,
    )
