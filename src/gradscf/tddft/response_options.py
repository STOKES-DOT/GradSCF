from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from numbers import Integral, Real
from typing import Any, Literal, NamedTuple

import numpy as np

from .._memory import DEFAULT_MAX_MEMORY_MB, array_storage_bytes, validate_memory_mb, workspace_bytes
from ..integrals.backends.native.jk import native_jk_workspace_bytes as _native_direct_workspace_bytes


TwoElectronMode = Literal["auto", "direct", "df", "ris", "risp"]
RISFit = Literal["s", "sp", "spd"]


@dataclass(frozen=True)
class ResponseKernelOptions:
    """Options controlling the two-electron part of restricted TD response."""

    two_electron_mode: TwoElectronMode = "auto"
    ris_theta: float = 0.2
    ris_j_fit: RISFit | None = None
    ris_k_fit: RISFit = "s"
    ris_aux_chunk_size: int = 256
    max_memory: float = DEFAULT_MAX_MEMORY_MB
    integral_cache: Literal["auto", "none"] = "auto"
    direct_tol: float = 0.0
    direct_workers: int = 8
    grid_block_size: int = 8192
    ris_exclude_hydrogen: bool = False
    ris_k_cutoff_ev: float | None = None
    ris_storage: Literal["auto", "packed", "stream"] = "auto"

    def __post_init__(self):
        if self.ris_j_fit is None:
            fit = "s" if str(self.two_electron_mode).lower() == "ris" else "sp"
            object.__setattr__(self, "ris_j_fit", fit)

    @property
    def minimal(self):
        return self.two_electron_mode in {"ris", "risp"}

    @property
    def ris_signature(self):
        return (self.two_electron_mode, self.ris_theta, self.ris_j_fit, self.ris_k_fit,
                self.ris_exclude_hydrogen, self.ris_k_cutoff_ev)


_OPTION_FIELDS = {field.name for field in fields(ResponseKernelOptions)}
_TWO_ELECTRON_MODES = {"auto", "direct", "df", "ris", "risp"}
_RIS_FITS = {"s", "sp", "spd"}


def normalize_response_kernel_options(
    options: ResponseKernelOptions | dict[str, Any] | None,
    *,
    default_max_memory: float = DEFAULT_MAX_MEMORY_MB,
) -> ResponseKernelOptions:
    if options is None:
        normalized = ResponseKernelOptions(max_memory=default_max_memory)
    elif isinstance(options, ResponseKernelOptions):
        normalized = options
    elif isinstance(options, dict):
        unknown = sorted(set(options) - _OPTION_FIELDS)
        if unknown:
            raise ValueError(f"Unknown response kernel option(s): {', '.join(unknown)}.")
        normalized = ResponseKernelOptions(**{"max_memory": default_max_memory, **options})
    else:
        raise TypeError(
            "response_kernel_options must be None, a ResponseKernelOptions instance, "
            "or a mapping."
        )

    mode = str(normalized.two_electron_mode).lower()
    integral_cache = str(normalized.integral_cache).lower()
    if integral_cache not in {"auto", "none"}:
        raise ValueError("integral_cache must be 'auto' or 'none'.")
    if (isinstance(normalized.direct_tol, bool) or not isinstance(normalized.direct_tol, Real)
            or not isfinite(normalized.direct_tol) or normalized.direct_tol < 0):
        raise ValueError("direct_tol must be finite and nonnegative.")
    for name in ("direct_workers", "grid_block_size"):
        value = getattr(normalized, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if mode not in _TWO_ELECTRON_MODES:
        raise ValueError(
            "two_electron_mode must be one of {'auto', 'direct', 'df', 'ris', 'risp'}, "
            f"got {normalized.two_electron_mode!r}."
        )
    j_fit = str(normalized.ris_j_fit).lower()
    k_fit = str(normalized.ris_k_fit).lower()
    if j_fit not in _RIS_FITS:
        raise ValueError(f"ris_j_fit must be one of {{'s', 'sp', 'spd'}}, got {j_fit!r}.")
    if k_fit not in _RIS_FITS:
        raise ValueError(f"ris_k_fit must be one of {{'s', 'sp', 'spd'}}, got {k_fit!r}.")
    theta = normalized.ris_theta
    if isinstance(theta, bool) or not isinstance(theta, Real) or not isfinite(theta) or theta <= 0:
        raise ValueError("ris_theta must be finite and positive.")
    cutoff = normalized.ris_k_cutoff_ev
    if cutoff is not None and (isinstance(cutoff, bool) or not isinstance(cutoff, Real)
                               or not isfinite(cutoff) or cutoff < 0):
        raise ValueError("ris_k_cutoff_ev must be finite and nonnegative.")
    chunk = normalized.ris_aux_chunk_size
    if isinstance(chunk, bool) or not isinstance(chunk, Integral) or chunk <= 0:
        raise ValueError("ris_aux_chunk_size must be a positive integer.")
    if not isinstance(normalized.ris_exclude_hydrogen, bool):
        raise ValueError("ris_exclude_hydrogen must be boolean.")
    if mode not in {"ris", "risp"} and (
            normalized.ris_exclude_hydrogen or normalized.ris_k_cutoff_ev is not None
            or normalized.ris_storage != "auto"):
        raise ValueError("Minimal fit controls require ris or risp.")
    if normalized.ris_storage not in ("auto", "packed", "stream"):
        raise ValueError("ris_storage must be auto, packed or stream.")
    validate_memory_mb(normalized.max_memory)

    return ResponseKernelOptions(
        two_electron_mode=mode,  # type: ignore[arg-type]
        ris_theta=float(normalized.ris_theta),
        ris_j_fit=j_fit,  # type: ignore[arg-type]
        ris_k_fit=k_fit,  # type: ignore[arg-type]
        ris_aux_chunk_size=int(normalized.ris_aux_chunk_size),
        ris_exclude_hydrogen=normalized.ris_exclude_hydrogen,
        ris_k_cutoff_ev=float(cutoff) if cutoff else None,
        ris_storage=normalized.ris_storage,
        max_memory=float(normalized.max_memory),
        integral_cache=integral_cache,
        direct_tol=float(normalized.direct_tol),
        direct_workers=int(normalized.direct_workers),
        grid_block_size=int(normalized.grid_block_size),
    )


class _ResponseMemoryPlan(NamedTuple):
    max_subspace: int
    batch_size: int
    eri_cache_bytes: int
    grid_block_size: int
    # Existing planner share, including fixed arrays; not a measured peak.
    action_bytes: int = 0
    orbital_grid_cache_bytes: int = 0
    packed_jk_workspace_bytes: int = 0
    native_private_output_bytes: int | None = None
    ri_half_cache_bytes: int = 0


def _response_memory_inputs(molecule, resolved_xc, *, spin_channels=1, ri_batch=None, minimal=False):
    """Count resident arrays and unavoidable complete-grid callback fields.

    Only shapes and metadata are inspected; no array is copied to the host.
    External network activations are not sized here; the runtime reserve
    provides headroom rather than a guarantee for arbitrary model internals.
    """
    import jax

    names = ("ao", "ao_deriv1", "ao_laplacian", "mo_coeff", "mo_occ", "mo_energy",
             "rdm1", "h1e", "overlap_matrix", "fock_matrix", "dipole_integrals",
             "rep_tensor", "eri_pair_matrix", "eri_lr", "df_factors", "df_factors_lr",
             "response_df_factors_j", "response_df_factors_k", "eri_ovov", "eri_ovvo",
             "eri_oovv", "hfx_local", "hfx_fxx", "hfx_nu", "pt2_local",
             "pt2_fock_response", "neural_xc_grid_payload", "direct_basis", "grid_ao")
    arrays = [getattr(molecule, name, None) for name in names]
    grid = getattr(molecule, "grid", None)
    arrays += [getattr(grid, "coords", None), getattr(grid, "weights", None),
               getattr(resolved_xc, "params", None)]
    resident = array_storage_bytes(*jax.tree_util.tree_leaves(arrays))
    weights = getattr(grid, "weights", None)
    ngrids = int(weights.shape[0]) if weights is not None else 0
    dtype = getattr(weights, "dtype", np.dtype(np.float64))
    itemsize = max(8, np.dtype(dtype).itemsize)
    kind = str(getattr(resolved_xc, "response_feature_kind", "LDA")).upper()
    width = {"LDA": 1, "GGA": 4, "MGGA": 5, "MGGA_LAPL": 6}.get(kind, 6)
    from ._semilocal_response import SemilocalResponseFunctional
    from ._unrestricted_semilocal_response import UnrestrictedSemilocalResponseFunctional

    standard_hf = (isinstance(resolved_xc, SemilocalResponseFunctional)
                   or type(resolved_xc) is UnrestrictedSemilocalResponseFunctional)
    standard_hf = minimal or (standard_hf and resolved_xc.xc_spec == "hf")
    global_hvp = False
    if resolved_xc is not None and not standard_hf:
        known_spin_local = type(resolved_xc) is UnrestrictedSemilocalResponseFunctional
        global_hvp = not known_spin_local and any(callable(getattr(resolved_xc, name, None))
            for name in ("grid_response_hvp", "spin_grid_response_hvp", "ao_kernel_action"))
        # Equal-spin restricted kernels can retain both spin and projected
        # Hessians during construction. Unknown HVPs retain complete fields.
        spin_width = 2 * width
        resident += itemsize * ngrids * (
            4 * spin_width if global_hvp else
            2 * width**2 + 2 * spin_width**2 + 4 * spin_width)
    grid_vector = (6 * spin_channels * width * ngrids * itemsize if global_hvp else 0)
    provider = getattr(molecule, "grid_ao", None)
    ao_workspace = 0
    if provider is not None and resolved_xc is not None and not standard_hf:
        from ..integrals.grids.blocks import ao_point_bytes

        ao_workspace = ao_point_bytes(provider, deriv=0 if kind == "LDA" else
                                      2 if kind == "MGGA_LAPL" else 1)
    coefficients = getattr(molecule, "mo_coeff", None)
    device = getattr(coefficients, "device", None)
    if callable(device):
        device = device()
    ri_half_bytes = 0
    streamed_fit = False
    if ri_batch is not None:
        # Reserve the auxiliary tile independently of the Ritz basis and
        # cached orbital fields. A smaller runtime batch can use wider tiles.
        from .lowrank_response import dense_response_layout, packed_response_layout
        from ._ris_stream import StreamedFit

        nocc, vectors = ri_batch
        peak_tile = 0
        seen = set()
        metadata = getattr(molecule, "response_df_metadata", None)
        # A projected K window has its own occupied panel, even when the
        # input AO factors are shared with J.
        split = (minimal and isinstance(metadata, tuple) and len(metadata) == 3
                 and metadata[2] is not None)
        keys = ("response_df_factors_j", "response_df_factors_k")
        if not minimal:
            keys = ("df_factors", "df_factors_lr") + keys
        for key in keys:
            factors = getattr(molecule, key, None)
            if factors is None or (not split and id(factors) in seen):
                continue
            seen.add(id(factors))
            if isinstance(factors, StreamedFit):
                streamed_fit = True
                peak_tile = max(peak_tile, factors.workspace)
                continue
            if getattr(factors, "ndim", 0) == 3 and factors.shape[0]:
                # The original AO table and ordered OO, OV, VO and VV panels
                # may coexist, including for a single full-range metric.
                nmo = coefficients.shape[-1]
                resident += itemsize * factors.shape[0] * nmo**2
                _, scratch = dense_response_layout(
                    factors.shape[0], nmo, nocc, vectors, itemsize)
                peak_tile = max(peak_tile, scratch)
            if getattr(factors, "ndim", 0) == 2 and factors.shape[0]:
                ri_half_bytes += itemsize * factors.shape[0] * coefficients.shape[-2] * nocc
                # Different J and K sources are traversed sequentially.
                _, scratch = packed_response_layout(
                    factors.shape[0], coefficients.shape[-2], nocc, vectors, itemsize)
                peak_tile = max(peak_tile, scratch)
        resident += peak_tile
    orbital_grid_bytes = 0
    # Local restricted kernels can retain budgeted MO fields. Streamed AO
    # production remains block-local; global HVP callbacks retain their own
    # complete fields and are not converted to point-local kernels.
    # A strict GPU direct action has no competing CPU s8 cache.
    direct = getattr(molecule, "direct_basis", None)
    if (spin_channels == 1 and type(resolved_xc) is SemilocalResponseFunctional
            and not standard_hf and coefficients is not None
            and (direct is None or getattr(direct, "integral_device", None) == "gpu")):
        # The scan output can include one padded AO block before trimming.
        points = ngrids if provider is None else ngrids + provider.block_size - 1
        orbital_grid_bytes = itemsize * points * coefficients.shape[-1] * (1 if kind == 'LDA' else 4)
    packed = any(getattr(getattr(molecule, name, None), 'ndim', 0) in (1, 2)
                 and getattr(molecule, name).size for name in ('eri_pair_matrix', 'rep_tensor'))
    return dict(resident_bytes=resident, grid_vector_bytes=grid_vector,
                packed_workspace_bytes=64_000_000 if packed else 0,
                orbital_grid_bytes=orbital_grid_bytes, ri_half_bytes=ri_half_bytes,
                ao_point_bytes=ao_workspace, device=device, streamed_fit=streamed_fit)


_MAX_RESPONSE_BATCH = 32


def _grid_workspace_elements(nao):
    """Block-local AO/MO and projection scratch per point and spin."""
    return 96 * nao + 384


def plan_response_memory(nao, dim, nroots, dtype, max_memory,
                         max_subspace=None, rpa=False, *, direct_basis=None,
                         integral_cache="auto", direct_workers=8, direct_tol=0.,
                         grid_block_size=0, spin_channels=1, resident_bytes=0,
                         grid_vector_bytes=0, ao_point_bytes=0, device=None,
                         orbital_grid_bytes=0, packed_workspace_bytes=0, batch_limit=_MAX_RESPONSE_BATCH,
                         ri_half_bytes=0, streamed_fit=False):
    """Bound primary solver/AO work arrays; max_memory is decimal MB.

    The estimate reserves common AO state, output vectors, QR/Ritz work and
    one microbatch of densities and J/K outputs. It is not an RSS bound on
    XLA compilation, external functional internals or allocator caches.
    """
    validate_memory_mb(max_memory)
    for name, value in (("resident_bytes", resident_bytes),
                        ("grid_vector_bytes", grid_vector_bytes), ("ao_point_bytes", ao_point_bytes),
                        ("orbital_grid_bytes", orbital_grid_bytes),
                        ("packed_workspace_bytes", packed_workspace_bytes), ("ri_half_bytes", ri_half_bytes)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    if (isinstance(direct_tol, bool) or not isinstance(direct_tol, Real)
            or not isfinite(direct_tol) or direct_tol < 0):
        raise ValueError("direct_tol must be finite and nonnegative.")
    if (isinstance(grid_block_size, bool) or not isinstance(grid_block_size, Integral)
            or grid_block_size < 0):
        raise ValueError("grid_block_size must be a nonnegative integer.")
    if (isinstance(spin_channels, bool) or not isinstance(spin_channels, Integral)
            or spin_channels not in (1, 2)):
        raise ValueError("spin_channels must be 1 or 2.")
    if isinstance(batch_limit, bool) or not isinstance(batch_limit, Integral) or batch_limit < 1:
        raise ValueError("batch_limit must be a positive integer.")
    batch_limit = min(_MAX_RESPONSE_BATCH, int(batch_limit))
    if min(nao, dim, nroots) < 1 or nroots > dim:
        raise ValueError("Invalid response dimensions or requested root count.")
    if max_subspace is not None and (isinstance(max_subspace, bool)
            or not isinstance(max_subspace, Integral)):
        raise ValueError("max_subspace must be an integer.")
    # Public eigensolvers promote float32 to float64 when x64 is enabled.
    # Eight bytes is conservative for the supported real response paths.
    itemsize = max(8, np.dtype(dtype).itemsize)
    # The density transpose of native J/K concatenates the J/K cotangents.
    from ..integrals.backends.native.jk import NativeDirectBasis
    native = type(direct_basis) is NativeDirectBasis
    if device is None and native:
        centers = getattr(getattr(direct_basis, "parameters", None), "centers", None)
        device = getattr(centers, "device", None)
        if callable(device):
            device = device()
    budget = workspace_bytes(max_memory, resident_bytes=resident_bytes, device=device)
    fixed = itemsize * (8 * spin_channels * nao**2 + 4 * dim * nroots)
    if isinstance(direct_workers, bool) or not isinstance(direct_workers, Integral) or direct_workers < 1:
        raise ValueError("direct_workers must be a positive integer.")
    native_fixed = 0
    native_private = None
    legacy_native = native
    if native:
        base = _native_direct_workspace_bytes(direct_basis, direct_workers, direct_tol,
                                               private_output_bytes=0)
        if base is not None:
            from ..integrals.backends.native.jk import _private_output_limit
            # A reference's SCF quota is an upper bound, not a reservation
            # against this response's possibly smaller remaining allowance.
            native_private = min(_private_output_limit(direct_basis.private_output_bytes),
                                 max(0, (budget-fixed-3*base)//12))
            workspace = _native_direct_workspace_bytes(direct_basis, direct_workers, direct_tol,
                                                       private_output_bytes=native_private)
            # Primal/JVP/VJP calls can overlap. Each owns one shared optimizer,
            # shell scratch/tables and its admitted private accumulation.
            native_fixed = 3*workspace
            legacy_native = False
    # Keep the old conservative worker estimate for dimension-only providers.
    ao_matrices = 12 + (4*direct_workers if legacy_native else 0)
    per_vector = (itemsize * (ao_matrices * spin_channels * nao**2 + (8 if rpa else 4) * dim)
                  + grid_vector_bytes)
    minimum = min(dim, nroots + (2 if rpa else 3))
    default = max(8 * nroots, 128) if rpa else max(40, 4 * (nroots + 2))
    width = min(dim, default if max_subspace is None else int(max_subspace))
    if width < minimum:
        raise ValueError("max_subspace must retain requested and boundary roots plus expansion slots.")
    def basis_bytes(columns):
        return itemsize * ((10 if rpa else 6) * dim * columns + 8 * columns**2)
    # Reserve the same action share for builder and solver, independently of
    # the requested roots. The remaining budget belongs to the Ritz basis.
    # Block-local AO/MO factors and both sides of the grid projection, with
    # room for the maximum 32-vector batch and its transpose/recomputation.
    grid_point_bytes = (itemsize * spin_channels * _grid_workspace_elements(nao) + ao_point_bytes
                        if grid_block_size else 0)
    share = budget // 2
    if rpa and streamed_fit:
        # The integral panels were charged in resident_bytes. Trade vector
        # batching for room to expand a full block of paired Ritz vectors.
        target = min(width, 2 * (nroots + 2))
        share = min(share, budget - fixed - basis_bytes(target))
    action_budget = max(native_fixed + per_vector + grid_point_bytes, share)
    action_available = action_budget - native_fixed
    # Packed gather scratch is separate from cached MO fields and AO/grid
    # batches. Reserve it once, then plan those consumers from the remainder.
    packed_workspace = min(int(packed_workspace_bytes), action_available // 8)
    action_available -= packed_workspace
    # A known small Davidson batch can leave more than half the action
    # budget free for MO fields. Keep room for its vectors and a grid tile.
    cache_limit = action_available // 2
    if batch_limit < _MAX_RESPONSE_BATCH and not native:
        cache_limit = max(cache_limit, action_available - batch_limit*per_vector - grid_point_bytes)
    orbital_cache = (int(orbital_grid_bytes) if grid_block_size
                     and 0 < orbital_grid_bytes <= cache_limit else 0)
    action_available -= orbital_cache
    cache_bytes = 0
    if integral_cache not in {"auto", "none"}:
        raise ValueError("integral_cache must be 'auto' or 'none'.")
    if native and integral_cache == "auto" and direct_tol == 0:
        # Projected providers can have a much larger primitive AO dimension;
        # CUDA uses a different packed workspace. Unknown targets stay direct;
        # never initialize an unrelated default device to choose cache policy.
        if getattr(device, "platform", None) == "cpu":
            candidate = direct_basis.eri_cache_nbytes
            # Eight workers retain two J/K accumulators. A mixed zero-basis /
            # density JVP can have three live calls: 3*2*8 extra AO matrices.
            cached_vector = (itemsize * (60 * spin_channels * nao**2 + (8 if rpa else 4) * dim)
                             + grid_vector_bytes)
            # Reserve a second packed buffer for zero-basis JVP/recomputation.
            if 2*candidate + cached_vector + grid_point_bytes <= action_available:
                cache_bytes, per_vector = candidate, cached_vector
    action_available -= 2 * cache_bytes
    if not grid_point_bytes:
        batch_size = min(batch_limit, action_available // per_vector)
        grid_width = 0
    else:
        if batch_limit * per_vector + grid_point_bytes <= action_available:
            batch_size = batch_limit
        else:
            grid_share = min(action_available - per_vector,
                             max(grid_point_bytes, action_available // 2))
            batch_size = min(batch_limit, (action_available - grid_share) // per_vector)
        grid_width = min(grid_block_size,
                         (action_available - batch_size * per_vector) // grid_point_bytes)
    required = fixed + action_budget + basis_bytes(minimum)
    if required > budget:
        raise ValueError(f"Response memory budget is {budget} bytes; at least {required} bytes are required.")
    available = budget - fixed - action_budget
    if max_subspace is not None and basis_bytes(width) > available:
        raise ValueError("Requested max_subspace exceeds the response memory budget.")
    while basis_bytes(width) > available:
        width -= 1
    # Do not shrink the requested Ritz space or evict orbital grid fields.
    # Allow a second copy during tiled construction and concatenation.
    keep = (integral_cache == "auto" and not native and
            2*ri_half_bytes <= available - basis_bytes(width))
    half = ri_half_bytes if keep else 0
    return _ResponseMemoryPlan(
        width, batch_size, cache_bytes, grid_width, fixed + action_budget + 2*half, orbital_cache,
        packed_workspace, native_private, half)
