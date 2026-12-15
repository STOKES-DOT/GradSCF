"""Immutable per-calculation placement and RI working-set selection."""
from dataclasses import dataclass
from typing import Literal

from .._memory import DEFAULT_MAX_MEMORY_MB, validate_memory_mb


@dataclass(frozen=True)
class ExecutionPlan:
    """Molecular placement controls. Both budgets use decimal MB.

    Legacy gpu prefers device kernels. With strict_gpu, the molecular SCF
    integral path must be available on CUDA, including its requested layout.
    Hybrid keeps Gaussian integral evaluation on the CPU and SCF on the GPU.
    """
    mode: Literal["auto", "cpu", "gpu", "hybrid"] = "auto"
    max_memory: float = DEFAULT_MAX_MEMORY_MB
    max_gpu_memory: float | None = None
    integral_storage: Literal["auto", "device", "packed", "host"] = "auto"
    strict_gpu: bool = False

    def __post_init__(self):
        if self.mode not in ("auto", "cpu", "gpu", "hybrid"):
            raise ValueError(f"Unknown execution_device {self.mode!r}")
        if self.integral_storage not in ("auto", "device", "packed", "host"):
            raise ValueError(f"Unknown integral_storage {self.integral_storage!r}")
        if self.integral_storage == "host" and self.mode != "hybrid":
            raise ValueError("Host-resident RI requires execution_device='hybrid'")
        if not isinstance(self.strict_gpu, bool):
            raise TypeError("strict_gpu must be a bool")
        if self.strict_gpu and self.mode != "gpu":
            raise ValueError("strict_gpu requires execution_device='gpu'")
        validate_memory_mb(self.max_memory)
        if self.max_gpu_memory is not None:
            validate_memory_mb(self.max_gpu_memory, name="max_gpu_memory")
            if self.compute_device != "gpu":
                raise ValueError("max_gpu_memory requires an explicit GPU or hybrid calculation")

    @property
    def compute_device(self):
        return "gpu" if self.mode == "hybrid" else self.mode

    @property
    def integral_device(self):
        if self.strict_gpu:
            return "gpu"
        return "cpu" if self.mode in ("hybrid", "cpu") else "auto"

    @property
    def compute_memory(self):
        return self.max_memory if self.max_gpu_memory is None else self.max_gpu_memory

    def check_scf(self, config, init_guess):
        explicit = config.jk_backend == "df" and config.auxbasis is not None
        if self.integral_storage != "auto" and not explicit:
            raise ValueError("integral_storage requires an explicit auxiliary basis")
        if not self.strict_gpu:
            return
        from .rsh import rsh_preset

        missing = []
        if config.jk_backend == "full":
            missing.append("full ERI (choose direct or explicit RI)")
        if config.jk_backend == "df" and not explicit:
            missing.append("spectral fitting from full ERI (supply an auxiliary basis)")
        if rsh_preset(config.xc_spec) is not None:
            if explicit and not getattr(config, "only_dfj", False):
                from ..integrals.backends.native.density_fitting import cuda_ri_range_available
                if not cuda_ri_range_available():
                    missing.append("range-separated RI exchange (rebuild the CUDA integral library)")
            elif config.jk_backend == "direct" or getattr(config, "only_dfj", False):
                from ..integrals.backends.native.autodiff.libintx_jk import cuda_range_available
                if not cuda_range_available():
                    missing.append("range-separated exchange (rebuild the CUDA integral library)")
        if isinstance(init_guess, str) and init_guess.lower() == "atom":
            missing.append("atomic UHF guess")
        if missing:
            raise NotImplementedError("Unsupported strict GPU SCF operations: " + ", ".join(missing))

    def ri_costs(self, nao, naux, *, allow_host=True, itemsize=8, spin_channels=1, with_k=True,
                 range_separated=False):
        """Choose between complete, triangular and host-resident whitened RI.

        Account for the largest simultaneous generation or contraction phase.
        A host fit is budgeted separately and cannot be selected for geometry AD.
        """
        from ..integrals.molecular.density_fitting import ri_whitening_workspace_bytes
        from ..integrals.molecular.jk import packed_df_workspace_bytes

        pairs = nao*(nao+1)//2
        packed = 8*naux*pairs
        full = itemsize*naux*nao**2
        gpu = self.compute_device == "gpu"
        if self.mode == "hybrid" and allow_host:
            prepare = 0  # Host metric, raw panels and result are budgeted separately.
        elif gpu:
            prepare = ri_whitening_workspace_bytes(naux, pairs)
        elif range_separated:
            # The metric may lose rank independently in either fit. Allow
            # the host eigenspace fallback and a full-width raw panel.
            prepare = max(8*5*naux**2 + packed, 8*3*naux**2 + 3*packed)
        else:
            prepare = 16*naux**2 + 2*packed
        tile = packed_df_workspace_bytes(nao, naux, itemsize=itemsize, with_k=with_k)
        # The CUDA exchange branch can have both a projection and a layout
        # conversion live. Pure RI-J only needs one pair of auxiliary vectors.
        scratch = (spin_channels + int(gpu))*full if with_k else 2*naux*itemsize
        # Retain the Coulomb table while fitting the independent LR metric.
        # JAX may schedule both exchange contractions concurrently.
        count = 2 if range_separated else 1
        costs = {"device": max(prepare + (count-1)*full, packed + count*full,
                               count*(full + scratch)),
                 "packed": max(prepare + (count-1)*packed,
                               count*(packed + (spin_channels if with_k else 1)*tile))}
        if self.mode == "hybrid" and allow_host:
            host_tile = packed_df_workspace_bytes(nao, naux, itemsize=itemsize, with_k=with_k, host=True)
            costs["host"] = count*(spin_channels if with_k else 1)*host_tile
        if self.integral_storage == "host" and "host" not in costs:
            raise NotImplementedError("Host RI requires fixed factors and a supported spin layout")
        if self.integral_storage == "auto":
            # The grid planner also consumes this order before final layout
            # selection. Reserve just packed storage for pure Coulomb fits.
            if gpu and not with_k and costs["packed"] <= costs["device"]:
                costs = {"packed": costs["packed"], **costs}
            return costs
        return {self.integral_storage: costs[self.integral_storage]}

    def ri_layout(self, nao, naux, available, **options):
        """Choose among feasible layouts after grid, history and J/K scratch.

        Dense exchange usually wins steady-state throughput. When its peak
        leaves less than one further full factor table for XLA work, prefer
        a smaller packed working set. Coulomb-only builds need no expansion.
        """
        costs = self.ri_costs(nao, naux, **options)
        if self.integral_storage == "auto" and self.compute_device == "gpu":
            full = options.get("itemsize", 8)*naux*nao**2
            pressure = costs["device"] + full > available
            if pressure and (
                    costs["packed"] <= available and costs["packed"] <= costs["device"]):
                return "packed", costs["packed"]
        for layout, size in costs.items():
            if size <= available:
                return layout, size
        raise ValueError(f"RI workspace exceeds the remaining budget of {available/1e6:.3f} MB "
                         f"for integral_storage={self.integral_storage!r}")
