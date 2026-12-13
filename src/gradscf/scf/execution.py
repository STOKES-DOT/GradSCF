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
            from ..integrals.backends.native.autodiff.libintx_jk import cuda_range_available
            if not cuda_range_available():
                missing.append("range-separated exchange (rebuild the CUDA integral library)")
        if isinstance(init_guess, str) and init_guess.lower() == "atom":
            missing.append("atomic UHF guess")
        if missing:
            raise NotImplementedError("Unsupported strict GPU SCF operations: " + ", ".join(missing))

    def ri_costs(self, nao, naux, *, allow_host=True, itemsize=8, spin_channels=1):
        """Choose between complete, triangular and host-resident whitened RI.

        Account for the largest simultaneous generation or contraction phase.
        A host fit is budgeted separately and cannot be selected for geometry AD.
        """
        from ..integrals.molecular.jk import packed_df_workspace_bytes

        packed = 8*naux*nao*(nao+1)//2
        full = itemsize*naux*nao**2
        prepare = 0 if self.mode == "hybrid" and allow_host else 16*naux**2 + 2*packed
        tile = spin_channels*packed_df_workspace_bytes(nao, naux, itemsize=itemsize)
        costs = {"device": max(prepare, packed + full, (1+spin_channels)*full),
                 "packed": max(prepare, packed + tile)}
        if self.mode == "hybrid" and allow_host:
            costs["host"] = tile
        if self.integral_storage == "host" and "host" not in costs:
            raise NotImplementedError("Host RI requires fixed factors and a supported spin layout")
        if self.integral_storage == "auto":
            return costs
        return {self.integral_storage: costs[self.integral_storage]}

    def ri_layout(self, nao, naux, available, **options):
        """Select the first option that fits after grid, history and J/K scratch."""
        for layout, size in self.ri_costs(nao, naux, **options).items():
            if size <= available:
                return layout, size
        raise ValueError(f"RI workspace exceeds the remaining budget of {available/1e6:.3f} MB "
                         f"for integral_storage={self.integral_storage!r}")
