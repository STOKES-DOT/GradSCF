"""Private native library loading; public access is through integrals backends."""

from functools import lru_cache
import ctypes
from pathlib import Path
import sys


def _library_path():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return Path(__file__).parent / "lib" / ("libgradscf_integrals" + suffix)


@lru_cache(maxsize=1)
def _load_library():
    library = _library_path()
    if not library.is_file():
        raise RuntimeError(
            "The GradSCF libcint extension is not built. Run "
            "`python -m gradscf.integrals._native.build` (requires CMake and a C/C++ compiler)."
        )
    return ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)


def _register_grid_targets(target: str, symbol: str) -> tuple[str, ...]:
    import jax

    if not _library_path().is_file():
        return ()
    handle = _load_library()
    available = []
    for platform, suffix in (("cpu", ""), ("CUDA", "CUDA")):
        function = getattr(handle, symbol + suffix, None)
        if function is not None:
            name = platform.lower()
            jax.ffi.register_ffi_target(f"gradscf_{target}_{name}_v1",
                                        jax.ffi.pycapsule(function),
                                        platform=platform, api_version=1)
            available.append(name)
    return tuple(available)


@lru_cache(maxsize=1)
def register_ao_grid() -> tuple[str, ...]:
    """Register the AO evaluators exported by this build, if available."""
    return _register_grid_targets("ao_grid", "GradSCFAOGrid")


@lru_cache(maxsize=1)
def register_becke_grid() -> tuple[str, ...]:
    """Register the Becke partition kernels exported by this build."""
    return _register_grid_targets("becke_grid", "GradSCFBeckeGrid")


@lru_cache(maxsize=1)
def register_integrals():
    """Load only GradSCF's own CPU library and keep its handle alive."""
    import jax

    handle = _load_library()
    targets = {"gradscf_ecp_cpu_v1": "GradSCFECP", "gradscf_integrals_cpu_v1": "GradSCFIntegrals",
               "gradscf_eri_slice_cpu_v1": "GradSCFERISlice",
               "gradscf_eri_slice_geometry_jvp_cpu_v1": "GradSCFERISliceGeometryJVP",
               "gradscf_eri_slice_geometry_vjp_cpu_v1": "GradSCFERISliceGeometryVJP",
               "gradscf_eri_slice_geometry_hessian_jvp_cpu_v1": "GradSCFERISliceGeometryHessianJVP",
               "gradscf_eri_slice_geometry_hessian_vjp_cpu_v1": "GradSCFERISliceGeometryHessianVJP",
               "gradscf_eri_slice_geometry_higher_jvp_cpu_v1": "GradSCFERISliceGeometryHigherJVP",
               "gradscf_eri_slice_geometry_higher_vjp_cpu_v1": "GradSCFERISliceGeometryHigherVJP",
               "gradscf_eri_slab_cpu_v1": "GradSCFERISlab",
               "gradscf_eri_slab_geometry_jvp_cpu_v1": "GradSCFERISlabGeometryJVP",
               "gradscf_eri_slab_geometry_vjp_cpu_v1": "GradSCFERISlabGeometryVJP",
               "gradscf_eri_slab_geometry_hessian_jvp_cpu_v1": "GradSCFERISlabGeometryHessianJVP",
               "gradscf_eri_slab_geometry_hessian_vjp_cpu_v1": "GradSCFERISlabGeometryHessianVJP",
               "gradscf_geometry_jvp_cpu_v1": "GradSCFGeometryJVP",
               "gradscf_geometry_vjp_cpu_v1": "GradSCFGeometryVJP",
               "gradscf_geometry_hessian_jvp_cpu_v1": "GradSCFGeometryHessianJVP",
               "gradscf_geometry_hessian_vjp_cpu_v1": "GradSCFGeometryHessianVJP",
               "gradscf_eri_compact_geometry_jvp_cpu_v1": "GradSCFERICompactGeometryJVP",
               "gradscf_eri_compact_geometry_vjp_cpu_v1": "GradSCFERICompactGeometryVJP",
               "gradscf_eri_compact_geometry_hessian_jvp_cpu_v1": "GradSCFERICompactGeometryHessianJVP",
               "gradscf_eri_compact_geometry_hessian_vjp_cpu_v1": "GradSCFERICompactGeometryHessianVJP",
               "gradscf_geometry_higher_jvp_cpu_v1": "GradSCFGeometryHigherJVP",
               "gradscf_geometry_higher_vjp_cpu_v1": "GradSCFGeometryHigherVJP",
               "gradscf_coefficient_jvp_cpu_v1": "GradSCFCoefficientJVP",
               "gradscf_coefficient_vjp_cpu_v1": "GradSCFCoefficientVJP",
               "gradscf_coefficient_hessian_jvp_cpu_v1": "GradSCFCoefficientHessianJVP",
               "gradscf_coefficient_hessian_vjp_cpu_v1": "GradSCFCoefficientHessianVJP",
               "gradscf_compact_cpu_v1": "GradSCFCompact",
               "gradscf_direct_jk_cpu_v2": "GradSCFDirectJKBudget",
               "gradscf_direct_jk_geometry_jvp_cpu_v1": "GradSCFDirectJKGeometryJVP",
               "gradscf_direct_jk_geometry_vjp_cpu_v1": "GradSCFDirectJKGeometryVJP",
               "gradscf_direct_jk_geometry_vjp_cpu_v2": "GradSCFDirectJKGeometryVJPParallel",
               "gradscf_packed_jk_cpu_v1": "GradSCFPackedJK"}
    targets.update({"gradscf_direct_jk_coefficient_geometry_cpu_v1": "GradSCFDirectJKCoefficientGeometry",
                    "gradscf_direct_jk_exponent_geometry_cpu_v1": "GradSCFDirectJKExponentGeometry"})
    targets.update({"gradscf_direct_jk_coefficient_jvp_cpu_v1": "GradSCFDirectJKCoefficientJVP",
                    "gradscf_direct_jk_coefficient_vjp_cpu_v1": "GradSCFDirectJKCoefficientVJP",
                    "gradscf_direct_jk_exponent_jvp_cpu_v1": "GradSCFDirectJKExponentJVP",
                    "gradscf_direct_jk_exponent_vjp_cpu_v1": "GradSCFDirectJKExponentVJP"})
    targets.update({"gradscf_exponent_jvp_cpu_v1": "GradSCFExponentJVP",
                    "gradscf_exponent_vjp_cpu_v1": "GradSCFExponentVJP"})
    targets.update({"gradscf_eri_coefficient_jvp_cpu_v1": "GradSCFERICoefficientJVP",
                    "gradscf_eri_coefficient_vjp_cpu_v1": "GradSCFERICoefficientVJP",
                    "gradscf_eri_coefficient_hessian_jvp_cpu_v1": "GradSCFERICoefficientHessianJVP",
                    "gradscf_eri_coefficient_hessian_vjp_cpu_v1": "GradSCFERICoefficientHessianVJP",
                    "gradscf_eri_exponent_jvp_cpu_v1": "GradSCFERIExponentJVP",
                    "gradscf_eri_exponent_vjp_cpu_v1": "GradSCFERIExponentVJP"})
    targets.update({"gradscf_eri_slice_coefficient_jvp_cpu_v1": "GradSCFERISliceCoefficientJVP",
                    "gradscf_eri_slice_coefficient_vjp_cpu_v1": "GradSCFERISliceCoefficientVJP",
                    "gradscf_eri_slice_coefficient_hessian_jvp_cpu_v1": "GradSCFERISliceCoefficientHessianJVP",
                    "gradscf_eri_slice_coefficient_hessian_vjp_cpu_v1": "GradSCFERISliceCoefficientHessianVJP",
                    "gradscf_eri_slice_exponent_jvp_cpu_v1": "GradSCFERISliceExponentJVP",
                    "gradscf_eri_slice_exponent_vjp_cpu_v1": "GradSCFERISliceExponentVJP"})
    # The optional operand has a separate ABI. Old libraries still serve the
    # default operator; an explicit reference requires a rebuild at its call.
    if hasattr(handle, "GradSCFRIProjectGeometry"):
        targets["gradscf_ri_project_geometry_cpu_v1"] = "GradSCFRIProjectGeometry"
    if hasattr(handle, "GradSCFRIGeometry"):
        targets["gradscf_ri_geometry_cpu_v1"] = "GradSCFRIGeometry"
    if hasattr(handle, "GradSCFDirectJKScreened"):
        targets["gradscf_direct_jk_screened_cpu_v1"] = "GradSCFDirectJKScreened"
    if hasattr(handle, "GradSCFDirectJKGeometryJVPParallel"):
        targets["gradscf_direct_jk_geometry_jvp_cpu_v2"] = "GradSCFDirectJKGeometryJVPParallel"
    if hasattr(handle, "GradSCFDirectJKGeometryVJPBatch"):
        targets["gradscf_direct_jk_geometry_vjp_batch_cpu_v1"] = "GradSCFDirectJKGeometryVJPBatch"
    for suffix in ("JVP", "VJP"):
        symbol = f"GradSCFDirectJKGeometryScreened{suffix}"
        if hasattr(handle, symbol):
            targets[f"gradscf_direct_jk_geometry_screened_{suffix.lower()}_cpu_v1"] = symbol
    if hasattr(handle, "GradSCFLibintXJKCUDAV4"):
        for target, symbol in (("gradscf_libintx_jk_cuda_v4", handle.GradSCFLibintXJKCUDAV4),
                               ("gradscf_libintx_schwarz_cuda_v1", handle.GradSCFLibintXSchwarzCUDA)):
            jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(symbol), platform="CUDA", api_version=1)
    for target, symbol in (("gradscf_libintx_ri_cuda_v1", "GradSCFLibintXRICUDA"),
                           ("gradscf_libintx_ri_geometry_cuda_v1", "GradSCFLibintXRIGeometryCUDA"),
                           ("gradscf_libintx_ri_project_geometry_cuda_v1", "GradSCFLibintXRIProjectGeometryCUDA"),
                           ("gradscf_libintx_ri_project_cuda_v1", "GradSCFLibintXRIProjectCUDA")):
        if hasattr(handle, symbol):
            jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(handle, symbol)),
                                        platform="CUDA", api_version=1)
    if hasattr(handle, "GradSCFLibintXSlabCUDA"):
        jax.ffi.register_ffi_target("gradscf_libintx_slab_cuda_v1",
                                    jax.ffi.pycapsule(handle.GradSCFLibintXSlabCUDA),
                                    platform="CUDA", api_version=1)
    for target, symbol in targets.items():
        if not hasattr(handle, symbol):
            raise RuntimeError(f"The libcint library is stale (missing {symbol}); rebuild with "
                               "python -m gradscf.integrals._native.build and restart the process")
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(handle, symbol)),
                                    platform="cpu", api_version=1)
    return handle
