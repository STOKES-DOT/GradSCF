"""Private native library loading; public access is through integrals backends."""

from functools import lru_cache
import ctypes
from importlib import import_module
from pathlib import Path
import sys


_CUDA_ABI = 1
_CUDA_TARGETS = {
    "gradscf_libintx_jk_cuda_v4": "GradSCFLibintXJKCUDAV4",
    "gradscf_libintx_schwarz_cuda_v1": "GradSCFLibintXSchwarzCUDA",
    "gradscf_libintx_ri_cuda_v1": "GradSCFLibintXRICUDA",
    "gradscf_libintx_ri_geometry_cuda_v1": "GradSCFLibintXRIGeometryCUDA",
    "gradscf_libintx_ri_project_geometry_cuda_v1": "GradSCFLibintXRIProjectGeometryCUDA",
    "gradscf_libintx_ri_project_cuda_v1": "GradSCFLibintXRIProjectCUDA",
    "gradscf_libintx_slab_cuda_v1": "GradSCFLibintXSlabCUDA",
}
# Keep v1 plugins built before these optional products usable.
_OPTIONAL_CUDA_TARGETS = {
    "gradscf_libintx_jk_rsh_cuda_v1": "GradSCFLibintXJKRSHCUDA",
    "gradscf_libintx_jk_basis_cuda_v1": "GradSCFLibintXJKBasisCUDA",
    "gradscf_ri_exchange_cuda_v1": "GradSCFRIExchangeCUDA",
}
_CUDA_SYMBOLS = (*_CUDA_TARGETS.values(), "GradSCFLibintXJKRangeCUDA",
                 "GradSCFAOGridCUDA", "GradSCFBeckeGridCUDA")


def _attach_cuda_plugin(handle):
    """Expose only validated plugin targets on the existing CPU library handle."""
    import jax

    # Explicit CPU processes and legacy combined builds need no plugin lookup.
    if jax.config.jax_platforms == "cpu" or hasattr(handle, "GradSCFLibintXJKCUDAV4"):
        return
    try:
        package = import_module("gradscf_cuda")
    except ModuleNotFoundError as exc:
        if exc.name == "gradscf_cuda":
            return
        raise RuntimeError(f"Cannot import gradscf-cuda: {exc}") from exc

    from importlib import metadata

    try:
        version = metadata.version("gradscf")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Install gradscf alongside gradscf-cuda to verify matching versions.") from exc
    plugin_version = getattr(package, "__version__", None)
    if plugin_version != version:
        raise RuntimeError(f"gradscf-cuda {plugin_version} requires the matching gradscf version, "
                           f"but gradscf {version} is installed. Reinstall matching versions.")

    library = Path(package.__file__).with_name("libgradscf_cuda.so")
    try:
        plugin = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
    except OSError as exc:
        raise RuntimeError(f"Cannot load gradscf-cuda library {library}. Check the CUDA runtime "
                           f"and plugin installation. Use JAX_PLATFORMS=cpu for CPU only. {exc}") from exc
    abi = getattr(plugin, "GradSCFCudaPluginABI", None)
    if abi is None:
        raise RuntimeError(f"Missing GradSCFCudaPluginABI in {library}. Rebuild gradscf-cuda.")
    abi.argtypes, abi.restype = [], ctypes.c_int
    actual = abi()
    if actual != _CUDA_ABI:
        raise RuntimeError(f"gradscf-cuda ABI {actual} does not match required ABI {_CUDA_ABI}. "
                           "Rebuild gradscf-cuda.")
    missing = [name for name in _CUDA_SYMBOLS if not hasattr(plugin, name)]
    if missing:
        raise RuntimeError(f"Incomplete gradscf-cuda library {library}, missing {', '.join(missing)}.")

    # Keep both handles alive and preserve _name for CPU diagnostics and cache keys.
    handle._cuda_plugin = plugin
    for name in (*_CUDA_SYMBOLS, *_OPTIONAL_CUDA_TARGETS.values(), "GradSCFLibintXRIRangeCUDA",
                 "GradSCFLibintXJKCompactCUDA", "GradSCFLibintXJKLargeCUDA"):
        if hasattr(plugin, name):
            setattr(handle, name, getattr(plugin, name))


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
    handle = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
    _attach_cuda_plugin(handle)
    return handle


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
    """Register the CPU library and any compatible GradSCF CUDA targets."""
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
    for target, symbol in (_CUDA_TARGETS | _OPTIONAL_CUDA_TARGETS).items():
        if hasattr(handle, symbol):
            jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(handle, symbol)),
                                        platform="CUDA", api_version=1)
    for target, symbol in targets.items():
        if not hasattr(handle, symbol):
            raise RuntimeError(f"The libcint library is stale (missing {symbol}); rebuild with "
                               "python -m gradscf.integrals._native.build and restart the process")
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(handle, symbol)),
                                    platform="cpu", api_version=1)
    return handle
