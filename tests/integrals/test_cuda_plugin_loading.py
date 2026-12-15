"""Package discovery and ABI checks without CUDA hardware or a global FFI registry."""
import ctypes
from functools import lru_cache
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import pytest

from gradscf.integrals import _native as native


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    package = SimpleNamespace(__version__="1.0.0", __file__=str(tmp_path / "__init__.py"))
    symbols = {name: object() for name in native._CUDA_SYMBOLS}
    library = SimpleNamespace(GradSCFCudaPluginABI=Mock(return_value=1), **symbols)
    monkeypatch.setattr(jax, "config", SimpleNamespace(jax_platforms=None))
    monkeypatch.setattr(native, "import_module", Mock(return_value=package))
    monkeypatch.setattr(metadata, "version", Mock(return_value="1.0.0"))
    monkeypatch.setattr(native, "ctypes", SimpleNamespace(
        CDLL=Mock(return_value=library), RTLD_LOCAL=ctypes.RTLD_LOCAL, c_int=ctypes.c_int))
    return library


def test_optional_range_ri_capability_is_distinct_from_range_jk(plugin):
    legacy = SimpleNamespace()
    native._attach_cuda_plugin(legacy)
    assert hasattr(legacy, "GradSCFLibintXJKRangeCUDA")
    assert not hasattr(legacy, "GradSCFLibintXRIRangeCUDA")
    plugin.GradSCFLibintXRIRangeCUDA = object()
    current = SimpleNamespace()
    native._attach_cuda_plugin(current)
    assert current.GradSCFLibintXRIRangeCUDA is plugin.GradSCFLibintXRIRangeCUDA


def test_no_plugin_needs_no_cuda_or_distribution_lookup(plugin):
    native.import_module.side_effect = ModuleNotFoundError(name="gradscf_cuda")
    cpu = SimpleNamespace()
    native._attach_cuda_plugin(cpu)
    native.ctypes.CDLL.assert_not_called()
    metadata.version.assert_not_called()
    assert not hasattr(cpu, "GradSCFLibintXJKCUDAV4")
    native.import_module.side_effect = ModuleNotFoundError("missing internal dependency", name="other")
    with pytest.raises(RuntimeError, match="missing internal dependency"):
        native._attach_cuda_plugin(cpu)


def test_forced_cpu_and_combined_build_bypass_plugin(plugin):
    combined = SimpleNamespace(GradSCFLibintXJKCUDAV4=object())
    native._attach_cuda_plugin(combined)
    jax.config.jax_platforms = "cpu"
    native._attach_cuda_plugin(SimpleNamespace())
    native.import_module.assert_not_called()
    native.ctypes.CDLL.assert_not_called()


def test_plugin_version_checked_before_opening_binary(plugin):
    metadata.version.return_value = "1.0.1"
    with pytest.raises(RuntimeError, match=r"gradscf-cuda 1\.0\.0.*gradscf 1\.0\.1"):
        native._attach_cuda_plugin(SimpleNamespace())
    metadata.version.side_effect = metadata.PackageNotFoundError("gradscf")
    with pytest.raises(RuntimeError, match="Install gradscf"):
        native._attach_cuda_plugin(SimpleNamespace())
    native.ctypes.CDLL.assert_not_called()


def test_unloadable_plugin_identifies_library_and_runtime(plugin):
    native.ctypes.CDLL.side_effect = OSError("missing libcudart.so.12")
    with pytest.raises(RuntimeError, match=r"libgradscf_cuda\.so.*JAX_PLATFORMS=cpu.*libcudart"):
        native._attach_cuda_plugin(SimpleNamespace())


@pytest.mark.parametrize("symbol", ["GradSCFCudaPluginABI", *native._CUDA_SYMBOLS])
def test_incomplete_plugin_publishes_no_symbols(plugin, symbol):
    delattr(plugin, symbol)
    cpu = SimpleNamespace()
    with pytest.raises(RuntimeError, match=symbol):
        native._attach_cuda_plugin(cpu)
    assert not vars(cpu)


def test_incompatible_abi_is_rejected(plugin):
    plugin.GradSCFCudaPluginABI.return_value = 2
    with pytest.raises(RuntimeError, match="ABI 2.*ABI 1"):
        native._attach_cuda_plugin(SimpleNamespace())


@pytest.mark.parametrize("grid_first", [False, True])
def test_both_registration_orders_share_handles_and_keep_cpu_identity(
        plugin, monkeypatch, tmp_path, grid_first):
    class CPU:
        def __getattr__(self, name):
            if name.startswith("GradSCF") and "CUDA" not in name:
                return name
            raise AttributeError(name)

    path = tmp_path / "libgradscf_integrals.so"
    path.touch()
    cpu = CPU()
    cpu._name = str(path)
    monkeypatch.setattr(native, "_library_path", lambda: path)
    native.ctypes.CDLL.side_effect = [cpu, plugin]
    # Keep mocked handles and target registrations out of the process caches.
    monkeypatch.setattr(native, "_load_library", lru_cache(maxsize=1)(native._load_library.__wrapped__))
    registered = {}

    def register(target, ptr, *, platform, api_version):
        assert api_version == 1 and target not in registered
        registered[target] = (ptr, platform)

    monkeypatch.setattr(jax.ffi, "pycapsule", lambda function: function)
    monkeypatch.setattr(jax.ffi, "register_ffi_target", register)
    if grid_first:
        assert native.register_ao_grid.__wrapped__() == ("cpu", "cuda")
    handle = native.register_integrals.__wrapped__()
    if not grid_first:
        assert native.register_ao_grid.__wrapped__() == ("cpu", "cuda")
    assert native.register_becke_grid.__wrapped__() == ("cpu", "cuda")
    assert handle is cpu and handle._name == str(path) and handle._cuda_plugin is plugin
    assert handle.GradSCFLibintXJKRangeCUDA is plugin.GradSCFLibintXJKRangeCUDA
    assert registered["gradscf_integrals_cpu_v1"] == ("GradSCFIntegrals", "cpu")
    assert registered["gradscf_ao_grid_cuda_v1"] == (plugin.GradSCFAOGridCUDA, "CUDA")
    assert registered["gradscf_becke_grid_cuda_v1"] == (plugin.GradSCFBeckeGridCUDA, "CUDA")
    for target, symbol in native._CUDA_TARGETS.items():
        assert registered[target] == (getattr(plugin, symbol), "CUDA")
    native.import_module.assert_called_once_with("gradscf_cuda")
    native.ctypes.CDLL.assert_called_with(str(tmp_path / "libgradscf_cuda.so"), mode=ctypes.RTLD_LOCAL)
