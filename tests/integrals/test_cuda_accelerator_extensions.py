"""Old v1 plugins keep working when optional CUDA products are absent."""
from types import SimpleNamespace

import pytest

from gradscf.integrals import _native as native
from test_cuda_plugin_loading import plugin


@pytest.mark.parametrize("extended", [False, True])
def test_extended_cuda_capability_discovery(plugin, extended):
    if extended:
        for name in native._OPTIONAL_CUDA_TARGETS.values():
            setattr(plugin, name, object())
    handle = SimpleNamespace()
    native._attach_cuda_plugin(handle)
    for name in native._OPTIONAL_CUDA_TARGETS.values():
        assert hasattr(handle, name) == extended
    assert handle.GradSCFLibintXJKCUDAV4 is plugin.GradSCFLibintXJKCUDAV4
