"""AO-to-MO dispatch follows the integral provider even on a CUDA consumer."""
from dataclasses import replace

import jax
import numpy as np
import pytest

from gradscf import ao2mo
from gradscf.ao2mo import native
from test_early_pairs import _problem


def test_forced_cpu_never_uses_cuda_early_route(monkeypatch):
    with jax.default_device(jax.devices("cpu")[0]):
        basis, cs = _problem(False)
        expected = ao2mo.transform_eri_block(cs, direct_basis=basis)

        def forbidden(device):
            raise AssertionError("CPU-only integrals must not probe for CUDA")

        monkeypatch.setattr(native, "_EARLY_MIN_AO", 0)
        monkeypatch.setattr(native, "_early_cuda", forbidden)
        out = ao2mo.transform_eri_block(cs, direct_basis=replace(basis, integral_device="cpu"))
        np.testing.assert_allclose(out, expected, atol=2.e-11, rtol=2.e-11)
        monkeypatch.setattr(native, "_EARLY_PAIR_LIMIT", 0)
        with pytest.raises(RuntimeError, match="GPU"):
            ao2mo.transform_eri_block(cs, direct_basis=replace(basis, integral_device="gpu"))


@pytest.mark.parametrize("allow_early", [False, True])
def test_native_gpu_and_hybrid_lowerings(allow_early, monkeypatch):
    from gradscf.integrals._native import register_integrals
    if jax.default_backend() != "gpu" or not hasattr(register_integrals(), "GradSCFLibintXSlabCUDA"):
        pytest.skip("CUDA slab extension required")
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    with jax.default_device(cpu):
        basis, cs = _problem(True)
        expected = np.asarray(ao2mo.transform_eri_block(cs, direct_basis=basis))
    monkeypatch.setattr(native, "_EARLY_MIN_AO", 0)
    if not allow_early:
        monkeypatch.setattr(native, "_EARLY_PAIR_LIMIT", 0)
    with jax.default_device(gpu):
        basis, cs = jax.device_put((basis, cs), gpu)
        run = jax.jit(lambda b, c: ao2mo.transform_eri_block(c, direct_basis=b))
        for route in ("cpu", "gpu"):
            b = replace(basis, integral_device=route)
            lowered = run.lower(b, cs)
            ir = lowered.as_text()
            target = "gradscf_libintx_jk_cuda" if allow_early else "gradscf_libintx_slab_cuda"
            assert (target in ir) == (route == "gpu")
            assert ("python" in ir.lower()) == (route == "cpu")
            out = lowered.compile()(b, cs)
            assert out.device == gpu
            np.testing.assert_allclose(out, expected, atol=3.e-10, rtol=3.e-9)
