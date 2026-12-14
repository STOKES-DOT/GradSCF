"""The direct integral route is immutable, per-provider and shared by AD."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.backends.native.jk import NativeDirectBasis
from test_libintx_geometry_gpu import devices


def _system():
    top, p = integrals.prepare_basis("H 0 0 0; H .1 -.2 1.4", "sto-3g", unit="Bohr", cart=False)
    return NativeDirectBasis(integrals.make_plan(top), p), jnp.array([[.4, .3], [.1, .5]])


def _response(provider, dm):
    def energy(centers, density):
        p = replace(provider.parameters, centers=centers)
        j, k = replace(provider, parameters=p).get_jk(density, screening_threshold=1e-12)
        return jnp.sum(j**2 + .5*k**2)

    r = provider.parameters.centers
    direction = jnp.arange(r.size, dtype=r.dtype).reshape(r.shape) / 10
    return jax.jvp(jax.value_and_grad(energy, (0, 1)), (r, dm), (direction, .03*dm))


def test_integral_device_is_static_and_preserved_by_pytree():
    basis, dm = _system()
    host = replace(basis, integral_device="cpu")
    leaves, tree = jax.tree.flatten(host)
    assert tree != jax.tree.structure(basis)
    assert jax.tree.unflatten(tree, leaves).integral_device == "cpu"
    action = jax.jit(_response)
    for x, y in zip(jax.tree.leaves(action(basis, dm)), jax.tree.leaves(action(host, dm)), strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="integral_device"):
        replace(basis, integral_device="hybrid")
    with pytest.raises(ValueError, match="integral_device"):
        basis.plan.get_jk(basis.parameters, dm, integral_device="invalid")


def test_strict_direct_rejects_legacy_range_and_cpu_lowering(monkeypatch):
    from types import SimpleNamespace
    from gradscf.integrals.backends.native.autodiff import libintx_jk

    legacy = SimpleNamespace(GradSCFLibintXJKCUDAV4=True, GradSCFLibintXSchwarzCUDA=True)
    monkeypatch.setattr(libintx_jk, "register_integrals", lambda: legacy)
    assert not libintx_jk.cuda_range_available()
    with jax.default_device(jax.devices("cpu")[0]):
        basis, dm = _system()
        strict = replace(basis, integral_device="gpu")
        with pytest.raises(NotImplementedError, match="omega"):
            strict.get_jk(dm, omega=.3)
        with pytest.raises(RuntimeError, match="GPU"):
            jax.jit(lambda b, d: b.get_jk(d)).lower(strict, dm)


def test_strict_guard_has_no_host_transfer():
    from gradscf.integrals.backends.native.jk import _zero_basis_tangent

    guard = jax.jit(_zero_basis_tangent(strict=True).bind)
    zero = jnp.zeros(3)
    assert "callback" not in guard.lower(zero).as_text().lower()
    assert guard(zero) == 0.
    assert jnp.isnan(guard(zero.at[0].set(.1)))
    with pytest.raises(NotImplementedError, match="density AD"):
        jax.grad(guard)(zero)


def test_integral_device_cache_compatibility(tmp_path):
    h5py = pytest.importorskip("h5py")
    from gradscf.data.hdf5_cache import _read_direct_basis, _write_direct_basis

    basis, _ = _system()
    with h5py.File(tmp_path / "basis.h5", "w") as f:
        _write_direct_basis(f, replace(basis, integral_device="cpu"))
        assert _read_direct_basis(f, array_backend="jax").integral_device == "cpu"
        del f.attrs["integral_device"]
        assert _read_direct_basis(f, array_backend="jax").integral_device == "auto"


def test_cuda_routes_primal_and_mixed_response_per_provider(devices):
    cpu, gpu = devices
    action = jax.jit(_response)
    with jax.default_device(cpu):
        basis, dm = _system()
        expected = jax.tree.map(np.asarray, action(basis, dm))
    with jax.default_device(gpu):
        basis, dm = jax.device_put((basis, dm), gpu)
        for mode in ("auto", "cpu", "gpu"):
            provider = replace(basis, integral_device=mode)
            lowered = action.lower(provider, dm)
            hlo = lowered.as_text()
            assert ("gradscf_libintx_jk_cuda_v4" in hlo) == (mode != "cpu")
            assert ("callback" in hlo.lower()) == (mode != "gpu")
            actual = lowered.compile()(provider, dm)
            for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
                assert x.devices() == {gpu}
                np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)


def test_legacy_strict_cuda_rejects_basis_ad_and_masks_invalid_density(devices, monkeypatch):
    from gradscf.integrals.backends.native.autodiff import direct_basis
    monkeypatch.setattr(direct_basis, "cuda_basis_available", lambda: False)
    _, gpu = devices
    with jax.default_device(gpu):
        basis, dm = _system()
        strict = replace(basis, integral_device="gpu")
        params = strict.parameters

        def loss(c):
            moving = replace(params, coefficients=c)
            return replace(strict, parameters=moving).get_jk(dm)[0].sum()

        with pytest.raises(NotImplementedError, match="coefficient"):
            jax.jit(jax.grad(loss)).lower(params.coefficients)
        tangent = jax.jit(lambda dc: jax.jvp(loss, (params.coefficients,), (dc,))[1])
        assert float(tangent(jax.tree.map(jnp.zeros_like, params.coefficients))) == 0.
        assert np.isnan(tangent(jax.tree.map(jnp.ones_like, params.coefficients)))
        invalid = jax.jit(strict.get_jk)(dm.at[0, 0].set(jnp.nan))
        assert np.isnan(np.asarray(invalid)).all()


def test_strict_coefficient_guard_is_independent_of_exponent_guard(monkeypatch):
    from gradscf.integrals.backends.native.autodiff import direct_basis
    monkeypatch.setattr(direct_basis, "cuda_basis_available", lambda: False)
    # Transposition must reject the active parameter even before lowering.
    basis, dm = _system()
    strict = replace(basis, integral_device="gpu")
    params = strict.parameters

    def loss(c):
        return replace(strict, parameters=replace(params, coefficients=c)).get_jk(dm)[0].sum()

    with pytest.raises(NotImplementedError, match="coefficient"):
        jax.make_jaxpr(jax.grad(loss))(params.coefficients)
