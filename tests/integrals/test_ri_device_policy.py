"""Hybrid RI routes raw integrals and their derivatives to the CPU."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.molecular.density_fitting import _ri_device
from test_cuda_ri import gpu
from test_ri_geometry import _bind, _case, _point


def test_fixed_ri_host_preparation_and_policy():
    plan, p, a = _case(False)
    assert plan.integral_device == "auto"
    hybrid = integrals.make_auxiliary_plan(plan.orbital, plan.auxiliary, integral_device="cpu")
    assert _ri_device(p.centers.device, hybrid).platform == "cpu"
    packed = hybrid.host_factors(p, a)
    assert isinstance(packed, np.ndarray)
    np.testing.assert_allclose(packed, plan.factors(p, a), atol=2e-10, rtol=2e-10)
    result = hybrid.factors(p, a)
    assert result.device == p.centers.device
    np.testing.assert_allclose(result, packed, atol=2e-10, rtol=2e-10)
    with pytest.raises(ValueError, match="integral_device"):
        replace(plan, integral_device="invalid")
    strict = replace(plan, integral_device="gpu")
    with pytest.raises(NotImplementedError, match="GPU"):
        strict.metric_factor(p, a)
    with jax.default_device(jax.devices("cpu")[0]):
        p, a = jax.device_put((p, a), jax.devices("cpu")[0])
        with pytest.raises(RuntimeError, match="GPU"):
            jax.jit(strict.geometry_factors).lower(p, a)
    with pytest.raises(NotImplementedError, match="GPU"):
        integrals.make_auxiliary_plan(plan.orbital, replace(plan.auxiliary,
            angular_momenta=(5, *plan.auxiliary.angular_momenta[1:])), integral_device="gpu")


def _response(plan, p, a):
    metric = plan.metric_factor(p, a) if plan.integral_device != "gpu" else None
    n = plan.orbital.nao
    left = jnp.sin(jnp.arange(2*n, dtype=jnp.float64)).reshape(n, 2)
    x, u = _point(p, a)
    q = p.exponents, p.coefficients
    direction = jax.tree.map(lambda t: .01*jnp.cos(t), q)

    def basis_loss(v):
        orb = replace(p, exponents=v[0], coefficients=v[1])
        return jnp.sin(plan.factors(orb, a, metric_factor=metric)).sum()

    def geometry_loss(r, c):
        orb, aux = _bind(p, a, r)
        factors = plan.geometry_factors(orb, aux)
        mo = plan.geometry_mo_factors(orb, aux, c, left)
        return jnp.sin(factors).sum() + jnp.cos(mo).sum()

    def program(x, u, c, q, direction):
        proj = lambda v: plan.project_three_center(p, a, v)
        live = (jax.jvp(jax.value_and_grad(geometry_loss, (0, 1)), (x, c), (u, .01*c)),
                jax.jvp(proj, (c,), (.01*c,)), proj(c), plan.evaluate(p, a))
        if metric is None:
            return live
        return live, jax.jvp(basis_loss, (q,), (direction,)), jax.grad(basis_loss)(q)

    args = (x, u, left, q, direction)
    lowered = jax.jit(program).lower(*args)
    return lowered.as_text(), lowered.compile()(*args)


def _compare(device):
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _case(False)
        expected = jax.tree.map(np.asarray, _response(plan, p, a)[1])
        packed = np.asarray(plan.factors(p, a))
    hybrid = replace(plan, integral_device="cpu")
    with jax.default_device(device):
        p, a = jax.device_put((p, a), device)
        if device.platform == "gpu":
            # Identical basis and device must not reuse the auto primitive cache.
            assert "gradscf_libintx_ri" in _response(plan, p, a)[0]
        ir, actual = _response(hybrid, p, a)
        assert "gradscf_libintx_ri" not in ir
        factors = hybrid.factors(p, a)
        assert factors.device == device
        np.testing.assert_allclose(factors, packed, atol=2e-10, rtol=2e-10)
        for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            assert got.device == device
            np.testing.assert_allclose(got, want, atol=3e-9, rtol=3e-9)
        if device.platform == "gpu":
            strict = replace(plan, integral_device="gpu")
            ir, live = _response(strict, p, a)
            assert "gradscf_libintx_ri" in ir and "python" not in ir.lower()
            np.testing.assert_allclose(strict.factors(p, a), packed, atol=3e-9, rtol=3e-9)
            for got, want in zip(jax.tree.leaves(live), jax.tree.leaves(expected[0]), strict=True):
                assert got.device == device
                np.testing.assert_allclose(got, want, atol=3e-9, rtol=3e-9)
            failed = jax.jit(lambda p, a: strict.factors(p, a, lindep=1.e5))(p, a)
            assert jnp.all(jnp.isnan(failed))


def test_host_ri_preserves_first_and_second_products():
    _compare(jax.devices("cpu")[0])


def test_gpu_ri_cpu_integrals_and_live_device_response(gpu):
    _compare(gpu)


def test_slab_cpu_and_gpu_policies_share_responses(gpu):
    from gradscf.integrals.backends.native.autodiff.geometry import evaluate_eri_slab
    from test_native_eri_slabs import GENERAL, _problem

    with jax.default_device(jax.devices("cpu")[0]):
        _, coords, shape, _, _, (atm, bas, env) = _problem()
        bounds = jnp.asarray(GENERAL, dtype=jnp.int32)

    def response(route, env, x, b):
        def loss(r):
            values = evaluate_eri_slab(atm, bas, env, r, b, shape, integral_device=route)
            return jnp.vdot(values, values)
        return jax.jvp(jax.value_and_grad(loss), (x,), (.01*jnp.sin(x),))

    with jax.default_device(gpu):
        args = jax.device_put((env, coords, bounds), gpu)
        run = jax.jit(response, static_argnums=0)
        host, strict = (run.lower(route, *args) for route in ("cpu", "gpu"))
        target = "gradscf_libintx_slab_cuda_v1"
        assert target not in host.as_text()
        assert target in strict.as_text() and "python" not in strict.as_text().lower()
        expected = host.compile()(*args)
        actual = strict.compile()(*args)
        for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(got, want, atol=3e-9, rtol=3e-9)
        # Unsupported range separation must not silently dispatch to libcint.
        value, _ = run("gpu", args[0].at[8].set(.3), *args[1:])[0]
        assert jnp.isnan(value)
