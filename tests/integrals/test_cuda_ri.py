"""Packed two-/three-center Coulomb values and fixed-metric RI response, FP64/bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals._native import register_integrals


_ATOM = "H 0 0 0; Li .47 -.26 1.35"
_ORB = {"H": [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]], [2, [.66, 1.]], [4, [.58, 1.]]],
        "Li": [[3, [.62, 1.]], [4, [.81, 1.]]]}
_AUX = {"H": [[0, [1.6, .7, .2], [.39, -.1, .6]], [1, [.98, 1.]], [3, [.8, 1.]], [4, [.88, 1.]]],
        "Li": [[0, [.24, 1.]], [2, [.91, 1.]], [4, [.71, 1.]]]}
_TARGET = "gradscf_libintx_ri_cuda_v1"


def _case(cart):
    top, p = integrals.prepare_basis(_ATOM, _ORB, unit="Bohr", cart=cart)
    aux, a = integrals.prepare_basis(_ATOM, _AUX, unit="Bohr", cart=cart)
    return integrals.make_auxiliary_plan(top, aux), p, a


@pytest.fixture(scope="module")
def gpu():
    try:
        device = jax.devices("gpu")[0]
    except RuntimeError as error:
        if "Unknown backend" in str(error) or "No visible GPU devices" in str(error):
            pytest.skip("No CUDA device visible to JAX")
        raise
    if "rocm" in device.client.platform_version.lower() or not hasattr(register_integrals(), "GradSCFLibintXRICUDA"):
        pytest.skip("Requires the LibintX CUDA RI extension")
    assert jax.config.x64_enabled
    return device


@pytest.mark.parametrize("cart", [True, False])
def test_ri_high_shell_oracle(cart):
    pytest.importorskip("pyscf")
    from pyscf import df, gto

    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _case(cart)
        metric, three = plan.evaluate(p, a)
    mol = gto.M(atom=_ATOM, basis=_ORB, unit="Bohr", cart=cart, verbose=0)
    aux = gto.M(atom=_ATOM, basis=_AUX, unit="Bohr", cart=cart, verbose=0)
    np.testing.assert_allclose(metric, aux.intor("int2c2e"), atol=2e-10, rtol=1e-11)
    np.testing.assert_allclose(three, df.incore.aux_e2(mol, aux, aosym="s2ij").T, atol=2e-10, rtol=1e-11)


@pytest.mark.parametrize("cart", [True, False])
def test_cuda_ri_dynamic_values_and_shell_blocks(gpu, cart):
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _case(cart)
        changed = replace(p, exponents=(1.17*p.exponents[0], *p.exponents[1:]))
        moved = replace(a, centers=a.centers.at[-1, 1].add(.27))
        inputs = [(p, a), (changed, moved)]
        expected = [jax.tree.map(np.asarray, plan.evaluate(*args)) for args in inputs]

    def grouped(p, a):
        blocks = tuple(plan.three_center_blocks(p, a, max_rows=16))
        return *plan.evaluate(p, a), blocks

    with jax.default_device(gpu):
        rows = [jax.device_put(args, gpu) for args in inputs]
        lowered = jax.jit(grouped).lower(*rows[0])
        execute = lowered.compile()
        for args, (metric, three) in zip(rows, expected):
            m, b, blocks = execute(*args)
            assert len(blocks) > 1 and max(len(v) for v in blocks) <= 16
            assert lowered.as_text().count(_TARGET) == 2 + len(blocks)
            for v in (m, b, *blocks):
                assert v.devices() == {gpu} and v.dtype == jnp.float64
            np.testing.assert_allclose(m, metric, atol=3e-10, rtol=3e-10)
            np.testing.assert_allclose(b, three, atol=3e-10, rtol=3e-10)
            np.testing.assert_allclose(jnp.concatenate(blocks), three, atol=3e-10, rtol=3e-10)


@pytest.mark.parametrize("cart", [True, False])
def test_cuda_ri_fixed_metric_orbital_response(gpu, cart):
    def response(p, a):
        def loss(x):
            q = replace(p, exponents=x[0], coefficients=x[1])
            return jnp.sum(jnp.sin(plan.factors(q, a, metric_factor=metric)))
        x = p.exponents, p.coefficients
        u = jax.tree.map(lambda t: .03*jnp.cos(t), x)
        lowered = jax.jit(lambda x, u: (jax.jvp(loss, (x,), (u,)), jax.grad(loss)(x))).lower(x, u)
        if p.centers.device.platform == "gpu":
            calls = [s for s in lowered.as_text().splitlines() if _TARGET in s]
            for order in (1, 2):
                for transpose in (0, 1):
                    assert any(f"derivative = {order}" in s and f"transpose = {transpose}" in s
                               for s in calls)
        return lowered.compile()(x, u)

    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _case(cart)
        metric = plan.metric_factor(p, a)
        expected = jax.tree.map(np.asarray, response(p, a))
    with jax.default_device(gpu):
        p, a = jax.device_put((p, a), gpu)
        observed = response(p, a)
        for got, want in zip(jax.tree.leaves(observed), jax.tree.leaves(expected)):
            assert got.devices() == {gpu}
            np.testing.assert_allclose(got, want, atol=3e-9, rtol=3e-9)
        with pytest.raises(NotImplementedError, match="geometry"):
            jax.grad(lambda c: plan.factors(replace(p, centers=c), a, metric_factor=metric).sum())(p.centers)
