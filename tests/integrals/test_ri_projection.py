"""Unwhitened three-center MO projections and real coefficient products."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.backends.native.density_fitting import cuda_projection_available
from gradscf.integrals.molecular.density_fitting import unpack_factors
from test_cuda_ri import _case, gpu


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "cpu":
        return jax.devices("cpu")[0]
    accelerator = request.getfixturevalue("gpu")
    if not cuda_projection_available():
        pytest.skip("Requires the CUDA RI projection extension")
    return accelerator


def _dense(plan, p, a):
    return np.asarray(unpack_factors(plan.evaluate(p, a)[1], plan.orbital.nao))


@pytest.mark.parametrize("cart", [True, False])
def test_ri_projection_shell_blocks_and_dynamic_inputs(device, cart):
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _case(cart)
        left = jnp.asarray(np.random.default_rng(837).normal(size=(plan.orbital.nao, 3)))
        moved = replace(a, centers=a.centers.at[-1, 0].add(.35))
        changed = replace(p, exponents=(1.13*p.exponents[0], *p.exponents[1:]))
        inputs = [(p, a, left), (changed, moved, left.at[1].set(0.))]
        refs = [np.einsum("Pij,ia->Paj", _dense(plan, q, b), c) for q, b, c in inputs]

    def project(q, b, c):
        blocks = tuple(plan.three_center_blocks(q, b, max_rows=16, left=c))
        assert len(blocks) > 1 and all(0 < v.shape[0] <= 16 for v in blocks)
        return plan.project_three_center(q, b, c), jnp.concatenate(blocks)

    with jax.default_device(device):
        args = jax.device_put(inputs, device)
        lowered = jax.jit(project).lower(*args[0])
        if device.platform == "gpu":
            assert lowered.as_text().count("gradscf_libintx_ri_project_cuda_v1") >= 3
        run = lowered.compile()
        for values, ref in zip(args, refs):
            for result in run(*values):
                assert result.dtype == jnp.float64 and result.devices() == {device}
                np.testing.assert_allclose(result, ref, atol=3e-10, rtol=3e-10)


def _small():
    atom = "H 0 0 0; H .2 -.3 1.4"
    top, p = integrals.prepare_basis(atom, "sto-3g", unit="Bohr", cart=False)
    aux, a = integrals.prepare_basis(atom, "weigend", unit="Bohr", cart=False)
    return integrals.make_auxiliary_plan(top, aux), p, a


@pytest.mark.parametrize("cache_bytes", [0, 64 << 20])
def test_ri_projection_coefficient_jvp_vjp_hvp(device, cache_bytes):
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _small()
        dense = _dense(plan, p, a)
    left = np.array([[.75], [-.4]])
    direction = np.array([[-.21], [.37]])
    y, dy = (np.einsum("Pij,ia->Paj", dense, c) for c in (left, direction))
    grad = np.einsum("Pij,Paj->ia", dense, np.cos(y))
    hvp = np.einsum("Pij,Paj->ia", dense, -np.sin(y)*dy)

    def response(q, b, c, u):
        def loss(x):
            z = plan.project_three_center(q, b, x, ad_cache_bytes=cache_bytes)
            return jnp.sin(z).sum(), z
        op = jax.value_and_grad(loss, has_aux=True)
        ((_, value), g), ((_, tangent), h) = jax.jvp(op, (c,), (u,))
        return value, tangent, g, h

    with jax.default_device(device):
        args = jax.device_put((p, a, left, direction), device)
        lowered = jax.jit(response).lower(*args)
        if device.platform == "gpu" and cache_bytes:
            hlo = lowered.as_text()
            assert hlo.count("gradscf_libintx_ri_cuda_v1") == 1
            assert "gradscf_libintx_ri_project_cuda_v1" not in hlo
        elif device.platform == "gpu":
            calls = [s for s in lowered.as_text().splitlines() if "gradscf_libintx_ri_project_cuda_v1" in s]
            for mode in (0, 1):
                assert any(f"transpose = {mode}" in s for s in calls)
        for result, ref in zip(lowered.compile()(*args), (y, dy, grad, hvp)):
            assert result.devices() == {device}
            np.testing.assert_allclose(result, ref, atol=3e-10, rtol=3e-10)


def test_ri_projection_invalid_inputs_and_fixed_basis():
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _small()
        left = jnp.ones((plan.orbital.nao, 1))
        with pytest.raises(ValueError, match="ad_cache_bytes"):
            plan.project_three_center(p, a, left, ad_cache_bytes=-1)
        for invalid in (left[:, 0], left.T, left[:, :0]):
            with pytest.raises(ValueError, match="shape"):
                plan.project_three_center(p, a, invalid)
        with pytest.raises(NotImplementedError, match="real"):
            plan.project_three_center(p, a, left + 1j)
        with pytest.raises(NotImplementedError, match="fixed basis"):
            jax.grad(lambda r: plan.project_three_center(replace(p, centers=r), a, left).sum())(p.centers)


def test_projection_cache_threshold_and_row_tail():
    from gradscf.integrals.backends.native.density_fitting import _apply_packed

    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _small()
        n = plan.orbital.nao
        left = jnp.ones((n, 1))
        limit = plan.auxiliary.nao * (n*(n+1)//2) * 8
        for budget in (limit-1, limit):
            fn = lambda x: plan.project_three_center(p, a, x, ad_cache_bytes=budget).sum()
            program = str(jax.make_jaxpr(jax.grad(fn))(left))
            assert ("gradscf_ri_project_transpose" in program) == (budget < limit)
            assert ("gradscf_ri_3c" in program) == (budget == limit)

        # 64 rows of 96x96 doubles cross the expansion tile and leave a tail.
        rng = np.random.default_rng(838)
        n = 96
        b = jnp.asarray(.01*rng.normal(size=(64, n*(n+1)//2)))
        c, u = (jnp.asarray(rng.normal(size=(n, 3))) for _ in range(2))
        dense = np.zeros((len(b), n, n))
        i, j = np.tril_indices(n)
        dense[:, i, j] = dense[:, j, i] = np.asarray(b)

        def response(model):
            def loss(x):
                return jnp.sum(jnp.sin(model(x)))
            return jax.jit(lambda x: jax.jvp(jax.value_and_grad(loss), (x,), (u,)))(c)
        got = response(lambda x: _apply_packed(b, x))
        expected = response(lambda x: jnp.einsum("Lij,ia->Laj", dense, x))
        for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(expected)):
            np.testing.assert_allclose(x, y, atol=3e-11, rtol=3e-10)
