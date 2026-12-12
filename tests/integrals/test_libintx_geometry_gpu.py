"""CUDA geometry products against independent CPU libcint ERIs, FP64 and bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals._native import register_integrals


_TARGET = "gradscf_libintx_jk_geometry_cuda_v1"


@pytest.fixture(scope="module")
def devices():
    try:
        gpus = jax.devices("gpu")
    except RuntimeError as error:
        message = str(error)
        if ("Unknown backend" in message and "gpu" in message) or "No visible GPU devices" in message:
            pytest.skip("No CUDA device visible to JAX")
        raise
    if not gpus or "rocm" in gpus[0].client.platform_version.lower():
        pytest.skip("No CUDA device visible to JAX")
    if not hasattr(register_integrals(), "GradSCFLibintXJKGeometryCUDA"):
        pytest.skip("Native library was built without LibintX geometry")
    assert jax.config.x64_enabled
    return jax.devices("cpu")[0], gpus[0]


def _inputs(cart):
    # Two distinct g centers require Boys orders 17 and 18 for geometry AD.
    # Include multiple contractions and unequal primitive counts on the s shell.
    top, params = integrals.prepare_basis(
        "H 0 0 0; Li .47 -.26 1.35",
        {"H": [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]],
               [2, [.66, 1.]], [4, [.58, 1.]]],
         "Li": [[3, [.62, 1.]], [4, [.81, 1.]]]},
        unit="Bohr", cart=cart)
    rng = np.random.default_rng(813734)
    direction = jnp.asarray([[.07, -.03, .02], [-.11, .12, .05]])
    density = rng.normal(scale=.15, size=(2, top.nao, top.nao))
    weights = rng.normal(scale=.2, size=(3, 2, *density.shape))

    # The last target has support only on (g_A g_B | g_A g_B) for J and
    # (g_A g_A | g_B g_B) for K. An omitted high-angular block must fail.
    ng = 15 if cart else 9
    start = 2 + 3 + (6 if cart else 5)
    ga, gb = slice(start, start + ng), slice(-ng, None)
    density[1] = 0.
    density[1, ga, gb] = rng.normal(scale=.15, size=(ng, ng))
    weights[-1] = 0.
    weights[-1, :, 1, ga, gb] = rng.normal(scale=.2, size=(2, ng, ng))
    return integrals.make_plan(top), (params, jnp.asarray(density), direction, jnp.asarray(weights))


def _functions(plan, with_j, with_k, *, dense):
    def action(params, density, coords):
        moving = replace(params, nuclear_coords=coords, centers=coords[jnp.array([0, 0, 0, 0, 1, 1])])
        if not dense:
            return jnp.stack(plan.get_jk(moving, density, with_j=with_j, with_k=with_k,
                                         screening_threshold=0., workers=2))
        eri = plan.evaluate("eri", moving)
        zero = jnp.zeros_like(density)
        return jnp.stack((jnp.einsum("pqrs,brs->bpq", eri, density) if with_j else zero,
                          jnp.einsum("prqs,brs->bpq", eri, density) if with_k else zero))

    def product(params, density, coords, fixed):
        if fixed is None:
            return action(params, density, coords)
        return jax.jvp(lambda r: action(params, density, r), (coords,), (fixed,))[1]

    def jvp(params, density, direction, fixed=None):
        return jax.jvp(lambda r: product(params, density, r, fixed),
                       (params.nuclear_coords,), (direction,))[1]

    def vjp(params, density, weights, fixed=None):
        _, pull = jax.vjp(lambda r: product(params, density, r, fixed), params.nuclear_coords)
        return jax.vmap(pull)(weights)[0]

    return jax.jit(jvp), jax.jit(vjp)


@pytest.mark.parametrize("cart", [True, False], ids=["cartesian", "spherical"])
@pytest.mark.parametrize("with_j,with_k,order", [
    (True, False, 1), (False, True, 1), (True, True, 1), (True, True, 2)
], ids=["J", "K", "JK", "JK-order2"])
def test_libintx_jk_geometry_jvp_and_target_vjp(devices, cart, with_j, with_k, order):
    cpu, gpu = devices
    with jax.default_device(cpu):
        plan, inputs = _inputs(cart)
        p, d, u, w = inputs
        # Compare first derivatives with full CPU ERIs. For second derivatives
        # contract CPU libcint directly and check by differencing first products.
        fixed = jnp.asarray([[.09, .11, -.04], [.01, -.12, .13]]) if order == 2 else None
        jvp, vjp = _functions(plan, with_j, with_k, dense=(order == 1))
        expected = jvp(p, d, u, fixed), vjp(p, d, w, fixed)
        assert all(a.devices() == {cpu} for a in expected)
        expected = tuple(map(np.asarray, expected))
        assert np.linalg.norm(expected[1][-1]) > 1e-7
        if order == 2:
            h = 1.e-4
            plus = replace(p, nuclear_coords=p.nuclear_coords + h*fixed)
            minus = replace(p, nuclear_coords=p.nuclear_coords - h*fixed)
            for fn, vec, ref in zip((jvp, vjp), (u, w), expected):
                fd = (fn(plus, d, vec) - fn(minus, d, vec)) / (2*h)
                np.testing.assert_allclose(fd, ref, atol=2e-8, rtol=2e-7)

    with jax.default_device(gpu):
        p, d, u, w, fixed = jax.device_put((*inputs, fixed), gpu)
        jvp, vjp = _functions(plan, with_j, with_k, dense=False)
        observed = []
        for fn, vec in ((jvp, u), (vjp, w)):
            lowered = fn.lower(p, d, vec, fixed)
            # The trailing operands are the fixed geometry direction (empty
            # for first order) and the JVP direction or stacked cotangents.
            calls = [line for line in lowered.as_text().splitlines() if _TARGET in line]
            tangent = f"tensor<{plan.env_size if order == 2 else 0}xf64>"
            payload = f"tensor<{plan.env_size}xf64>" if fn is jvp else f"tensor<{len(w)}x"
            assert any(f"{tangent}, {payload}" in line for line in calls), calls
            value = lowered.compile()(p, d, vec, fixed)
            assert value.devices() == {gpu} and value.dtype == jnp.float64
            observed.append(np.asarray(value))

    for actual, reference in zip(observed, expected):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, reference, atol=3e-9, rtol=3e-9)
    np.testing.assert_allclose(np.einsum("tobij,obij->t", np.asarray(w), observed[0]),
                               np.einsum("tac,ac->t", observed[1], np.asarray(u)),
                               atol=3e-9, rtol=3e-9)
