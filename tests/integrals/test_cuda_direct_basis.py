"""First derivatives of contracted Coulomb/erf J/K, FP64 and Bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.backends.native.autodiff.libintx_jk import cuda_basis_available
from test_libintx_geometry_gpu import _inputs


@pytest.mark.parametrize("cart", [True, False], ids=["cartesian", "spherical"])
@pytest.mark.parametrize("omega,screened", [(0., False), (.33, True)])
def test_direct_basis_response_through_g(cart, omega, screened):
    cpu, device = jax.devices("cpu")[0], jax.devices()[0]
    if device.platform == "gpu":
        assert cuda_basis_available(), "Rebuild the CUDA plugin for contracted basis products"
    cutoff = (.2 if cart else .05) if screened else 0.
    with jax.default_device(cpu):
        plan, (p, density, _, weights, screen) = _inputs(cart, screened=screened)
        # An exactly zero contraction entry still has a nonzero derivative.
        p = replace(p, coefficients=(p.coefficients[0].at[1, 0].set(0.), *p.coefficients[1:]))
        weights = weights[-1] if screened else weights[0]
        u = jax.tree.map(lambda a: .07*jnp.cos(a), (p.coefficients, p.exponents))

    def action(params, d, s, placement, threshold):
        def evaluate(x):
            changed = replace(params, coefficients=x[0], exponents=x[1])
            return jnp.stack(plan.get_jk(changed, d, omega=omega, screening_threshold=threshold,
                                        screen_density=s, integral_device=placement, workers=2))
        return evaluate

    def products(p, d, w, s, u, placement):
        fn = action(p, d, s, placement, cutoff)
        x = p.coefficients, p.exponents
        primal, slope = jax.jvp(fn, (x,), (u,))
        grad = jax.grad(lambda y: jnp.vdot(w, fn(y)))(x)
        return primal, slope, grad

    inputs = p, density, weights, screen, u
    with jax.default_device(cpu):
        expected = products(*inputs, "cpu")
        x = p.coefficients, p.exponents
        ref = action(p, density, screen, "cpu", cutoff)
        h = 1.e-4
        plus, minus = (ref(jax.tree.map(lambda a, b: a + sign*h*b, x, u)) for sign in (1, -1))
        np.testing.assert_allclose(expected[1], (plus-minus)/(2*h), rtol=3e-7, atol=3e-8)
        if screened:
            full = action(p, density, screen, "cpu", 0.)(x)
            assert np.max(np.abs(expected[0]-full)) > 1.e-6
        else:
            assert abs(float(expected[2][0][0][1, 0])) > 1.e-6
        assert abs(float(expected[2][1][-1][0])) > 1.e-7  # includes the gggg-only target

    with jax.default_device(device):
        args = jax.device_put(inputs, device)
        program = jax.jit(lambda *xs: products(*xs, device.platform)).lower(*args)
        if device.platform == "gpu":
            text = program.as_text().lower()
            assert "gradscf_libintx_jk_basis_cuda_v1" in text and "callback" not in text
        actual = program.compile()(*args)
        for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            assert got.device == device
            np.testing.assert_allclose(got, want, atol=3.e-9, rtol=3.e-9)
        directional = sum(jnp.vdot(g, v) for g, v in zip(
            jax.tree.leaves(actual[2]), jax.tree.leaves(args[-1]), strict=True))
        np.testing.assert_allclose(directional, jnp.vdot(args[2], actual[1]), atol=3.e-9, rtol=3.e-9)
