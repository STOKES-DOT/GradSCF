"""Individual direct J/K basis products with complex transition densities."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


@pytest.mark.parametrize("channel", [0, 1], ids=["J", "K"])
@pytest.mark.parametrize("omega", [0., .33], ids=["coulomb", "erf"])
def test_single_channel_complex_basis_products(channel, omega):
    cpu, target = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(cpu):
        top, p = integrals.prepare_basis("H 0 0 0; H .2 -.1 1.4", "3-21g", unit="Bohr")
        plan = integrals.make_plan(top)
        rng = np.random.default_rng(9017)
        shape = (2, top.nao, top.nao)
        d = jnp.asarray(rng.normal(size=shape) + 1j*rng.normal(size=shape))
        # Probe the real and imaginary halves separately and in combination.
        w = jnp.asarray(rng.normal(size=(3, *shape)) + 1j*rng.normal(size=(3, *shape)))
        w = w.at[0].set(w[0].real).at[1].set(1j*w[1].imag)
        x = p.coefficients, p.exponents
        u = jax.tree.map(lambda a: jnp.asarray(rng.normal(scale=.05, size=a.shape)), x)

    def products(params, density, weights, direction, *, route):
        def action(y):
            moving = replace(params, coefficients=y[0], exponents=y[1])
            return plan.get_jk(moving, density, omega=omega, integral_device=route,
                               with_j=channel == 0, with_k=channel == 1)[channel]

        point = params.coefficients, params.exponents
        value, tangent = jax.jvp(action, (point,), (direction,))
        _, pull = jax.vjp(action, point)
        # For real input parameters, use d Re(vdot(w, value)) as the adjoint.
        gradients = jax.vmap(lambda weight: pull(weight.conj())[0])(weights)
        return value, tangent, gradients

    with jax.default_device(cpu):
        def oracle(step):
            c, a = jax.tree.map(lambda y, v: y + step*v, x, u)
            eri = plan.evaluate("eri", replace(p, coefficients=c, exponents=a), omega=omega)
            return jnp.einsum(("pqrs,brs->bpq", "prqs,brs->bpq")[channel], eri, d)

        expected = products(p, d, w, u, route="cpu")
        h = 1.e-4
        fd = (oracle(h) - oracle(-h))/(2*h)
        np.testing.assert_allclose(expected[0], oracle(0.), atol=2.e-10, rtol=2.e-10)
        np.testing.assert_allclose(expected[1], fd, atol=3.e-8, rtol=3.e-7)
        directional = np.asarray(jax.vmap(lambda z: jnp.vdot(z, fd).real)(w))
        assert np.all(np.abs(directional) > 1.e-6)

    with jax.default_device(target):
        args = jax.device_put((p, d, w, u), target)
        lowered = jax.jit(lambda *a: products(*a, route=target.platform)).lower(*args)
        if target.platform == "gpu":
            hlo = lowered.as_text().lower()
            assert "gradscf_libintx_jk_basis_cuda_v1" in hlo and "callback" not in hlo
        actual = lowered.compile()(*args)
        for got, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            assert got.device == target
            np.testing.assert_allclose(got, ref, atol=3.e-9, rtol=3.e-9)
        adjoint = sum(jnp.reshape(g, (len(w), -1)) @ v.ravel()
                      for g, v in zip(jax.tree.leaves(actual[2]), jax.tree.leaves(args[3]), strict=True))
        np.testing.assert_allclose(adjoint, directional, atol=3.e-8, rtol=3.e-7)
