"""Fixed-exponent J/K response through both primitive AO projections."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


@pytest.mark.parametrize("cart", [False, True])
@pytest.mark.parametrize("omega", [0., .33])
def test_projected_contractions_value_jvp_vjp_hvp(cart, omega):
    cpu, device = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(cpu):
        # Two g primitives ensure the high-angular-momentum derivative is live.
        top, params = integrals.prepare_basis("H 0 0 0; Li .6 .3 1", {
            "H": [[0, [1.4, .6, .1], [.5, -.2, .8]], [1, [.41, .7]]],
            "Li": [[2, [.67, .5]], [3, [.57, .6]], [4, [1.3, .3], [.48, .8]]]},
            unit="Bohr", cart=cart)
        plan = integrals.make_plan(top)
        rng = np.random.default_rng(861)
        d, wj, wk = jnp.asarray(rng.normal(scale=.03, size=(3, top.nao, top.nao)))
        tangent = jax.tree.map(lambda x: jnp.asarray(rng.normal(scale=.1, size=x.shape)),
                               params.coefficients)

    def check(p, d, wj, wk, u, *, projected):
        def loss(c):
            moving = replace(p, coefficients=c)
            if projected:
                op = plan.projected_direct(moving, integral_device=device.platform)
                assert all(n == 1 for n in op.primitive_basis.plan.topology.primitive_counts)
                j, k = op.get_jk(d, omega=omega)
            else:
                j, k = plan.get_jk(moving, d, omega=omega, integral_device="cpu")
            return jnp.vdot(wj, j) + jnp.vdot(wk, k), (j, k)

        grad = jax.value_and_grad(loss, has_aux=True)
        if projected:
            return jax.jvp(grad, (p.coefficients,), (u,))
        h = 1.e-4
        def displaced(step):
            return grad(jax.tree.map(lambda x, dx: x + step*dx, p.coefficients, u))
        fd = jax.tree.map(lambda x, y: (x-y)/(2*h), displaced(h), displaced(-h))
        return grad(p.coefficients), fd

    args = params, d, wj, wk, tangent
    with jax.default_device(cpu):
        ref, fd = check(*args, projected=False)
        assert np.linalg.norm(ref[1][-1]) > 1.e-8
    with jax.default_device(device):
        args = jax.device_put(args, device)
        lowered = jax.jit(lambda *xs: check(*xs, projected=True)).lower(*args)
        if device.platform == "gpu":
            text = lowered.as_text().lower()
            assert "gradscf_libintx_jk_cuda_v4" in text and "callback" not in text
        value, derivative = lowered.compile()(*args)
    for actual, expected, tol in ((value, ref, 2.e-9), (derivative, fd, 2.e-7)):
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            assert x.device == device
            np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def test_cartesian_direct_retains_user_coefficients_and_partial_ao_order():
    from gradscf.integrals.basis.cartesian import CartesianAO, CartesianBasis
    from gradscf.integrals.libcint import bind_cartesian

    def run(coef, device):
        alpha = jnp.array([1.4, .6])
        basis = CartesianBasis(aos=(
            CartesianAO(jnp.zeros(3), (0, 1, 0), alpha, coef),
            CartesianAO(jnp.ones(3), (0, 0, 0), alpha, coef),
        ))
        provider = bind_cartesian(basis).direct(integral_device=device)
        j, k = provider.get_jk(jnp.array([[.8, -.2], [.1, .7]]))
        return j.sum() - .2*k.sum()

    cpu, target = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(cpu):
        coef = jnp.array([.52, -.23])
        ref = jax.value_and_grad(lambda c: run(c, "cpu"))(coef)
    with jax.default_device(target):
        arg = jax.device_put(coef, target)
        program = jax.jit(jax.value_and_grad(lambda c: run(c, target.platform))).lower(arg)
        assert "callback" not in program.as_text().lower()
        result = program.compile()(arg)
    for x, y in zip(ref, result):
        np.testing.assert_allclose(x, y, atol=1.e-11, rtol=1.e-11)
