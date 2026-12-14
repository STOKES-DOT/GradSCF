"""Device Rinv potentials, independent centers and basis AD, FP64/Bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.backends.native.one_electron import rinv
from gradscf.integrals.basis.cartesian import CartesianAO, CartesianBasis
from gradscf.integrals.libcint import bind_cartesian
from test_device_one_electron import _case


def _resident(fn, args, device):
    with jax.default_device(device):
        args = jax.device_put(args, device)
        lowered = jax.jit(fn).lower(*args)
        hlo = lowered.as_text().lower()
        assert "callback" not in hlo and "gradscf_integrals_cpu" not in hlo
        outputs = lowered.compile()(*args)
        assert all(x.device == device for x in jax.tree.leaves(outputs))
        return outputs


@pytest.mark.parametrize("cart", [True, False])
@pytest.mark.parametrize("zeta", [None, .16])
def test_rinv_independent_geometry_hvp_and_basis_jvp(cart, zeta):
    cpu, target = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(cpu):
        plan, p = _case(cart, False)
        y = jnp.vstack((p.centers, jnp.array([.3, -.2, .1])))
        u = jnp.sin(jnp.arange(y.size)).reshape(y.shape)*.1

    def products(value, p, y, u):
        def loss(y):
            return jnp.sum(jnp.sin(value(replace(p, centers=y[:-1]), y[-1])))

        geometry = jax.jvp(jax.value_and_grad(loss), (y,), (u,))
        basis = (p.coefficients, p.exponents)
        direction = jax.tree.map(lambda x: jnp.cos(x)*.03, basis)
        primal, tangent = jax.jvp(
            lambda c, a: value(replace(p, coefficients=c, exponents=a), y[-1]), basis, direction)
        return geometry, primal, tangent

    def reference(p, origin):
        return plan.evaluate("rinv", p, origin=origin, zeta=zeta, integral_device="cpu")

    def actual(p, origin):
        if target.platform == "gpu":
            return plan.evaluate("rinv", p, origin=origin, zeta=zeta, integral_device="gpu")
        return rinv(plan, p, origin, zeta or 0.)

    with jax.default_device(cpu):
        expected = jax.jit(lambda p, y, u: products(reference, p, y, u))(p, y, u)
    result = _resident(lambda p, y, u: products(actual, p, y, u), (p, y, u), target)
    for got, ref in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(got, ref, atol=2.e-9, rtol=2.e-9)
    gradient = result[0][0][1]
    np.testing.assert_allclose(gradient.sum(0), 0., atol=2.e-11)
    assert np.linalg.norm(gradient[-1]) > 1.e-4


def test_rinv_cartesian_grid_preserves_partial_ao_selection_and_live_weights():
    # The public Cartesian AO coefficients are already weighted.
    cpu, target = jax.devices("cpu")[0], jax.devices()[0]

    def ao(angular):
        return CartesianAO(jnp.array([.1, -.2, .3]), angular,
                           jnp.array([1.2, .34]), jnp.array([-.4, 1.3]))

    with jax.default_device(cpu):
        basis = CartesianBasis((ao((0, 0, 1)), ao((0, 0, 0)), ao((1, 1, 0))))
        points = jnp.arange(15, dtype=jnp.float64).reshape(-1, 3) * .05
        expected = jnp.stack([integrals.rinv_matrix(basis, origin=r, zeta=.4,
                                                     integral_device="cpu") for r in points])

    def compute(points):
        if target.platform == "gpu":
            return integrals.rinv_matrices(basis, points, zeta=.4, grid_chunk_size=2,
                                           integral_device="gpu")
        binding = bind_cartesian(basis)
        return jax.vmap(lambda point: binding._select(
            rinv(binding.plan, binding.parameters, point, .4, weighted=binding._weighted())))(points)

    got = _resident(compute, (points,), target)
    np.testing.assert_allclose(got, expected, atol=1.e-11, rtol=1.e-11)
    # Unchanged callers of the local HFX grid API keep the CPU route.
    with jax.default_device(target):
        x = jax.device_put(points, target)
        lowered = jax.jit(lambda y: integrals.rinv_matrices(
            basis, y, zeta=.4, grid_chunk_size=2)).lower(x)
        assert ("callback" in lowered.as_text().lower()) == (target.platform == "gpu")
        np.testing.assert_allclose(lowered.compile()(x), expected, atol=1.e-11, rtol=1.e-11)


def test_rinv_static_width_and_device_contract():
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p = _case(False, False)
        x = jnp.zeros(3)
        def run(zeta, route="auto"):
            return plan.evaluate("rinv", p, origin=x, zeta=zeta, integral_device=route)
        np.testing.assert_allclose(run(None), run(np.inf), atol=1.e-13)
        np.testing.assert_allclose(run(0.), 0.)
        with pytest.raises(NotImplementedError, match="zeta"):
            jax.jit(run)(.2)
        with pytest.raises(ValueError, match="zeta"):
            run(-.2)
        with pytest.raises(ValueError, match="integral_device"):
            run(.2, "invalid")
        with pytest.raises(NotImplementedError, match="cuda|CUDA"):
            jax.jit(lambda p: plan.evaluate("rinv", p, origin=x, integral_device="gpu")).lower(p)
