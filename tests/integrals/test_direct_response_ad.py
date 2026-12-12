"""Zero directions, active basis response and limits of direct J/K derivatives."""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


@pytest.fixture(scope="module")
def system():
    top, parameters = integrals.prepare_basis("H 0 0 0; H 0 0 1.4", "6-31g", cart=False)
    plan = integrals.make_plan(top)
    eri = plan.evaluate("eri", parameters)
    density = jnp.asarray(np.random.default_rng(907).normal(size=(2, top.nao, top.nao)))
    return plan, parameters, eri, density


def test_materialized_zero_basis_tangent_with_jit_vmap_and_density_hvp(system):
    plan, parameters, eri, density = system
    zero = jax.tree.map(jnp.zeros_like, parameters)
    direction = jnp.ones_like(density)

    def apply(d):
        return jax.jvp(lambda p, d: plan.get_jk(p, d),
                       (parameters, d), (zero, direction))[1]

    expected = (jnp.einsum("pqrs,brs->bpq", eri, direction),
                jnp.einsum("prqs,brs->bpq", eri, direction))
    for actual, reference in zip(jax.jit(apply)(density), expected):
        np.testing.assert_allclose(actual, reference, atol=2e-11)
    batched = jax.jit(jax.vmap(apply))(jnp.stack((density, 2 * density)))
    for actual, reference in zip(batched, expected):
        np.testing.assert_allclose(actual, jnp.stack((reference, reference)), atol=2e-11)

    def loss(t, d):
        value, tangent = jax.jvp(lambda p, x: plan.get_jk(p, x),
                                (parameters, d), (zero, direction))
        return sum(jnp.sum((v + t * dv)**2) for v, dv in zip(value, tangent))

    def oracle(t, d):
        x = d + t * direction
        return (jnp.sum(jnp.einsum("pqrs,brs->bpq", eri, x)**2)
                + jnp.sum(jnp.einsum("prqs,brs->bpq", eri, x)**2))

    hvp = lambda f: jax.jvp(jax.grad(lambda d: f(.1, d)), (density,), (direction,))[1]
    np.testing.assert_allclose(jax.jit(hvp, static_argnums=0)(loss), hvp(oracle), atol=2e-10)


def test_jit_exponent_tangent_matches_displaced_direct_integrals(system):
    plan, parameters, _, density = system
    direction = replace(jax.tree.map(jnp.zeros_like, parameters),
                        exponents=jax.tree.map(jnp.ones_like, parameters.exponents))
    operation = jax.jit(lambda p, dp: jax.jvp(
        lambda p: plan.get_jk(p, density), (p,), (dp,))[1])
    observed = operation(parameters, direction)
    step = 1.e-5
    def displaced(t):
        return jnp.stack(plan.get_jk(replace(parameters,
            exponents=tuple(a+t for a in parameters.exponents)), density))

    expected = (displaced(step)-displaced(-step))/(2*step)
    assert np.linalg.norm(expected) > 1.e-6
    np.testing.assert_allclose(jnp.stack(observed), expected, rtol=3.e-7, atol=2.e-8)


def test_coefficient_transpose_matches_directional_difference(system):
    plan, parameters, _, density = system
    loss = lambda coefficients: sum(jnp.sum(x*x) for x in plan.get_jk(
        replace(parameters, coefficients=coefficients), density))
    coefficients = parameters.coefficients
    gradient = jax.jit(jax.grad(loss))(coefficients)
    delta = jax.tree.map(jnp.cos, coefficients)
    step = 1.e-5
    displaced = lambda t: loss(jax.tree.map(lambda x, u: x + t*u, coefficients, delta))
    expected = (displaced(step)-displaced(-step))/(2*step)
    actual = sum(jnp.vdot(g, u) for g, u in zip(gradient, delta))
    assert abs(expected) > 1.e-6
    np.testing.assert_allclose(actual, expected, rtol=3.e-7, atol=2.e-8)


def test_second_order_basis_variation_is_not_hidden_by_zero_first_tangent(system):
    plan, parameters, _, density = system

    def value(t):
        changed = replace(parameters, exponents=tuple(
            value+t*t*jnp.ones_like(value) for value in parameters.exponents))
        return sum(jnp.sum(x*x) for x in plan.get_jk(changed, density))

    # At t=0 the chain rule only needs the first basis derivative.
    curvature = jax.jit(jax.jacfwd(jax.jacfwd(value)))
    step = 1.e-3
    expected = 2*(value(step)-value(0.))/step**2
    assert abs(expected) > 1.e-6
    np.testing.assert_allclose(curvature(0.), expected, rtol=2.e-5, atol=2.e-7)
    # A nonzero first tangent would require a genuine basis Hessian.
    with pytest.raises((NotImplementedError, RuntimeError, ValueError), match="basis second derivatives"):
        jax.block_until_ready(curvature(.1))
