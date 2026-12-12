"""Basis adjoint work selection before native lowering, ordinary Coulomb.

Trace the existing float64/Bohr fixture. A coefficient-only gradient must not
schedule exponent kernels; exponent gradients must retain the normalization
coefficient term as well as the native bare-Gaussian exponent term.
"""
import jax
import jax.numpy as jnp
import pytest

from gradscf.integrals.backends.native.jk import NativeDirectBasis
from test_direct_parameter_ad import changed, point_and_direction, problem


def _primitive_names(graph):
    if hasattr(graph, "jaxpr"):
        yield from _primitive_names(graph.jaxpr)
    elif hasattr(graph, "eqns"):
        for equation in graph.eqns:
            yield equation.primitive.name
            yield from _primitive_names(equation.params)
    elif isinstance(graph, dict):
        for value in graph.values():
            yield from _primitive_names(value)
    elif isinstance(graph, (tuple, list)):
        for value in graph:
            yield from _primitive_names(value)


@pytest.mark.parametrize("field, has_exponent_pull", [
    ("coefficients", False), ("log_exponents", True)])
def test_parameter_gradient_schedules_only_needed_native_adjoints(problem, field, has_exponent_pull):
    plan, parameters, density = problem
    point, _ = point_and_direction(parameters, field)
    weights = (jnp.sin(density), .3*jnp.cos(density))

    def loss(value):
        provider = NativeDirectBasis(plan, changed(parameters, field, value))
        result = provider.get_jk(density, workers=2, screening_threshold=0.)
        return sum(jnp.sum(matrix*weight) for matrix, weight in zip(result, weights))

    names = set(_primitive_names(jax.make_jaxpr(jax.grad(loss))(point)))
    assert "gradscf_direct_jk_coefficient_vjp" in names
    assert ("gradscf_direct_jk_exponent_vjp" in names) == has_exponent_pull


@pytest.mark.parametrize("field", ["centers", "coefficients", "log_exponents"])
def test_stationary_energy_only_linearizes_requested_parameters(problem, field):
    """A saved VJP must not run basis JVPs for inactive parameter leaves."""
    from gradscf.solvers.nonlinear import stationary_value

    plan, parameters, density = problem
    point, direction = point_and_direction(parameters, field)

    def objective(state, provider):
        j, k = provider.get_jk(density, workers=2)
        return state**2 + jnp.vdot(density, j - .5*k)

    def energy(x):
        provider = NativeDirectBasis(plan, changed(parameters, field, x))
        return stationary_value(objective, jnp.asarray(0.), provider)

    def linearize(x):
        return jax.vjp(energy, x)

    names = set(_primitive_names(jax.make_jaxpr(linearize)(point)))
    for parameter in ("coefficient", "exponent"):
        assert f"gradscf_direct_jk_{parameter}_jvp" not in names

    def push(x, tangent):
        return jax.jvp(energy, (x,), (tangent,))[1]

    calls = set(_primitive_names(jax.make_jaxpr(push)(point, direction)))
    assert ("gradscf_direct_jk_coefficient_jvp" in calls) == (field != "centers")
    assert ("gradscf_direct_jk_exponent_jvp" in calls) == (field == "log_exponents")


def test_direct_basis_zero_direction_preserves_transpose_and_live_updates():
    """A numerical zero at execution must not turn a live tangent into a constant."""
    from dataclasses import replace
    from gradscf import integrals

    top, parameters = integrals.prepare_basis(
        "H 0 0 0; H 0 0 1.4", "sto-3g", unit="Bohr")
    plan = integrals.make_plan(top)
    point = parameters.coefficients[0]
    density = jnp.eye(top.nao)

    def objective(coefficients):
        bound = replace(parameters, coefficients=(coefficients, parameters.coefficients[1]))
        j, k = plan.get_jk(bound, density)
        return jnp.vdot(density, j - .5*k)

    @jax.jit
    def push(direction):
        return jax.jvp(objective, (point,), (direction,))[1]

    zero = jnp.zeros_like(point)
    assert push(zero) == 0.
    expected = jax.grad(objective)(point)
    assert jnp.linalg.norm(expected) > 1e-6
    assert jnp.allclose(jax.grad(push)(zero), expected, atol=2e-10, rtol=2e-10)
    assert jnp.allclose(push(expected), jnp.vdot(expected, expected), atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("field", ["coefficients", "log_exponents"])
def test_mixed_zero_basis_direction_retains_its_live_transpose(problem, field):
    plan, parameters, density = problem
    point, direction = point_and_direction(parameters, field)
    coords, displacement = point_and_direction(parameters, "centers")

    def energy(x, r):
        bound = changed(changed(parameters, field, x), "centers", r)
        j, k = plan.get_jk(bound, density, workers=2)
        return jnp.vdot(density, j - .5*k)

    def slope(x):
        return jax.jvp(lambda r: energy(x, r), (coords,), (displacement,))[1]

    push = jax.jit(lambda v: jax.jvp(slope, (point,), (v,))[1])
    zero = jnp.zeros_like(point)
    assert push(zero) == 0.
    expected = jax.grad(slope)(point)
    assert jnp.linalg.norm(expected) > 1.e-8
    assert jnp.allclose(jax.grad(push)(zero), expected, atol=2.e-10, rtol=2.e-10)
    assert jnp.allclose(push(direction), jnp.vdot(direction, expected), atol=2.e-10, rtol=2.e-10)


@pytest.mark.parametrize("field", ["coefficients", "log_exponents"])
def test_basis_gradient_of_grouped_geometry_pullback(problem, field):
    plan, parameters, density = problem
    point, direction = point_and_direction(parameters, field)
    centers, motion = point_and_direction(parameters, "centers")
    weights = jnp.stack((jnp.cos(density), jnp.sin(density)))
    targets = jnp.stack((weights, -.4*weights, jnp.sin(weights)))

    def loss(x):
        p = changed(parameters, field, x)
        def action(r):
            return jnp.stack(plan.get_jk(changed(p, "centers", r), density))
        _, pull = jax.vjp(action, centers)
        return jnp.sum(jax.vmap(pull)(targets)[0] * motion)

    step = 1.e-5
    expected = (loss(point+step*direction) - loss(point-step*direction))/(2*step)
    actual = jnp.vdot(jax.jit(jax.grad(loss))(point), direction)
    assert abs(expected) > 1.e-7
    assert jnp.allclose(actual, expected, atol=2.e-8, rtol=1.e-7)
