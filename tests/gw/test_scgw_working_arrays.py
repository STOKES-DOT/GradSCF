"""Matsubara outputs stay complete; factorization workspace is not frequency-batched."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _lu_shapes(tree):
    if hasattr(tree, "jaxpr"):
        yield from _lu_shapes(tree.jaxpr)
    elif hasattr(tree, "eqns"):
        for equation in tree.eqns:
            if equation.primitive.name == "lu":
                yield equation.outvars[0].aval.shape
            yield from _lu_shapes(equation.params)
    elif isinstance(tree, dict):
        for value in tree.values():
            yield from _lu_shapes(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            yield from _lu_shapes(value)


def test_screened_factorizations_are_frequency_bounded_and_differentiable():
    from gradscf.gw.matsubara import _screened
    rng = np.random.default_rng(911)
    pi = jnp.asarray(rng.normal(size=(9, 13, 13))*.01)
    expected = lambda x: jnp.linalg.solve(jnp.eye(13)-x, x)
    actual = jax.jit(_screened)(pi)
    np.testing.assert_allclose(actual, expected(pi), atol=1e-13)
    direction = jnp.ones_like(pi)*.002
    for function in (_screened, lambda x: jax.grad(lambda y: jnp.sum(_screened(y)**2))(x)):
        shapes = set(_lu_shapes(jax.make_jaxpr(function)(pi)))
        assert shapes and all(len(shape) == 2 for shape in shapes), shapes
    np.testing.assert_allclose(jax.jvp(_screened, (pi,), (direction,))[1],
        jax.jvp(expected, (pi,), (direction,))[1], atol=1e-13)
    np.testing.assert_allclose(jax.grad(lambda x: jnp.sum(_screened(x)**2))(pi),
        jax.grad(lambda x: jnp.sum(expected(x)**2))(pi), atol=1e-13)


def test_eager_charge_search_reuses_the_compiled_canonical_solver(monkeypatch):
    from gradscf.gw import scgw, scgw_response
    from gradscf.gw.matsubara import matsubara_grid
    grid = matsubara_grid(nw=8, beta=10.)
    fock = jnp.diag(jnp.array([-.4, .6]))
    sigma = jnp.zeros((16, 2, 2), dtype=jnp.complex128)
    calls, original = [], scgw_response._chemical_potential
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(scgw_response, "_chemical_potential", counted)
    chemical, green, density = scgw._solve_chemical_potential(fock, sigma, -.25, grid, 2., 1e-11)
    np.testing.assert_allclose(chemical, .1, atol=2e-9)
    np.testing.assert_allclose(2*jnp.trace(density), 2., atol=1e-11)
    assert np.isfinite(green).all()
    assert calls == [1], "Eager and implicit scGW should share one canonical charge solver"


def test_canonical_mu_resolves_energy_when_particle_residual_is_already_small():
    """A small charge residual alone does not resolve mu in a cold gap."""
    from gradscf.gw.matsubara import matsubara_grid
    from gradscf.gw.scgw_response import _chemical_potential

    beta = 20.
    grid = matsubara_grid(nw=8, beta=beta)
    fock = jnp.diag(jnp.array([-.5, .7]))
    sigma = jnp.zeros((16, 2, 2), dtype=jnp.complex128)
    occupation = 1 / (1 + np.exp(beta * .6))
    susceptibility = 4 * beta * occupation * (1 - occupation)
    # This guess already passes the 1e-12-electron gate, while its energy
    # error is about 8e-10 Ha. At N=2 the exact mu is the level midpoint.
    guess = .1 + .4e-12 / susceptibility

    chemical, valid = _chemical_potential(fock, sigma, guess, grid, 2., 1e-12)
    assert bool(valid)
    np.testing.assert_allclose(chemical, .1, atol=2e-11, rtol=0)

    direction = jnp.diag(jnp.array([.3, -.2]))
    for step in (3e-4, 1e-4):
        plus, plus_valid = _chemical_potential(fock + step * direction, sigma, guess, grid, 2., 1e-12)
        minus, minus_valid = _chemical_potential(fock - step * direction, sigma, guess, grid, 2., 1e-12)
        assert bool(plus_valid) and bool(minus_valid)
        finite = (plus - minus) / (2 * step)
        np.testing.assert_allclose(finite, .05, atol=3e-7, rtol=0)


@pytest.mark.parametrize("ntime", (9, 10))
def test_folded_bubble_matches_full_time_values_and_derivatives(ntime):
    from gradscf.gw.matsubara import _bubble_difference_inu, matsubara_grid

    rng = np.random.default_rng(418)
    grid = matsubara_grid(nw=5, beta=11.)
    cosine = jnp.cos(grid.boson[:, None] * grid.tau[:ntime])
    # No symmetry assumptions on the input blocks are needed for the trace identity.
    green = jnp.asarray(rng.normal(size=(ntime, 4, 4)) * .1)
    gref = jnp.asarray(rng.normal(size=(ntime, 4, 4)) * .1)
    b = jnp.asarray(rng.normal(size=(7, 4, 4)) * .04)

    def symmetric(x):
        return .5 * (x + x.swapaxes(-1, -2))

    def reference(g, ref, b):
        def bubble(x):
            return -2 * jnp.einsum("Pij,tjk,Qkl,tli->tPQ", b, x, b, x[::-1])

        return symmetric(jnp.einsum("wt,tPQ->wPQ", cosine, bubble(g) - bubble(ref)))

    def folded(g, ref, b):
        return symmetric(_bubble_difference_inu(g, ref, b, cosine))

    args = (green, gref, b)
    direction = tuple(jnp.asarray(.02 * rng.normal(size=x.shape)) for x in args)
    for result, expected in zip(jax.jvp(folded, args, direction), jax.jvp(reference, args, direction)):
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)

    for response in (lambda grad: grad(*args), lambda grad: jax.jvp(grad, args, direction)[1]):
        def gradient(kernel):
            return jax.grad(lambda *x: jnp.sum(kernel(*x)**2), argnums=(0, 1, 2))

        for result, expected in zip(response(gradient(folded)), response(gradient(reference))):
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)


def test_paired_boson_step_matches_general_step_and_physical_response():
    from dataclasses import replace

    from gradscf.gw.matsubara import (
        _canonical_gw_matsubara_step, dyson_green_and_density, gw_matsubara_step, matsubara_grid,
    )

    rng = np.random.default_rng(633)
    grid = matsubara_grid(nw=4, beta=9.)
    fock = jnp.diag(jnp.array([-.61, .09, .73]))
    mu = jnp.asarray(-.2)
    b = .07 * jnp.asarray(rng.normal(size=(4, 3, 3)))
    b = .5 * (b + b.swapaxes(-1, -2))
    moment = .01 * jnp.eye(3)
    sigma = moment / (1j * grid.fermion[:, None, None])
    green, _ = dyson_green_and_density(fock, sigma, mu, grid)
    leaves = (green, fock, mu, b, moment)
    tangents = tuple(.01 * jnp.ones_like(x) for x in leaves)

    def bind(step):
        return lambda g, f, mu, b, m: step(g, f, mu, b, grid, m)

    paired, general = bind(_canonical_gw_matsubara_step), bind(gw_matsubara_step)
    for result, expected in zip(jax.tree.leaves(jax.jvp(paired, leaves, tangents)),
                                jax.tree.leaves(jax.jvp(general, leaves, tangents))):
        np.testing.assert_allclose(result, expected, rtol=0, atol=3e-13)

    def gradient(step):
        def loss(*args):
            response = step(*args)
            # Nonuniform weights exercise the pullback of both frequency halves.
            screen = response['screened_inu']
            weights = jnp.arange(screen.shape[0], dtype=screen.dtype)
            return jnp.sum(weights[:, None, None] * screen**2) + response['correlation_energy']

        return jax.grad(loss, argnums=(0, 1, 2, 3, 4))

    for result, expected in zip(jax.tree.leaves(jax.jvp(gradient(paired), leaves, tangents)),
                                jax.tree.leaves(jax.jvp(gradient(general), leaves, tangents))):
        np.testing.assert_allclose(result, expected, rtol=0, atol=3e-13)

    def distinct_endpoint(freq):
        varied = replace(grid, boson=grid.boson.at[0].set(freq))
        return gw_matsubara_step(green, fock, mu, b, varied, moment)['screened_inu'][0]

    # The public kernel still differentiates a user-specified node independently.
    freq = grid.boson[0]
    tangent = jax.jvp(distinct_endpoint, (freq,), (jnp.ones_like(freq),))[1]
    step = 1e-5
    finite = (distinct_endpoint(freq + step) - distinct_endpoint(freq - step)) / (2 * step)
    assert np.max(np.abs(tangent)) > 1e-5
    np.testing.assert_allclose(tangent, finite, rtol=1e-7, atol=1e-11)
