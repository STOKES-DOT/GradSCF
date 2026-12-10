"""Exact scGW contractions on bounded auxiliary and orbital panels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("block", [1, 4, 32])
@pytest.mark.parametrize("kernel", ["polarizability", "self_energy"])
def test_tiled_scgw_matches_dense_value_jvp_and_vjp(block, kernel):
    from gradscf.gw._scgw_tiles import correlation_self_energy, polarizability

    rng = np.random.default_rng(521)
    b = jnp.asarray(rng.normal(scale=.15, size=(7, 5, 5)))
    green = jnp.asarray(rng.normal(scale=.2, size=(5, 5)))
    if kernel == "polarizability":
        other = jnp.asarray(rng.normal(scale=.2, size=green.shape))

        def dense(green, other, b):
            return -2 * jnp.einsum("Pij,jk,Qkl,li->PQ", b, green, b, other)

        def tiled(green, other, b):
            return polarizability(green, other, b, auxiliary_block=block)
    else:
        other = jnp.asarray(rng.normal(scale=.2, size=(7, 7)))

        def dense(green, other, b):
            return -jnp.einsum("Pik,kl,PQ,Qlj->ij", b, green, other, b)

        def tiled(green, other, b):
            return correlation_self_energy(green, other, b, orbital_block=block)

    args = (green, other, b)
    direction = tuple(jnp.asarray(rng.normal(scale=.1, size=x.shape)) for x in args)
    compiled = jax.jit(tiled)
    expected_value, expected_jvp = jax.jvp(dense, args, direction)
    value, jvp = jax.jvp(compiled, args, direction)
    np.testing.assert_allclose(value, expected_value, rtol=0, atol=3e-15)
    np.testing.assert_allclose(jvp, expected_jvp, rtol=0, atol=3e-15)

    weight = jnp.asarray(rng.normal(size=value.shape))
    expected_vjp = jax.vjp(dense, *args)[1](weight)
    vjp = jax.vjp(compiled, *args)[1](weight)
    for actual, expected in zip(vjp, expected_vjp):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-15)


def _contraction_shapes(tree):
    if hasattr(tree, "jaxpr"):
        yield from _contraction_shapes(tree.jaxpr)
    elif hasattr(tree, "eqns"):
        for equation in tree.eqns:
            if equation.primitive.name == "dot_general":
                yield equation.outvars[0].aval.shape
            yield from _contraction_shapes(equation.params)
    elif isinstance(tree, dict):
        for value in tree.values():
            yield from _contraction_shapes(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            yield from _contraction_shapes(value)


def test_scgw_tiles_bound_the_forward_contraction_results():
    from gradscf.gw._scgw_tiles import build_jk, correlation_self_energy, polarizability

    q, n, block = 13, 9, 4
    b = jnp.zeros((q, n, n))
    green = jnp.eye(n)
    screened = jnp.eye(q)

    pi_graph = jax.make_jaxpr(
        lambda g, b: polarizability(g, g, b, auxiliary_block=block)
    )(green, b)
    pi_shapes = tuple(_contraction_shapes(pi_graph))
    assert pi_shapes and max(np.prod(shape) for shape in pi_shapes) <= block * n * n

    sigma_graph = jax.make_jaxpr(
        lambda g, w, b: correlation_self_energy(g, w, b, orbital_block=block)
    )(green, screened, b)
    sigma_shapes = tuple(_contraction_shapes(sigma_graph))
    assert sigma_shapes and max(np.prod(shape) for shape in sigma_shapes) <= q * block * n

    jk_graph = jax.make_jaxpr(lambda b, g: build_jk(b, g, auxiliary_block=block))(b, green)
    jk_shapes = tuple(_contraction_shapes(jk_graph))
    assert jk_shapes and max(np.prod(shape) for shape in jk_shapes) <= block * n * n


@pytest.mark.parametrize("block", [0, -1])
def test_scgw_tile_sizes_are_positive(block):
    from gradscf.gw._scgw_tiles import build_jk, correlation_self_energy, polarizability

    b = jnp.ones((2, 2, 2))
    g = jnp.eye(2)
    with pytest.raises(ValueError, match="positive"):
        polarizability(g, g, b, auxiliary_block=block)
    with pytest.raises(ValueError, match="positive"):
        correlation_self_energy(g, g, b, orbital_block=block)
    with pytest.raises(ValueError, match="positive"):
        build_jk(b, g, auxiliary_block=block)


@pytest.mark.parametrize("block", [1, 4, 32])
def test_tiled_static_jk_matches_dense_value_jvp_and_vjp(block):
    from gradscf.gw._scgw_tiles import build_jk
    from gradscf.integrals.molecular.jk import build_jk_from_df

    rng = np.random.default_rng(128)
    b = jnp.asarray(rng.normal(scale=.2, size=(7, 5, 5)))
    density = jnp.asarray(rng.normal(scale=.2, size=(5, 5)))
    args = (b, density)
    direction = tuple(jnp.asarray(rng.normal(scale=.1, size=x.shape)) for x in args)

    compiled = jax.jit(lambda b, density: build_jk(b, density, auxiliary_block=block))
    expected_value, expected_jvp = jax.jvp(build_jk_from_df, args, direction)
    value, jvp = jax.jvp(compiled, args, direction)
    for actual, expected in zip(jax.tree.leaves((value, jvp)),
                                jax.tree.leaves((expected_value, expected_jvp))):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-15)

    weight = tuple(jnp.asarray(rng.normal(size=matrix.shape)) for matrix in value)
    vjp = jax.vjp(compiled, *args)[1](weight)
    expected_vjp = jax.vjp(build_jk_from_df, *args)[1](weight)
    for actual, expected in zip(vjp, expected_vjp):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-15)


@pytest.mark.parametrize("packed", [False, True])
def test_tiled_ao_to_mo_matches_reference_value_and_response(packed):
    from gradscf.gw._scgw_tiles import transform_mo_factors
    from gradscf.gw.g0w0 import _mo_factors

    rng = np.random.default_rng(941)
    b_ao = jnp.asarray(rng.normal(scale=.2, size=(7, 6, 6)))
    coeff = jnp.asarray(rng.normal(scale=.2, size=(6, 4)))
    if packed:
        i, j = np.tril_indices(b_ao.shape[-1])
        b_ao = b_ao[:, i, j]

    def dense(b_ao, coeff):
        b_mo = _mo_factors(b_ao, coeff)
        return .5 * (b_mo + b_mo.swapaxes(-1, -2))

    compiled = jax.jit(lambda b, c: transform_mo_factors(b, c, auxiliary_block=4))
    args = (b_ao, coeff)
    direction = tuple(jnp.asarray(rng.normal(scale=.1, size=x.shape)) for x in args)
    expected, expected_jvp = jax.jvp(dense, args, direction)
    value, jvp = jax.jvp(compiled, args, direction)
    np.testing.assert_allclose(value, expected, rtol=0, atol=3e-15)
    np.testing.assert_allclose(jvp, expected_jvp, rtol=0, atol=3e-15)
    np.testing.assert_array_equal(value, value.swapaxes(-1, -2))

    weight = jnp.asarray(rng.normal(size=value.shape))
    vjp = jax.vjp(compiled, *args)[1](weight)
    expected_vjp = jax.vjp(dense, *args)[1](weight)
    for actual, target in zip(vjp, expected_vjp):
        np.testing.assert_allclose(actual, target, rtol=0, atol=3e-15)


def test_tiled_ao_to_mo_rejects_factor_layout_mismatch():
    from gradscf.gw._scgw_tiles import transform_mo_factors

    coeff = jnp.eye(3)
    with pytest.raises(ValueError, match="factors"):
        transform_mo_factors(jnp.ones((4, 5)), coeff, auxiliary_block=2)
