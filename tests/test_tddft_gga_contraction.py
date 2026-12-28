"""GGA and tau-MGGA projections retain first and second response across grid blocks."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.tddft import response
from gradscf.tddft._unrestricted_semilocal_response import (
    _apply_spin_grid_hessian, _build_blocked_spin_response_action,
    _prepare_spin_grid_hessian,
)


def _inputs(block_size=3, nvir=3, nfeatures=4):
    rng = np.random.default_rng(5921)
    # Two complete blocks and a one-point tail. The AO value supplied
    # separately from derivative[0] is deliberately unrelated to it.
    g = 2 * block_size + 1
    shapes = ((g, 5), (4, g, 5), (5, 2), (5, nvir), (nfeatures, nfeatures, g), (6, 2, nvir))
    return tuple(jnp.asarray(rng.normal(size=shape))*.3 for shape in shapes)


def _features(derivative, co, cv, nfeatures):
    occupied, virtual = derivative @ co, derivative @ cv
    # Explicit grid-by-OV features only for this small independent oracle.
    features = occupied[:, :, :, None]*virtual[0, :, None, :]
    features = features.at[1:].add(occupied[0, :, :, None]*virtual[1:, :, None, :])
    if nfeatures == 5:
        tau = .5*jnp.einsum("kgi,kga->gia", occupied[1:], virtual[1:])
        features = jnp.concatenate((features, tau[None]))
    return features


def _dense(inputs):
    _, derivative, co, cv, kernel, x = inputs
    features = _features(derivative, co, cv, kernel.shape[0])
    tangent = jnp.einsum("kgia,nia->nkg", features, x)
    weighted = jnp.einsum("klg,nlg->nkg", kernel, tangent)
    return 2*jnp.einsum("kgia,nkg->nia", features, weighted)


def _measure(fn, inputs):
    direction = tuple(jnp.sin(a+.1) for a in inputs)

    def compute(args, tangent):
        value, jvp = jax.jvp(fn, (args,), (tangent,))
        loss = lambda leaves: sum(jnp.sum(y**2) for y in jax.tree.leaves(fn(leaves)))
        grad, hvp = jax.jvp(jax.grad(loss), (args,), (tangent,))
        return value, jvp, grad, hvp

    return jax.tree.leaves(jax.jit(compute)(inputs, direction))


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("block_size,nvir,nfeatures", [
    (3, 3, 4), (265, 12, 4), (265, 17, 5), (1025, 12, 4)])
def test_blocked_gga_matches_dense_primal_jvp_vjp_and_hvp(cache, block_size, nvir, nfeatures):
    inputs = _inputs(block_size, nvir, nfeatures)
    if block_size == 1025 or (not cache and nfeatures == 5):
        inputs = (*inputs[:-1], inputs[-1][:2])
    kind = "MGGA" if nfeatures == 5 else "GGA"

    def blocked(args):
        ao, derivative, co, cv, kernel, x = args
        molecule = SimpleNamespace(ao=ao, ao_deriv1=derivative)
        apply, _ = response._restricted_grid_xc_response(
            molecule, co, cv, kernel, feature_kind=kind, dtype=x.dtype,
            block_size=block_size, compute_diagonal=False, cache_orbitals=cache)
        return apply(x)

    for actual, expected in zip(_measure(blocked, inputs), _measure(_dense, inputs), strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("nfeatures,nob,batch", [(4, 1, 2), (4, 1, 6), (5, 1, 2), (5, 1, 6), (5, 0, 6)])
def test_spin_projection_preserves_cross_terms_and_empty_channels(nfeatures, nob, batch):
    kind = "MGGA" if nfeatures == 5 else "GGA"
    rng = np.random.default_rng(824)
    block, g, na = 265, 266, 19
    shapes = ((4, g, na), (na, 2), (na, 17), (na, nob), (na, na-nob),
              (g, 2*nfeatures, 2*nfeatures), (g,), (batch, 2, 17), (batch, nob, na-nob))
    inputs = tuple(jnp.asarray(rng.normal(size=s))*.12 for s in shapes)

    def blocked(args):
        ao1, oa, va, ob, vb, kernel, weights, x, y = args
        molecule = SimpleNamespace(ao=ao1[0], ao_deriv1=ao1, grid=SimpleNamespace(weights=weights),
                                   rdm1=None)

        def hvp(start, size, a, b):
            hessian = jax.lax.dynamic_slice_in_dim(kernel, start, size)
            return _apply_spin_grid_hessian(hessian, a, b, kind)

        action = _build_blocked_spin_response_action(
            molecule, oa, va, ob, vb, hvp, feature_kind=kind, dtype=x.dtype, block_size=block)
        return action(x, y)

    def dense(args):
        ao1, oa, va, ob, vb, kernel, weights, x, y = args
        a = _features(ao1, oa, va, nfeatures)
        b = _features(ao1, ob, vb, nfeatures)
        tangent = jnp.concatenate([jnp.einsum("kgia,nia->nkg", f, v)
                                   for f, v in ((a, x), (b, y))], axis=1)
        # Interleaved spin densities, two gradient triples, then the tau pair.
        order = jnp.array([0, 2, 3, 4, 8, 1, 5, 6, 7, 9] if nfeatures == 5
                          else [0, 2, 3, 4, 1, 5, 6, 7])
        hessian = kernel[:, order][:, :, order]
        w = jnp.einsum("gkl,nlg,g->nkg", hessian, tangent, weights)
        return tuple(jnp.einsum("kgia,nkg->nia", f, z)
                     for f, z in zip((a, b), jnp.split(w, 2, axis=1)))

    for actual, expected in zip(_measure(blocked, inputs), _measure(dense, inputs), strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)


def test_gga_reduction_respects_point_budget_and_partial_size():
    def tile(g, no, nv, batch=2, dtype=jnp.float64):
        return response._gga_tile_size(g, jax.ShapeDtypeStruct((batch, no, nv), dtype))

    assert tile(265, 2, 12) == 512
    assert tile(4096, 21, 93) == 128
    assert tile(4096, 21, 93, batch=10) == 512
    assert tile(4096, 80, 900) >= 900
    assert tile(4096, 93, 21) == 0
    assert tile(255, 21, 93) == 0
    assert tile(4096, 21, 93, batch=0) == 0
    assert tile(4096, 21, 93, batch=33) == 0
    assert tile(4096, 21, 93, dtype=jnp.float32) == 0
    assert tile(265, 0, 19) == tile(265, 19, 0) == 0
    values = jax.ShapeDtypeStruct((2, 2, 17), jnp.float64)
    assert response._gga_tile_size(265, values, "MGGA") == 512
    assert response._gga_tile_size(265, values, "MGGA_LAPL") == 0


def test_gga_contracts_each_virtual_field_once_per_direction():
    ao, derivative, co, cv, _, x = _inputs()
    factors = response._restricted_response_factors(
        SimpleNamespace(ao=ao, ao_deriv1=derivative), co, cv, feature_kind="GGA", dtype=x.dtype)
    weights = jnp.ones((6, 4, 7))
    for fn, values in ((response._project_restricted_transition_to_grid, x),
                       (response._project_grid_response_to_restricted_transition, weights)):
        graph = jax.make_jaxpr(lambda a: fn(factors, a))(values)
        # Count only projections against a virtual grid field (G, V).
        contractions = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "dot_general"
                        and any(v.aval.shape == (7, 3) for v in eq.invars)]
        assert len(contractions) == 4


def test_streamed_spin_hessian_and_global_projection_release_traced_blocks():
    # Both checkpointed traversals capture dynamic fields, including a short tail.
    _, derivative, co, cv, _, _ = _inputs()
    fields = jnp.ones((2, 4, 7))
    functional = SimpleNamespace(
        response_feature_kind="GGA",
        spin_grid_response_tensor=lambda m: m.ao[:, :1, None] * jnp.eye(8))

    def run(ao1, weighted):
        def block(start, size, *, deriv):
            d = jax.lax.dynamic_slice_in_dim(ao1, start, size, axis=1)
            return d[0], d, None, None, jnp.ones(size)

        provider = SimpleNamespace(block_size=3, block=block)
        mol = SimpleNamespace(grid_ao=provider, grid=SimpleNamespace(weights=jnp.ones(7)), rdm1=None)
        h = _prepare_spin_grid_hessian(mol, functional, block_size=3, dtype=ao1.dtype)
        out = response._project_full_grid_to_transition(
            mol, co, cv, weighted, feature_kind="GGA", dtype=ao1.dtype)
        return h, out

    with jax.checking_leaks():
        h, out = jax.jit(run)(derivative, fields)
    np.testing.assert_allclose(h[:, 0, 0], derivative[0, :, 0])
    expected = jnp.einsum("kgia,nkg->nia", _features(derivative, co, cv, 4), fields)
    np.testing.assert_allclose(out, expected, atol=2e-12, rtol=2e-12)
