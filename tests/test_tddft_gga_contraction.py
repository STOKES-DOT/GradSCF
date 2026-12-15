"""GGA grid projections retain first and second response across grid blocks."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.tddft import response


def _inputs():
    rng = np.random.default_rng(5921)
    # Two complete blocks and a one-point tail. The AO value supplied
    # separately from derivative[0] is deliberately unrelated to it.
    shapes = ((7, 5), (4, 7, 5), (5, 2), (5, 3), (4, 4, 7), (6, 2, 3))
    return tuple(jnp.asarray(rng.normal(size=shape))*.3 for shape in shapes)


def _dense(inputs):
    _, derivative, co, cv, kernel, x = inputs
    occupied, virtual = derivative @ co, derivative @ cv
    # Explicit grid-by-OV features only for this small independent oracle.
    features = occupied[:, :, :, None]*virtual[0, :, None, :]
    features = features.at[1:].add(occupied[0, :, :, None]*virtual[1:, :, None, :])
    tangent = jnp.einsum("kgia,nia->nkg", features, x)
    weighted = jnp.einsum("klg,nlg->nkg", kernel, tangent)
    return 2*jnp.einsum("kgia,nkg->nia", features, weighted)


@pytest.mark.parametrize("cache", [False, True])
def test_blocked_gga_matches_dense_primal_jvp_vjp_and_hvp(cache):
    inputs = _inputs()
    direction = tuple(jnp.sin(a+.1) for a in inputs)

    def blocked(args):
        ao, derivative, co, cv, kernel, x = args
        molecule = SimpleNamespace(ao=ao, ao_deriv1=derivative)
        apply, _ = response._restricted_grid_xc_response(
            molecule, co, cv, kernel, feature_kind="GGA", dtype=x.dtype,
            block_size=3, compute_diagonal=False, cache_orbitals=cache)
        return apply(x)

    def measure(fn):
        def compute(args, tangent):
            value, jvp = jax.jvp(fn, (args,), (tangent,))
            loss = lambda leaves: jnp.sum(fn(leaves)**2)
            grad, hvp = jax.jvp(jax.grad(loss), (args,), (tangent,))
            return value, jvp, grad, hvp
        return jax.tree.leaves(jax.jit(compute)(inputs, direction))

    for actual, expected in zip(measure(blocked), measure(_dense), strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)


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
