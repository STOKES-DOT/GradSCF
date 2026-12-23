"""Device-resident AO cross overlaps for moving fixed-basis molecular states."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf_tools.molecular_ep import _cross_overlap_fn


@pytest.mark.parametrize("cart", [False, True])
def test_ordered_spdfg_cross_overlap_and_response(cart):
    atom = "H .1 -.3 .4; Li .6 .4 1.1"
    basis = {"H": [[0, [2.1, .3, .5], [.4, .7, -.2]], [1, [.8, .7]]],
             "Li": [[0, [5.2, .5], [.8, .2]], [2, [.7, 1.]], [3, [.41, .6]], [4, [1.32, .75]]]}
    with jax.default_device(jax.devices("cpu")[0]):
        top, params = integrals.prepare_basis(atom, basis, unit="Bohr", cart=cart)
        left = params.nuclear_coords
        right = left + jnp.array([[.03, -.01, .09], [-.02, .04, .06]])
        owners = jnp.argmin(jnp.linalg.norm(params.centers[:, None] - left, axis=-1), axis=1)
        direction = jnp.array([[.1, .6, -.3], [.5, .2, .7]])
        weights = jnp.asarray(np.random.default_rng(62).normal(size=(top.nao, top.nao)))

    def measure(device, route):
        with jax.default_device(device):
            p, ids, r, q, dr, w = jax.device_put((params, owners, left, right, direction, weights), device)
            overlap = _cross_overlap_fn(top, p, ids, integral_device=route)

            def run(l, k):
                s, ds = jax.jvp(lambda z: overlap(l, z), (k,), (dr,))
                _, pull = jax.vjp(overlap, l, k)
                return s, ds, pull(w), overlap(k, l)

            compiled = jax.jit(run).lower(r, q)
            if route == "gpu":
                text = compiled.as_text()
                assert "callback" not in text and "gradscf_" not in text
            return compiled.compile()(r, q)

    expected = measure(jax.devices("cpu")[0], "cpu")
    actual = measure(jax.devices()[0], "gpu")
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=2.e-10, rtol=2.e-10)
    assert np.max(np.abs(actual[0] - actual[0].T)) > .01
    np.testing.assert_allclose(actual[0], actual[3].T, atol=1.e-12, rtol=1.e-12)
