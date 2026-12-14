"""FP64 paired Gaussian moments against the CPU libcint input contract."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


def _case(cart, high):
    basis = {"H": [[0, [2.1, .3, .5], [.4, .7, -.2]], [1, [.8, .7]]],
             "Li": [[0, [5.2, .5], [.8, .2]], [2, [.7, 1.]]]}
    if high:
        basis["Li"] += [[3, [.41, .6]], [4, [1.32, .75]]]
    top, p = integrals.prepare_basis("H .1 -.3 .4; Li .6 .4 1.1", basis, unit="Bohr", cart=cart)
    return integrals.make_plan(top), p


@pytest.mark.parametrize("cart", [True, False])
def test_spdfg_one_electron_values(cart):
    from gradscf.integrals.backends.native.one_electron import one_electron
    with jax.default_device(jax.devices("cpu")[0]):
        plan, p = _case(cart, True)
        expected = plan.evaluate_scf_one_electron(p, include_dipole=True)
    p = jax.device_put(p, jax.devices()[0])
    actual = one_electron(plan, p, include_dipole=True)
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x, y, rtol=2.e-11, atol=2.e-11)
        assert x.device == jax.devices()[0]


def test_one_electron_independent_geometry_hvp():
    from gradscf.integrals.backends.native.one_electron import one_electron

    with jax.default_device(jax.devices("cpu")[0]):
        plan, p = _case(False, False)
        coords = (p.centers, p.nuclear_coords)
        direction = jax.tree.map(lambda x: jnp.cos(jnp.arange(x.size).reshape(x.shape))*.05, coords)

    def check(fn, dev):
        def loss(x):
            q = replace(p, centers=x[0], nuclear_coords=x[1])
            vals = fn(q)
            return sum(jnp.sum(jnp.sin(m)) for m in vals)
        with jax.default_device(dev):
            return jax.jit(lambda x, d: jax.jvp(jax.value_and_grad(loss), (x,), (d,)))(
                *jax.device_put((coords, direction), dev))

    ref = check(lambda q: plan.evaluate_scf_one_electron(q, include_dipole=True), jax.devices("cpu")[0])
    got = check(lambda q: one_electron(plan, q, include_dipole=True), jax.devices()[0])
    for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
        np.testing.assert_allclose(x, y, rtol=2.e-9, atol=2.e-9)


def test_boys_coincident_crossover_and_tail():
    from scipy.special import hyp1f1
    from gradscf.integrals.backends.native.one_electron import _boys
    x = jnp.array([0., 1e-13, .3, 3.999999, 4., 7.99999, 8., 10., 17., 200.])
    m = np.arange(11)
    expected = hyp1f1(m + .5, m + 1.5, -np.asarray(x[:, None])) / (2*m+1)
    f = jax.vmap(lambda u: _boys(8, u))
    df = lambda t: jax.jvp(f, (t,), (jnp.ones_like(t),))[1]
    (a, b), (_, c) = jax.jvp(lambda t: (f(t), df(t)), (x,), (jnp.ones_like(x),))
    for out, target in [(a, expected[:, :9]), (-b, expected[:, 1:10]), (c, expected[:, 2:])]:
        np.testing.assert_allclose(out, target, atol=1e-29, rtol=2e-13)
