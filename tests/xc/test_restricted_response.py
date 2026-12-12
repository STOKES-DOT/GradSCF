"""Projecting the spin functional before AD must preserve up to fourth order."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.dft.xc import point_energy
from gradscf.dft.xc._restricted import restricted_kernels


def test_equal_spin_b3lyp_response_through_fourth_order():
    fields = jnp.array([[.71, .1, -.2, .04], [.3, 0., 0., 0.],
                        [2.e-11, 1.3e-11, -.3e-11, .5e-11]], dtype=jnp.float64)
    direction = fields[:, :1] * jnp.array([.023, -.051, .032, .012])
    other = fields[:, :1] * jnp.array([-.03, .021, -.046, .06])
    potential, kernel = restricted_kernels("b3lyp", "GGA")
    spin = point_energy("b3lyp", "GGA")

    def energy(x):
        return spin(jnp.concatenate((x[:1], x[:1], x[1:], x[1:])) * .5)

    # Mixed contractions avoid comparing enormous unscaled tail derivatives.
    def along(fn, x, d):
        return jax.jvp(fn, (x,), (d,))[1]

    def oracle(x, d, v):
        e, g = jax.value_and_grad(energy)(x)
        first = lambda y: along(energy, y, d)
        second = lambda y: along(first, y, v)
        third = lambda y: along(second, y, d)
        return e, g, second(x), third(x), along(third, x, v)

    expected = jax.vmap(oracle)(fields, direction, other)
    e, g = potential(fields)
    jv = along(lambda x: potential(x)[1], fields, direction)
    np.testing.assert_allclose(jv, jnp.einsum("gij,gj->gi", kernel(fields), direction),
                               atol=1e-12, rtol=1e-10)

    def contraction(x):
        return jnp.einsum("gi,gij,gj->g", direction, kernel(x), other)

    def gradient(x):
        return jax.grad(lambda y: contraction(y).sum())(x)

    grad, hv = jax.jit(lambda x: jax.jvp(gradient, (x,), (other,)))(fields)
    actual = (e, g, contraction(fields), (grad * direction).sum(1), (hv * direction).sum(1))
    for value, ref in zip(actual, expected):
        assert np.isfinite(value).all() and np.isfinite(ref).all()
        np.testing.assert_allclose(value, ref, atol=1e-12, rtol=2e-9)
