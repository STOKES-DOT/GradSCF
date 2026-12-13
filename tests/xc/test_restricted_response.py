"""Projecting the spin functional before AD must preserve up to fourth order."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.dft.xc import point_energy
from gradscf.dft.xc._restricted import restricted_kernels


def test_equal_spin_b3lyp_response_through_fourth_order():
    fields = jnp.array([[.71, .1, -.2, .04], [.3, 0., 0., 0.],
                        [.8, 2.e-6, -3.e-6, 0.], [.15, .012, .015, -.01],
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


def test_b3lyp_zero_shifted_gradient_is_isotropic():
    """The derivative floor can cancel one component of a real input."""
    from gradscf.dft.xc._jax_xc import _UNRESTRICTED_DERIVATIVE_FLOOR

    potential, kernel = restricted_kernels("b3lyp", "GGA")
    x = jnp.array([[.3, -2*_UNRESTRICTED_DERIVATIVE_FLOOR, 0., 0.]], dtype=jnp.float64)
    _, v = potential(x)
    np.testing.assert_array_equal(v[0, 1:], 0.)
    h = kernel(x)[0]
    assert abs(h[1, 1]) > 1.e-5
    np.testing.assert_allclose(h[1:, 1:], h[1, 1]*np.eye(3), atol=1.e-13)
    direction = jnp.array([[0., 0., 1., 0.]])
    grad = jax.grad(lambda y: kernel(y)[0, 1, 1])
    first, second = jax.jit(lambda y: jax.jvp(grad, (y,), (direction,)))(x)
    np.testing.assert_allclose(first[:, 1:], 0., atol=1.e-12)
    step = 1.e-4
    fd = (kernel(x+step*direction)[0, 1, 1] - h[1, 1]) * (2./step**2)
    np.testing.assert_allclose(second[0, 2], fd, rtol=2.e-6, atol=1.e-8)


@pytest.mark.parametrize("name", ["blyp", "b3lyp"])
def test_restricted_cartesian_projection_against_libxc(name):
    libxc = pytest.importorskip("pyscf.dft.libxc")
    fields = np.array([[.43, 0., 0., 0.], [.21, .14, -.31, .18],
                       [.7, .0015, 0., 0.], [.7, .0016, 0., 0.]])
    ref = [libxc.eval_xc_eff(name, fields.T.copy(), deriv=n) for n in range(3)]
    potential, kernel = restricted_kernels(name, "GGA")
    e, v = potential(jnp.asarray(fields))
    np.testing.assert_allclose(e, ref[0]*fields[:, 0], atol=2.e-12, rtol=2.e-10)
    np.testing.assert_allclose(v.T, ref[1], atol=2.e-11, rtol=2.e-9)
    np.testing.assert_allclose(jnp.moveaxis(kernel(jnp.asarray(fields)), 0, -1),
                               ref[2], atol=2.e-10, rtol=2.e-8)
