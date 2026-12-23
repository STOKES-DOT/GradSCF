"""Two-state LVC and the initial minimum-uncertainty Wigner distribution."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.dynamic.models import Gaussian, LVC
from gradscf.tools.nac import Subspace


def test_cone_and_common_curvature():
    k = .125
    cone = LVC.cone(k)
    q = jnp.array([[.3, .4], [.2, -.1], [0., 0.]])
    values = jax.jit(lambda m, x: m.hamiltonian(x))(cone, q)
    assert values.shape == (3, 2, 2)
    np.testing.assert_allclose(np.linalg.eigvalsh(values),
                               k*np.linalg.norm(q, axis=1)[:, None]*np.array([-1., 1.]), atol=1.e-14)

    c = jnp.array([[2., .2], [.2, .8]])
    shifted = LVC(.1*jnp.eye(2), cone.gradients, curvature=c)
    jac = jax.jacfwd(shifted.hamiltonian)(q[0])
    np.testing.assert_allclose(jnp.moveaxis(jac, -1, 0),
                               cone.gradients + (c@q[0])[:, None, None]*np.eye(2), atol=1.e-14)
    np.testing.assert_allclose(shifted.hamiltonian(q[0]), values[0] + (.1 + .5*q[0]@c@q[0])*np.eye(2))


def test_project_cartesian_nac_and_differentiate():
    # Two normalized distortions in a four-component coordinate space.
    axes = jnp.eye(4)[:2].reshape(2, 2, 2)
    g = LVC.cone(.4).gradients
    block = Subspace(jnp.einsum('kij,kax->ijax', g, axes), 1., jnp.eye(2), True)
    x = jnp.array([.2, .7])
    model = LVC.from_subspace(block, directions=axes)
    np.testing.assert_allclose(model.gradients, g)
    cartesian = LVC.from_subspace(block)
    np.testing.assert_allclose(cartesian.hamiltonian(jnp.array([.2, .7, .1, .5])), model.hamiltonian(x))
    np.testing.assert_allclose(jax.grad(lambda k: LVC.cone(k).hamiltonian(x)[0, 1])(.4), x[1])
    def element(t):
        return LVC(np.eye(2), [[[0., t], [t, 0.]]]).hamiltonian([2.])[0, 1]
    np.testing.assert_allclose(jax.jit(jax.grad(element))(.4), 2.)
    # Cotangents of a matrix element need not have symmetric entries.
    tangent = jax.grad(lambda m: m.hamiltonian(x)[0, 1])(model)
    np.testing.assert_allclose(tangent.gradients[:, 0, 1], x)
    with pytest.raises(ValueError, match="valid"):
        LVC.from_subspace(block._replace(valid=False))
    with pytest.raises(ValueError, match="direction"):
        LVC.from_subspace(block, directions=2*axes)
    with pytest.raises(ValueError, match="direction"):
        LVC.from_subspace(block, directions=axes.reshape(2, 4))


def test_gaussian_wigner_moments_and_keys():
    packet = Gaussian([-.36, .06], [16., 0.], [.075, .09])
    key = jax.random.PRNGKey(31)
    sample = jax.jit(lambda m, k: m.sample(k, 32768))
    q, p = sample(packet, key)
    np.testing.assert_array_equal(q, sample(packet, key)[0])
    standardized = np.column_stack(((q-packet.position)/packet.sigma,
                                     2*packet.sigma*(p-packet.momentum)))
    np.testing.assert_allclose(standardized.mean(axis=0), 0., atol=.03)
    np.testing.assert_allclose(np.cov(standardized.T), np.eye(4), atol=.04)
    cotangent = jax.grad(lambda m: m.sample(key, 8)[0].sum())(packet)
    np.testing.assert_allclose(cotangent.position, 8.)
    with pytest.raises(ValueError, match="count"):
        packet.sample(key, 0)


def test_invalid_model_inputs():
    with pytest.raises(ValueError, match="symmetric"):
        LVC([[1., 1.], [0., 1.]], jnp.ones((1, 2, 2)))
    with pytest.raises(ValueError, match="curvature"):
        LVC(jnp.eye(2), jnp.ones((2, 2, 2)), curvature=jnp.eye(3))
    with pytest.raises(ValueError, match="gradients"):
        LVC(jnp.eye(2), jnp.ones((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        LVC.cone(np.inf)
    with pytest.raises(ValueError, match="real"):
        LVC.cone(.3j)
    with pytest.raises(ValueError, match="shape"):
        LVC.cone(.1).hamiltonian(jnp.ones(3))
    with pytest.raises(ValueError, match="sigma"):
        Gaussian([0.], [1.], [0.])
    with pytest.raises(ValueError, match="shape"):
        Gaussian([0.], [1., 1.], [1.])
