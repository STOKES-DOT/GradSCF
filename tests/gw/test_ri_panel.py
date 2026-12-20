"""Retarded RI panels, independent shifts and checked complex response."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _ri_panel as ri
from gradscf.gw._retarded import _panel_action
from gradscf.gw.polarizability import rho_response_iw


def _inputs(t, spin):
    rng = np.random.default_rng(412)
    b = jnp.array(rng.normal(size=(8, 2, 7))*.08)
    e = jnp.linspace(-.8, 1.5, 9) + t*jnp.linspace(-.1, .3, 9)
    if spin:
        channels = ((e, b, 1.), (e+.1, b[:, :1, :]*(1+t), 1.))
        channels = (channels[0], (channels[1][0][:8], *channels[1][1:]))
    else:
        channels = (((e[:2], e[2:]), b*(1+t), 2.),)
    # Repeated probes have independent derivatives. Last column is padding.
    w = jnp.array([0., .59, .59, 1.8, 0.]) + t*jnp.array([0., .05, -.03, .2, 0.])
    rhs = (1-.2*t)*jnp.asarray(rng.normal(size=(5, 8, 2))).at[-1].set(0.)
    return w, rhs, channels, .013+.1*t


@pytest.mark.parametrize("spin", [False, True])
def test_ri_real_axis_coefficients_and_live_panel_response(spin):
    def evaluate(t, reference):
        w, b, channels, eta = _inputs(t, spin)
        if reference:
            x = _panel_action(w, b, channels, eta)
        else:
            state = ri.prepare_ri_panel(channels, eta)
            x = ri.ri_action(state, w, b)
        return x

    def measure(reference):
        response = lambda t: evaluate(t, reference)
        def objective(t):
            y = response(t)
            return jnp.sum(y.real + .3*y.imag)
        value, tangent = jax.jvp(response, (0.,), (1.,))
        grad, curvature = jax.jvp(jax.grad(objective), (0.,), (1.,))
        return value, tangent, grad, curvature

    actual = jax.jit(lambda: measure(False))()
    expected = jax.jit(lambda: measure(True))()
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=2.e-9, rtol=1.e-8)
    np.testing.assert_array_equal(actual[0][-1], 0.)


def test_real_static_preconditioner_reuse_and_empty_spin_channel():
    w, b, channels, eta = _inputs(0., False)
    e, v, _ = channels[0]
    channels = ((e, v, 1.), (jnp.array([-.4, .3]), jnp.zeros((8, 0, 2)), 1.))
    static = jnp.eye(8) - rho_response_iw(0., e, v, spin_factor=2.)
    state = ri.prepare_ri_panel(channels, eta, cholesky=jnp.linalg.cholesky(static))
    x = ri.ri_action(state, w, b)
    np.testing.assert_allclose(ri.ri_operator(state, w, b+x), b, atol=1.e-11, rtol=1.e-11)
    np.testing.assert_allclose(x, _panel_action(w, b, channels, eta), atol=1.e-10, rtol=1.e-10)


def test_only_failed_columns_repaired_and_singular_rejected():
    # Exactly orthogonal one-pole problems in the auxiliary frame. A mixed
    # probe needs two iterations, while a single-component probe needs one.
    w = jnp.array([.35, .63])
    channels = ((jnp.array([0., .4, .9]), jnp.array([[[.16, 0.]], [[0., .45]]]), 2.),)
    state = ri.prepare_ri_panel(channels, .003)
    b = jnp.array([[[1.], [0.]], [[1.], [.3]]])
    rhs = b[:, :, 0].T.astype(jnp.complex128)
    weight = ri._weights(state, w)
    _, ok, steps = ri._iterate(lambda x: ri._matvec(state.vertices, weight, x),
                               rhs, state.inverse, jnp.full(2, 1.e-11), 1)
    assert steps == 1
    np.testing.assert_array_equal(ok, [True, False])
    actual = jax.jit(lambda x: ri.ri_action(state, w, x, maxiter=1))(b)
    np.testing.assert_allclose(actual, _panel_action(w, b, channels, .003),
                               atol=1.e-11, rtol=1.e-11)
    # chi = 1/(1.5-.5)-1/(1.5+.5) = .5, so the dielectric is singular.
    singular = ri.prepare_ri_panel(((jnp.array([0., .5]), jnp.ones((1,1,1)), 2.),), 0.)
    y = ri.ri_action(singular, jnp.array([1.5]), jnp.ones((1,1,1)))
    assert jnp.isnan(y).all()


def test_workspace_and_dynamic_leaf_shapes():
    w, b, channels, eta = _inputs(0., False)
    state = ri.prepare_ri_panel(channels, eta)
    assert sum(x.nbytes for x in state) <= ri.ri_resident(8, 14)
    assert ri.ri_resident(8, 14) < ri.ri_workspace(8, 14, 5) < ri.ri_workspace(8, 14, 5, 2)
    with pytest.raises(ValueError, match="panel shape"):
        ri.ri_action(state, w[:-1], b)
    with pytest.raises(NotImplementedError, match="real"):
        ri.prepare_ri_panel(((channels[0][0], channels[0][1]+1j, 2.),), eta)
