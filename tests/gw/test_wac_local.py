"""Local frequency samples, differentiable overlaps and per-lane WAC guards."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _aaa, _rational, _wac_local as local


def _grid():
    # Added reference points need not arrive in frequency order.
    return jnp.r_[1j*jnp.array([.1, .5, 1., 2.]),
                  jnp.array([.1, .5, .9, 1.3, 1.7, 2.1, .3, .7, 1.1, 1.5, 1.9, 2.3])+.001j]


def _signal(z):
    return .25/(z**2-(.77-.002j)**2)+.08/(z**2-(1.24-.002j)**2)


@pytest.mark.parametrize('method', [_rational, _aaa])
def test_unsorted_samples_sliced_rows_and_query_broadcast(method):
    nodes = _grid()
    scale = jnp.array([[.2, .1, .3], [.1j, 0., -.5]])
    y = scale[..., None]*_signal(nodes)
    solver = method.fit if method is _rational else lambda x, v: _aaa.fit(x, v, 4)
    model = jax.jit(lambda z, f: local.fit(z, f, 4, 3, solver))(nodes, y)
    assert all(a.shape[:2] == y.shape[:2] for a in jax.tree.leaves(model))
    q = jnp.r_[nodes, .85+.001j, 1.63+.001j, -.85-.001j][:, None, None]
    def predict(t):
        return local._query(model, t, method._query)
    values, ok = jax.jit(predict)(q)
    assert ok.all()
    np.testing.assert_allclose(values, scale*_signal(q), atol=1.e-10, rtol=2.e-8)
    one = jax.tree.map(lambda a: a[1, 0], model)
    np.testing.assert_allclose(local._query(one, q.ravel(), method._query)[0], values[:, 1, 0])
    dz = jnp.ones_like(q)
    slope = jax.jvp(lambda t: predict(t)[0], (q,), (dz,))[1]
    np.testing.assert_allclose(slope, scale*jax.jvp(_signal, (q,), (dz,))[1],
                               atol=1.e-9, rtol=1.e-8)


def _mean(_, samples):
    return samples.mean(-1)


def _constant(value, z):
    return value, jnp.isfinite(value)


def test_window_locality_and_moving_boundary_derivatives():
    z = _grid()
    data = _signal(z)
    model = local.fit(z, data, 4, 3, _mean)
    assert local.window_size(12, 3) == 6
    np.testing.assert_allclose(model.lower, [.7, 1.5])
    np.testing.assert_allclose(model.upper, [.9, 1.7])
    # Low frequencies use the first six real nodes and all imaginary ones.
    def value(nodes, samples, freq):
        return local._query(local.fit(nodes, samples, 4, 3, _mean), freq, _constant)[0].real
    grad = jax.grad(value, 1)(z, data, .2)
    assert jnp.all(grad[z.real >= 1.3] == 0.)
    assert jnp.all(grad[:4] != 0.)
    for point in (.7, .9, 1.5, 1.7):
        np.testing.assert_allclose(jax.grad(value, 2)(z, data, point), 0., atol=1.e-12)
    args = z, data, jnp.asarray(.79)
    direction = .04*z, .07*data, jnp.asarray(.2)
    tangent = jax.jit(lambda x, d: jax.jvp(value, x, d)[1])(args, direction)
    bars = jax.jit(jax.grad(value, argnums=(0, 1, 2)))(*args)
    pairing = sum(jnp.sum(g*d).real for g,d in zip(bars, direction))
    np.testing.assert_allclose(pairing, tangent, atol=1.e-10)
    h = 1.e-5
    step = lambda sign: value(*(a+sign*h*d for a,d in zip(args, direction)))
    np.testing.assert_allclose(tangent, (step(1)-step(-1))/(2*h), atol=2.e-8)


def test_invalid_neighbor_isolated_outside_blend_and_degenerate_edges_rejected():
    z = _grid()
    model = local.fit(z, _signal(z), 4, 3, _mean)
    def safe(y, q):
        return y, y != model.models[1]
    _, ok = local._query(model, jnp.array([.2, .8, 1.3, 1.6, 2.1]), safe)
    np.testing.assert_array_equal(ok, [True, False, False, False, True])
    collapsed = local.fit(jnp.zeros_like(z), _signal(z), 4, 3, _mean)
    out, ok = local._query(collapsed, .8, _constant)
    assert not ok and jnp.isfinite(out)
    with pytest.raises(ValueError):
        local.fit(z, _signal(z), 4, 7, _mean)
