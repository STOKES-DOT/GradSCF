"""Joint QP, complex self-energy and Z response of one accepted CD branch."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.gw import qp
from gradscf.gw._graphical import GraphicalRoots
from test_gw_qp import _context


def test_joint_response_linearizes_the_physical_endpoint_once(monkeypatch):
    shared, stacked = _context()
    calls = []

    def sigma(w, ctx, rows, **kwargs):
        jax.debug.callback(lambda: calls.append(1), ordered=True)
        return ctx["scale"] * (w**2 + .2j*w)

    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)

    def loss(t):
        x = jnp.array([.37])
        root, _, info = qp.solve_qp_batch(
            x, .01*x, dict(shared, scale=t), stacked, occupied=x<0,
            root_scan=qp.QPScan(points=129), return_diagnostics=True, tol=1.e-12)
        return (root + info.cd_point[0].imag + info.weight).sum()

    value = jax.jit(loss)(.02)
    jax.effects_barrier()
    forward = len(calls)
    calls.clear()
    actual, tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,)))(.02)
    jax.effects_barrier()
    assert forward > 0 and len(calls) == forward+1
    np.testing.assert_allclose(actual, value, atol=1.e-12, rtol=0.)
    assert jnp.isfinite(tangent)
    calls.clear()
    reverse = jax.jit(jax.grad(loss))(.02)
    jax.effects_barrier()
    assert len(calls) == forward+1
    np.testing.assert_allclose(reverse, tangent, atol=1.e-12, rtol=0.)


def test_joint_vjp_and_hvp_with_one_retried_orbital(monkeypatch):
    shared, data = _context()
    stacked = jax.tree.map(lambda x: jnp.repeat(x, 2, axis=0), data)
    anchors = GraphicalRoots(
        jnp.array([[-.12, .24], [-.29, -.45]]), jnp.ones((2, 2)),
        jnp.array([2, 2]), jnp.ones(2, bool), jnp.array([[.02, .08], [.08, .08]]),
        jnp.array([2, 2]), jnp.zeros(2, jnp.int32))
    monkeypatch.setattr(qp, "secular_anchor", lambda *a, **kw: anchors)

    def sigma(w, ctx, rows, **kwargs):
        return ctx["a"]*w**2 + rows["b"]*w + 1j*(rows["b"] + ctx["a"]*w**3)

    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)

    def values(p, exact=False):
        x = jnp.array([.24, -.29]) + p[0]
        dv = jnp.array([-.7, .3])*p[1]
        a, b = p[2], p[3:]
        if exact:
            # Smaller positive-slope solution of w - x - dv - a w² - b w = 0.
            slope = jnp.sqrt((1.-b)**2-4*a*(x+dv))
            w = 2*(x+dv)/(1.-b+slope)
            energy = sigma(w, {"a": a}, {"b": b})
            weight = 1./slope
        else:
            w, _, info = qp.solve_qp_batch(
                x, dv, dict(shared, a=a), dict(stacked, b=b), occupied=x<0,
                return_diagnostics=True, tol=1.e-12)
            energy, weight = info.cd_point[0], info.weight
        return jnp.concatenate([w, energy.real, energy.imag, weight])

    p = jnp.array([.007, -.014, .11, .04, -.06])
    v = jnp.linspace(-.2, .4, p.size)
    c = jnp.linspace(-.9, .23, 8)
    actual = lambda x: c @ values(x)
    expected = lambda x: c @ values(x, True)
    np.testing.assert_allclose(values(p), values(p, True), atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(jax.jit(jax.grad(actual))(p), jax.grad(expected)(p),
                               atol=1.e-11, rtol=0.)
    hvp = jax.jit(lambda x: jax.jvp(jax.grad(actual), (x,), (v,))[1])(p)
    np.testing.assert_allclose(hvp, jax.hessian(expected)(p) @ v, atol=1.e-10, rtol=0.)
