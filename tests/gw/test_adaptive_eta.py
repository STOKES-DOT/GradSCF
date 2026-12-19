"""Only failed isolated anchors need a finite-width continuation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import qp
from test_gw_qp import _context
from test_conventional import model


def _solve(eta, solver, *, invalid=False, mode="implicit"):
    shared, stacked = _context()
    # Dark poles at ±1.5. Only the second lane's final correction lies
    # outside its radius. The third can be set exactly on a dark pole.
    base = jnp.array([.2, 1.497, 1.5 if invalid else -.4])
    shared["eta"] = eta
    stacked["wmn_static"] = jnp.zeros((1, 2))
    stacked = jax.tree.map(lambda x: jnp.repeat(x, base.size, 0), stacked)
    stacked["p_index"] = jnp.array([4, 7, 2])
    return qp.solve_qp_batch(base, jnp.zeros_like(base), shared, stacked,
        occupied=base<0, method=solver, tol=1.e-10, maxiter=8,
        diff_mode=mode, return_diagnostics=True)


def test_only_failed_valid_targets_retried_and_all_green_poles_kept(monkeypatch):
    probes = []
    def sigma(w, shared, stacked, **kwargs):
        assert shared["mo_energy"].size == 2 and stacked["wmn_static"].shape[-1] == 2
        amplitudes = stacked["p_index"]/7.
        jax.debug.callback(lambda p, h: probes.append((p.tolist(), float(h))),
                           stacked["p_index"], shared["eta"])
        return (amplitudes*shared["eta"]).astype(jnp.complex128)
    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)
    path = gw.SecularPath(steps=8, adaptive=True)
    x, ok, info = jax.jit(lambda h: _solve(h, path, invalid=True))(.012)
    jax.block_until_ready(x)
    jax.effects_barrier()
    np.testing.assert_array_equal(info.anchor.retried, [False, True, False])
    np.testing.assert_array_equal(ok, [True, True, False])
    assert not info.anchor.valid[2] and info.candidates.ambiguous[2]
    intermediate = [(ids, h) for ids, h in probes if h < .012]
    assert intermediate and all(ids == [7] for ids, _ in intermediate)
    np.testing.assert_allclose(x[:2], [.2+.012*4/7, 1.509], atol=1.e-11, rtol=0.)


@pytest.mark.parametrize("mode", ["implicit", "explicit"])
def test_retry_uses_live_endpoint_tangents(monkeypatch, mode):
    def sigma(w, shared, stacked, **kwargs):
        return (shared["eta"]*stacked["p_index"]/7.).astype(jnp.complex128)
    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)
    path = gw.SecularPath(steps=8, adaptive=True)
    def value(h):
        return _solve(h, path, mode=mode)[0]
    x, tangent = jax.jit(lambda h: jax.jvp(value, (h,), (1.,)))(.012)
    weights = jnp.array([.4, -.9, .31])
    grad = jax.jit(jax.grad(lambda h: weights@value(h)))(.012)
    np.testing.assert_allclose(tangent, np.array([4., 7., 2.])/7, atol=1.e-11)
    np.testing.assert_allclose(grad, tangent@weights, atol=1.e-11)
    assert np.isfinite(x).all()


def test_adaptive_requires_boolean():
    with pytest.raises(TypeError, match="adaptive"):
        gw.SecularPath(adaptive=1)


@pytest.mark.parametrize("four", [False, True])
def test_live_ri_or_four_center_response_through_real_retry(four):
    factors, kwargs = model()
    # Tune one target into a near-satellite region. The first correction
    # from the unbroadened anchor crosses its isolation radius at eta=.006.
    potential = jnp.diag(jnp.array([0., 0., -1.23359, 0.]))
    path = gw.SecularPath(steps=8, adaptive=True)
    weights = jnp.array([.32, -.74])

    def solve(t, solver):
        b = factors*(1+t*.02)
        source = (dict(eri=jnp.einsum("Pij,Pkl->ijkl", b, b)) if four
                  else dict(df_factors=b))
        out = gw.g0w0_cd_restricted(**kwargs, **source,
            v_mf_matrix=potential+t*jnp.eye(4)*.04, eta=.006+t*.001,
            qp_solver=solver, retarded_config=gw.RetardedBatch(3))
        return out.mo_energy, out.converged_mask, out.qp_anchor.retried

    direct = jax.jit(lambda t: solve(t, "secular"))(0.)
    result = jax.jit(lambda t: solve(t, path))(0.)
    full = jax.jit(lambda t: solve(t, gw.SecularPath(8)))
    expected = full(0.)
    np.testing.assert_array_equal(result[2], [False, False, True, False])
    np.testing.assert_array_equal(result[2], ~direct[1])
    np.testing.assert_array_equal(direct[2], False)
    assert result[1].all() and expected[1].all()
    np.testing.assert_allclose(result[0], expected[0], atol=1.e-9, rtol=0.)
    objective = lambda t: weights @ solve(t, path)[0][1:3]
    tangent = jax.jit(lambda t: jax.jvp(objective, (t,), (jnp.ones_like(t),))[1])(0.)
    grad = jax.jit(jax.grad(objective))(0.)
    np.testing.assert_allclose(grad, tangent, atol=1.e-10, rtol=1.e-9)
    step = 1.e-5
    plus, minus = full(step), full(-step)
    assert plus[1].all() and minus[1].all()
    finite = weights @ (plus[0]-minus[0])[1:3] / (2*step)
    np.testing.assert_allclose(grad, finite, atol=1.e-8, rtol=2.e-5)


def test_failed_retry_cannot_resurrect_an_invalid_intermediate(monkeypatch):
    def sigma(w, shared, stacked, **kwargs):
        shift = shared["eta"]*stacked["p_index"]/7.
        return jnp.where(shared["eta"] < .01, 2*(w-1.497), shift).astype(jnp.complex128)

    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)
    path = gw.SecularPath(steps=4, adaptive=True)
    _, done, info = _solve(.012, path)
    np.testing.assert_array_equal(info.anchor.retried, [False, True, False])
    np.testing.assert_array_equal(done, [True, False, True])
    assert info.candidates.selected_index[1] == -1 and np.isnan(info.weight[1])
    with pytest.raises(Exception, match="not converged|branch ambiguous"):
        jax.grad(lambda h: _solve(h, path)[0].sum())(.012)
