"""Check discrete broadening continuation without differentiating its history."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import qp
from test_conventional import model
from test_gw_qp import _context


@pytest.mark.parametrize("four", [False, True])
def test_eta_path_live_target_and_ad(four):
    factors, kw = model()
    if four:
        kw.update(eri=jnp.einsum("Pij,Pkl->ijkl", factors, factors))
    else:
        kw.update(df_factors=factors)

    def value(eta, solver):
        state = gw.g0w0_cd_restricted(**kw, qp_solver=solver, eta=eta,
            retarded_config=gw.RetardedBatch(3))
        return state.mo_energy[1:3], state.qp_anchor.energy[1:3], state.converged

    eta = .006
    plain = jax.jit(lambda h: value(h, "secular"))(eta)
    path = gw.SecularPath(steps=4)
    result = jax.jit(lambda h: value(h, path))(eta)
    assert plain[2] and result[2]
    np.testing.assert_allclose(plain[1], result[1], rtol=0, atol=1.e-12)
    np.testing.assert_allclose(plain[0], result[0], rtol=0, atol=1.e-9)
    loss = lambda h: jnp.dot(value(h, path)[0], jnp.array([.3, -.7]))
    _, jvp = jax.jit(lambda h: jax.jvp(loss, (h,), (jnp.ones_like(h),)))(eta)
    grad = jax.jit(jax.grad(loss))(eta)
    ref = jax.jit(lambda h: value(h, "secular")[0] @ jnp.array([.3, -.7]))
    fd = (ref(eta+1.e-5) - ref(eta-1.e-5))/2.e-5
    np.testing.assert_allclose(jvp, grad, atol=1.e-10)
    np.testing.assert_allclose(grad, fd, atol=1.e-8, rtol=1.e-5)


def test_invalid_intermediate_slope_cannot_be_reset(monkeypatch):
    shared, stacked = _context()
    shared["eta"] = jnp.array(.02)
    stacked["wmn_static"] = jnp.zeros((1, 2))
    def sigma(w, shared, stacked, **kw):
        return jnp.where(shared["eta"] < .01, 2*(w+.5), 0.).astype(jnp.complex128)
    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)
    def solve(solver):
        return qp.solve_qp_batch(jnp.array([-.5]), jnp.zeros(1), shared, stacked,
            occupied=jnp.array([True]), method=solver)
    assert solve("secular")[1].all()
    assert not solve(gw.SecularPath(steps=2))[1].any()


@pytest.mark.parametrize("steps", [0, 1, 2.5, True])
def test_eta_steps_are_static(steps):
    with pytest.raises(ValueError, match="integer"):
        gw.SecularPath(steps=steps)
