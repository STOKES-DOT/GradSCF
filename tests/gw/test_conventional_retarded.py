"""Independent real-axis GMRES and Jacobi response on four-center GW."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import conventional
from gradscf.solvers import LinearSolverConfig
from test_conventional import model


def test_four_center_jacobi_one_step_and_transpose():
    # A diagonal transition block becomes the identity after scaling.
    # One GMRES step cannot solve the unscaled complex system.
    v = jnp.array([.1, .5, 1.2])
    weights = jnp.array([1.+2.j, -.3+.9j, .1-.2j])
    left = jnp.array([[.5], [.7], [-.6]])
    right = jnp.array([[1.], [.2], [.8]])
    cfg = gw.RetardedConfig(rtol=1.e-12, maxiter=1, restart=1)

    def loss(x, config=cfg):
        return conventional.product(jnp.diag(x), weights, left, right, config)[0].real

    def oracle(x):
        return jnp.sum(left[:, 0]*weights*right[:, 0]/(1.-weights*x)).real

    value, grad = jax.jit(jax.value_and_grad(loss))(v)
    expected, derivative = jax.value_and_grad(oracle)(v)
    np.testing.assert_allclose(value, expected, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(grad, derivative, atol=1.e-11, rtol=0.)
    assert not jnp.isfinite(loss(v, replace(cfg, jacobi=False)))


def test_retarded_gmres_preserves_imaginary_axis_config_and_qp_response(monkeypatch):
    b, kw = model()
    kw["orbs"] = (0, 1, 2, 3)
    cfg = gw.RetardedConfig(rtol=1.e-12, atol=1.e-14, restart=8, max_dense=1)
    def run(t, config):
        eri = jnp.einsum("Pij,Pkl->ijkl", b, b)*(1.+.12*t)
        return gw.g0w0_cd_restricted(**kw, eri=eri, eta=.01, retarded_config=config)

    direct = jax.jit(lambda t: run(t, None))
    expected = direct(0.)
    original = conventional.product
    calls = set()

    def record(v, d, left, right, config):
        calls.add((jnp.iscomplexobj(d), config.method))
        return original(v, d, left, right, config)

    monkeypatch.setattr(conventional, "product", record)
    solve = jax.jit(lambda t: run(t, cfg))
    actual = solve(0.)
    assert calls == {(True, "gmres"), (False, "direct")}
    assert actual.converged and expected.converged
    for name in ("mo_energy", "qp_weight", "sigma_qp"):
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                   atol=2.e-10, rtol=1.e-9)

    weights = jnp.array([-.3, .1, .2, -.1])
    loss = lambda t: weights @ solve(t).mo_energy
    grad = jax.jit(jax.grad(loss))(0.)
    tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,))[1])(0.)
    h = 1.e-4
    fd = weights @ (direct(h).mo_energy-direct(-h).mo_energy)/(2*h)
    np.testing.assert_allclose(grad, tangent, atol=1.e-10, rtol=1.e-8)
    np.testing.assert_allclose(grad, fd, atol=1.e-8, rtol=1.e-6)


def test_conventional_retarded_controls_and_budget():
    b, kw = model()
    def prepare(config, budget):
        data = conventional.prepare(kw["mo_coeff"], kw["mo_energy"],
            source=dict(eri=jnp.einsum("Pij,Pkl->ijkl", b, b)),
            nocc=2, orbs=(0,), gi=(0,), oi=(0, 1), va=(2, 3), nw=2,
            fock=kw["fock_matrix"], hcore=kw["hcore_matrix"], density=kw["density_matrix"],
            max_memory=budget, reserved_bytes=0, config=None, v_mf=None,
            retarded_config=config)
        return data["plan"]

    with pytest.raises(ValueError, match="GMRES"):
        prepare(LinearSolverConfig(method="direct"), 1.)
    cfg = gw.RetardedConfig(restart=64)
    plan = prepare(cfg, 1.)
    assert plan.screening_config.method == "direct" and plan.real_axis_config.jacobi
    assert plan.retarded_batch_size == 0 and plan.real_axis_config.restart == 8
    tight = prepare(cfg, (plan.working_bytes+plan.resident_bytes-100.)/8.e5)
    assert tight.working_bytes < plan.working_bytes
    assert 0 < tight.real_axis_config.restart < plan.real_axis_config.restart
