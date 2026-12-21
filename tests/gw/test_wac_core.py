"""Tests of sampled W at finite width, including its live derivatives."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradscf import gw
from gradscf.gw import _wac as wac
from gradscf.gw._ri_panel import prepare_ri_panel, ri_action


def test_wac_settings():
    assert wac.resolve("cd-wac", None, "evgw0") == gw.WAC()
    for kwargs in [dict(n_real=-1), dict(n_imag=1), dict(verify=2), dict(steps=0),
                   dict(batch_size=True), dict(max_frequency=np.nan)]:
        with pytest.raises(ValueError):
            gw.WAC(**kwargs)
    with pytest.raises(ValueError, match="Matsubara"):
        wac.resolve("cd-wac", None, "scgw")
    with pytest.raises(ValueError):
        wac.resolve("cd", gw.WAC(), "g0w0")


@pytest.mark.parametrize("spin", [False, True])
def test_shifted_w_and_poles(spin):
    occ, vir = jnp.array([-.52]), jnp.array([.27, .46])
    ov = jnp.array([[[.11, .17]], [[.12, -.03]]])
    rhs = jnp.array([[.6, .3], [.1, .03]])
    eta = .014
    channels = (((occ, vir), ov, 1.), ((occ-.03, vir), ov*.8, 1.)) if spin else (((occ, vir), ov, 2.),)
    def two(z):
        y = jnp.linalg.solve(wac.dielectric(z+1j*eta, channels, eta), rhs)-rhs
        action = ri_action(prepare_ri_panel(channels, eta), z[None], rhs[None])[0]
        return y, action
    for part in jax.jvp(two, (jnp.array(.65),), (jnp.array(1.),)):
        np.testing.assert_allclose(*part, atol=1.e-11, rtol=1.e-10)


def test_verified_spectrum_rejects_remote_roots_and_preserves_fixed_levels():
    e = jnp.array([-.5, .3, .8])
    mask = jnp.array([False, True, True])

    def solve(offset):
        return wac.predict_spectrum(e, jnp.eye(3), lambda x: x-e-offset, 1,
                                    mask, 0., .001, 3)
    np.testing.assert_array_equal(solve(.012), e)
    np.testing.assert_allclose(solve(1.e-5), e+jnp.array([0., 1.e-5, 1.e-5]), atol=1.e-13)


@pytest.mark.parametrize("ri", [True, False])
def test_wac_matrix_free_action_and_memory_gate(ri):
    from gradscf.solvers import LinearSolverConfig
    from gradscf.gw._memory import GWExecutionPlan

    energy = jnp.array([-.5, .3, .8])
    v = jnp.asarray(np.random.default_rng(8).normal(size=(4,3,3)))*.07
    v = v+v.transpose(0,2,1)
    b = v[:, :1, 1:]
    if ri:
        inputs = dict(vertices=dict(b_ov=b,b_mp=v,b_pm=v))
    else:
        coeff = jnp.einsum("Qt,Qpm->ptm", b[:, 0], v)
        inputs = dict(matrix=b[:, 0].T@b[:, 0], right=coeff, left_r=coeff)
    cfg = gw.WAC(n_imag=6, n_real=6, verify=False, refine=1)
    def projected(solver, budget=10.):
        plan = GWExecutionPlan(budget, 0, 0, 1, 3, retarded_config=solver)
        frame, = wac.prepare(cfg, dict(inputs,plan=plan), energy, 1, .01, (0,1,2))
        return frame.zero, frame.slope, wac._rational.evaluate(frame.model, .4+.01j)
    gmres = LinearSolverConfig(method="gmres",rtol=1.e-11,atol=1.e-13,restart=8,maxiter=30)
    np.testing.assert_allclose(projected(gmres),projected(None),rtol=1.e-7,atol=1.e-9)
    with pytest.raises(ValueError,match="memory"):
        projected(None, .001)
