"""Posterior transfer checks retain the active CD physics and adjoints."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradscf import gw
from gradscf.gw import _wac as wa, _ri_panel as ri
from gradscf.gw._memory import GWExecutionPlan
from gradscf.gw.self_energy import _batched_molecular_cd, _static_residue_weights


def _case(config, t=0.0):
    n = 5
    e = jnp.array([-0.9, -0.4, 0.11, 0.38, 0.77])
    b = jnp.asarray(np.random.default_rng(256).normal(size=(4, n, n))) * 0.06
    b = (b + b.swapaxes(1, 2)) * (1.0 + t)
    left = b.transpose(1, 0, 2)
    eta = 0.002
    channels = ((e, b[:, :2, 2:], 2.0),)
    plan = GWExecutionPlan(200.0, 0, 0, 1, 16, ri_panel_size=4)
    data = dict(plan=plan, vertices=dict(b_mp=b, b_pm=b, b_ov=channels[0][1]))
    (frame,) = wa.prepare(config, data, e, 2, eta, tuple(range(n)))
    shared = dict(
        eta=eta,
        channels=channels,
        mo_energy=e,
        ef=0.0,
        execution_plan=plan,
        occupation_sign=jnp.array([-1.0, -1.0, 1.0, 1.0, 1.0]),
        freqs=jnp.array([0.2, 0.6]),
        wts=jnp.array([0.05, 0.3]),
        ri_panel=ri.prepare_ri_panel(channels, eta),
        wac=config,
    )
    stack = dict(b_mp=left, b_pm=left, wmn_static=jnp.zeros((n, n)), wmn_p=jnp.zeros((n, 2, n)))
    return shared, stack, frame


def test_per_transfer_selective_repair_and_own_pole():
    cfg = gw.WAC(n_imag=6, n_real=6, verify=False, max_frequency=0.4)
    sh, st, frame = _case(cfg)
    x = sh["mo_energy"]
    weights = _static_residue_weights(x[:, None], x, 0.0, sh["occupation_sign"])
    values, use = wa.transfers(frame, abs(x[None, :] - x[:, None]), sh["eta"], cfg, weights)
    repair = (weights != 0) & ~use
    # The last row has one trusted transfer, one outside and an exact own pole.
    assert repair[4, 2] and use[4, 3] and use[4, 4]
    total = wa.sigma(x, sh, st, frame)
    direct = _batched_molecular_cd(x, sh, st, None)
    np.testing.assert_allclose(total, direct, atol=1.0e-10)


@pytest.mark.parametrize("method", ["thiele", "aaa"])
def test_posterior_value_and_slope_repair(method):
    cfg = gw.WAC(
        n_imag=6,
        n_real=8,
        approximant=method,
        supports=4,
        error_tol=1.0e-12,
        slope_tol=1.0e-11,
        verify=False,
        refine=2,
        moment=True,
    )

    def pair(t):
        sh, st, frame = _case(cfg, t)
        x = sh["mo_energy"] + t * jnp.arange(5) * 0.04 + 0.012
        return wa.sigma(x, sh, st, frame), _batched_molecular_cd(x, sh, st, None)

    for vals in jax.jit(lambda t: jax.jvp(pair, (t,), (1.0,)))(0.0):
        np.testing.assert_allclose(*vals, atol=1.0e-8, rtol=1.0e-8)


@pytest.mark.parametrize('method', ['aaa','thiele'])
def test_local_tail_gradient_and_single_transfer_rollback(method):
    cfg = gw.WAC(n_imag=6, n_real=8, approximant=method, supports=5, pieces=2,
                 verify=False, moment=True, max_frequency=.5,
                 error_tol=1.e-6, slope_tol=1.e-5)
    def loss(t):
        sh, st, frame = _case(cfg, t)
        x = sh['mo_energy'] + jnp.array([-.02, .01, .01, .01, .002])
        values = wa.sigma(x, sh, st, frame)
        return jnp.sum(values.real)
    value, tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,)))(0.)
    vjp = jax.jit(jax.grad(loss))(0.)
    assert jnp.isfinite(value)
    h = 1.e-4
    evaluate = jax.jit(loss)
    fd = (evaluate(h)-evaluate(-h))/(2*h)
    np.testing.assert_allclose(tangent,vjp,rtol=2.e-7,atol=2.e-9)
    np.testing.assert_allclose(tangent,fd,rtol=2.e-5,atol=1.e-8)


def test_invalid_parameters():
    for options in (dict(pieces=0),dict(pieces=4,n_real=6),dict(approximant="bad"),
                    dict(slope_tol=0),dict(error_tol=np.inf),dict(moment=1),
                    dict(approximant="aaa",supports=13,n_imag=4,n_real=6)):
        with pytest.raises(ValueError):
            gw.WAC(**options)


def test_retarded_batch_keeps_direct_four_center_repair(monkeypatch):
    from gradscf.gw import conventional
    from gradscf.gw.self_energy import _real_poles
    from gradscf.solvers import LinearSolverConfig

    plan = GWExecutionPlan(100., 0, 0, 1, 2, screening_config=LinearSolverConfig(method='gmres'),
                            retarded_config=gw.RetardedBatch(2))
    sh = dict(execution_plan=plan, channels=(), transition=dict(matrix=jnp.eye(1)*.01,
                                                                gap=jnp.array([.8])))
    row = jnp.ones((1, 1, 2))
    st = dict(c_left=row, c_right=row)
    def unexpected(*a, **kw):
        raise AssertionError("RetardedBatch must keep its original direct real-axis solve")
    monkeypatch.setattr(conventional, '_transition_solve', unexpected)
    actual = _real_poles(jnp.array([[.2, .4]]), jnp.array([[1., 0.]]), sh, st, .001)
    chi = 2*(1/(.2-.8+.002j)-1/(.2+.8))
    np.testing.assert_allclose(actual, [chi/(1-.01*chi)], atol=1.e-12)
