"""Real-axis dispatch, streaming and coupled molecular response."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _adaptive, _memory, _shifted_cd, g0w0
from test_gw_outer_response import _AD, _inputs, _open_shell_inputs
from test_shifted_cd import context
from test_spin_shifted_cd import _solve


@pytest.mark.parametrize("spectral", [False, True])
def test_bodipy_real_axis_uses_auxiliary_panels_without_global_projection(spectral):
    q, n, no = 1184, 231, 49
    def shape(*dims):
        return jax.ShapeDtypeStruct(dims, jnp.float64)

    plan = _memory.plan_gw(shape(q, n, n), shape(n, n), nocc=no, n_targets=n, n_g=n,
                          screening_shape=(no, n-no), nw=100, max_memory=22500,
                          retarded_config=gw.RetardedBatch(8))
    assert 1 < plan.ri_panel_size <= 256
    assert plan.resident_bytes + plan.working_bytes <= .8 * 22500e6

    # This budget can fit a full dRPA preconditioner. Explicitly cover
    # both its default dispatch and the bounded auxiliary inverse.
    if not spectral:
        plan = replace(plan, allow_spectral_ri=False)

    def prepare(e, ov, b):
        shared = dict(channels=((e, ov, 2.),), eta=.001, execution_plan=plan)
        sh, rows = _shifted_cd.prepare_cd(shared, dict(b_pm=b, b_mp=b), None, graphical=True)
        assert "shifted" not in sh and "shift_left" not in rows
        return sh["ri_panel"]

    state = jax.eval_shape(prepare, shape(n), shape(q, no, n-no), shape(n, q, n))
    assert state.vertices.shape == (q, no*(n-no))
    if spectral:
        omega, projection = state.inverse
        assert omega.shape == (no*(n-no),)
        assert projection.shape == (no*(n-no), q)
    else:
        assert state.inverse.shape == (q, q)
    assert _memory._ri_layout(q, no*(n-no), n*n, 1) == (0, 0)

    def predictor(x, ov, b):
        data = dict(plan=plan, vertices=dict(b_ov=ov, b_mp=b, b_pm=b))
        targets = tuple(range(n))
        matrix, pair, _ = _adaptive._inputs(data, x, targets, targets, targets[:no], targets[no:])
        _, weights = _adaptive._screen(x, matrix, pair, jnp.arange(no), jnp.arange(no, n), n)
        assert isinstance(weights, _adaptive._ProjectedWeights)
        return weights.row(0)

    one = jax.eval_shape(predictor, shape(n), shape(q, no, n-no), shape(q, n, n))
    assert one.shape == (no*(n-no), n)


@pytest.mark.parametrize("update", [False, True])
def test_streamed_adaptive_predictor_and_endpoint_response(monkeypatch, update):
    args = _inputs()

    def loss(t):
        run = dict(args, df_factors=args["df_factors"]*(1+t))
        r = gw.evgw_cd_restricted(**run, update_w=update, ev_solver="adaptive",
                                  differentiation=_AD, retarded_config=gw.RetardedBatch(2))
        return r.mo_energy @ jnp.array([.3, -.7])

    reference = jax.jit(jax.value_and_grad(loss))(0.)
    monkeypatch.setattr(_adaptive, "_stream_pairs", lambda *_: True)
    actual = jax.jit(jax.value_and_grad(loss))(0.)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, reference, atol=2.e-10, rtol=1.e-8)


def test_projected_weights_reproduce_ordered_rows_and_flagged_repairs():
    rng = np.random.default_rng(121)
    omega = jnp.array([.21, .73, 1.])
    b = jnp.asarray(rng.normal(size=(4, 2, 3))*.03)
    proj = jnp.asarray(rng.normal(size=(3, 4)))
    weights = _adaptive._ProjectedWeights(omega, proj, b)
    full = jnp.einsum("tq,qpg->ptg", proj, b)**2/(2*omega[None, :, None])
    x = jnp.array([-.32, .53])
    poles = jnp.array([-.72, .12, .86])+omega[:, None]*jnp.array([-1., 1., 1.])

    def evaluate(w):
        result = _adaptive._evaluate_rows(x, poles, w, .003**2)
        correction = _adaptive._repair(x, x, poles, w, .003**2, jnp.array([True, False]), .1)
        return (*result, correction)

    for a, b in zip(evaluate(weights), evaluate(full)):
        np.testing.assert_allclose(a, b, atol=1.e-13, rtol=1.e-12)


def test_small_diagonal_frame_preserves_dense_retarded_path():
    # The original 24-MO water evGW0 converges with direct real-axis solves.
    # A marginal product saving does not justify perturbing this DIIS path.
    plan = _memory.plan_gw(np.empty((113, 24, 24)), np.eye(24), nocc=5, n_targets=24,
                           n_g=24, screening_shape=(5, 19), nw=100, max_memory=22500,
                           retarded_config=gw.RetardedBatch(8))
    assert plan.ri_panel_size == 0 and plan.retarded_batch_size == 8


@pytest.mark.parametrize("four", [False, True])
def test_active_only_projection_preserves_ordered_derivatives(monkeypatch, four):
    def value(t):
        sh, rows = context(t, four)
        left = rows["c_left" if four else "b_pm"]
        right = rows["c_right" if four else "b_mp"]
        sh, rows = _shifted_cd.prepare_shifts(sh, rows, None)
        freq = jnp.array([.13, .25, .32])+t*.01
        y = _shifted_cd.projected_action(sh["shifted"], freq, rows.get("shift_right", right), sh["eta"])
        return jnp.sum(rows.get("shift_left", left)*y).real

    expected = jax.jit(jax.value_and_grad(value))(0.)
    monkeypatch.setattr(_shifted_cd, "_shift_layout", lambda *a, **kw: (3, False, 2048))
    actual = jax.jit(jax.value_and_grad(value))(0.)
    np.testing.assert_allclose(actual, expected, atol=2.e-10, rtol=1.e-9)


def _use_auxiliary(monkeypatch):
    monkeypatch.setattr(_memory, "_ri_layout", lambda *a, **kw: (3, 4096))
    monkeypatch.setattr(_shifted_cd, "_shift_layout", lambda *a, **kw: None)


def test_spin_graphical_roots_and_response_share_one_auxiliary_frame(monkeypatch):
    def loss(x):
        result = _solve(x)
        return .8*result.mo_energy[0, 1]-.3*result.mo_energy[1, 2]+.03*result.qp_weight[0, 1]

    x = jnp.zeros(6)
    expected = jax.jit(jax.value_and_grad(loss))(x)
    _use_auxiliary(monkeypatch)
    calls = []
    prepare = _shifted_cd.prepare_ri_panel

    def count(channels, eta):
        calls.append(len(channels))
        return prepare(channels, eta)

    def duplicate(_):
        raise AssertionError("The joint dRPA spectrum should already be available")

    monkeypatch.setattr("gradscf.gw._qp_anchor.drpa_eigh", duplicate)
    monkeypatch.setattr(_shifted_cd, "prepare_ri_panel", count)
    g0w0._run_ugw_numerics.clear_cache()
    actual = jax.jit(jax.value_and_grad(loss))(x)
    assert calls == [2]
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=1.e-10, rtol=1.e-8)


@pytest.mark.parametrize("spin,update", [(False, False), (False, True), (True, False)])
def test_ri_evgw_screening_response(monkeypatch, spin, update):
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    kw = _open_shell_inputs() if spin else _inputs()

    def loss(t):
        args = dict(kw, df_factors=kw["df_factors"]*(1.+t))
        result = driver(**args, update_w=update, differentiation=_AD,
                        retarded_config=gw.RetardedBatch(2))
        return result.mo_energy.ravel() @ jnp.linspace(-.5, .8, result.mo_energy.size)

    expected = jax.jit(jax.value_and_grad(loss))(0.)
    _use_auxiliary(monkeypatch)
    actual = jax.jit(jax.value_and_grad(loss))(0.)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=2.e-10, rtol=1.e-8)
