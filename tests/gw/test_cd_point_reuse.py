"""Check shared self-energy probes and the single-width shifted frame."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import g0w0
from gradscf.gw._retarded import _panel_action
from gradscf.gw._shifted_cd import prepare_shifts, shifted_action
from test_shifted_cd import context


def _probe(t, linearized):
    e = jnp.array([-.74, -.31, .6])
    poles = e + jnp.array([.025, -.01, .015])*(1+t)
    b = jnp.arange(18.).reshape(2, 3, 3)*.006*(1+.1*t)
    return g0w0._qp_loop(
        mo_energy=poles, e_mf=e, b_mn=b, channels=((poles, b[:, :2, 2:], 2.),),
        wmn=jnp.full((2, 3, 3), -.001), freqs=jnp.array([.12, .74]),
        wts=jnp.array([.2, .6]), ef=0., eta=.02, delta_v=jnp.array([-.02, .03, -.01]),
        nocc=2, orbs=(0, 1, 2), diff_mode="implicit", linearized=linearized,
        evaluate_only=not linearized, return_weight=True)


@pytest.mark.parametrize("linearized", [False, True])
def test_fixed_frequency_probe_shares_value_and_slope(monkeypatch, linearized):
    def loss(t):
        energy, sigma, _, _, residual, weight = _probe(t, linearized)
        return jnp.sum(energy+.1*sigma.real+.2*sigma.imag+residual+.4*weight)

    def split(w, shared, stacked):
        zero = jnp.zeros_like(w)
        return (g0w0.sigma_cd_batch(w, shared, stacked),
                g0w0._df_dw_batch(w, zero, zero, shared, stacked))

    expected = jax.jit(jax.value_and_grad(loss))(0.)
    tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,))[1])(0.)
    np.testing.assert_allclose(tangent, expected[1], rtol=1.e-9, atol=1.e-12)
    with monkeypatch.context() as patch:
        patch.setattr(g0w0, "_cd_point", split)
        actual = jax.jit(jax.value_and_grad(loss))(0.)
    np.testing.assert_allclose(expected, actual, rtol=1.e-9, atol=1.e-12)


def test_residual_only_drops_unused_frequency_slope(monkeypatch):
    point = g0w0._cd_point
    observed = []

    def logged(w, shared, stacked):
        value, slope = point(w, shared, stacked)
        def record(x):
            observed.append(True)
            return x
        slope = jax.pure_callback(record, jax.ShapeDtypeStruct(slope.shape, slope.dtype), slope)
        return value, slope

    monkeypatch.setattr(g0w0, "_cd_point", logged)
    jax.jit(lambda t: _probe(t, False)[4])(0.).block_until_ready()
    assert not observed
    jax.jit(lambda t: _probe(t, False)[5])(0.).block_until_ready()
    assert observed == [True]


def test_single_width_shift_reuses_values_but_keeps_live_operator():
    def loss(t, direct):
        sh, rows = context(t, False, spin=True)
        sh["execution_plan"] = replace(sh["execution_plan"], spectral_frame=True,
                                       spectral_width=True)
        freq = jnp.array([.7, .7, 1.3])+1j*sh["eta"]
        if direct:
            y = _panel_action(freq, rows["b_mp"], sh["channels"], 0.)
            left = rows["b_pm"]
        else:
            frame, (projected, _) = prepare_shifts(sh, (rows, rows), None)
            state = frame["shifted"]
            y = shifted_action(state, freq, projected["shift_right"], 0.)
            left = projected["shift_left"]
        return jnp.sum(left*y).real

    def evaluate(direct):
        f = lambda t: loss(t, direct)
        return jax.jit(jax.value_and_grad(f))(0.), jax.jit(lambda t: jax.jvp(f, (t,), (1.,))[1])(0.)

    (value, grad), tangent = evaluate(False)
    (ref, derivative), _ = evaluate(True)
    np.testing.assert_allclose([value, grad, tangent], [ref, derivative, derivative],
                               rtol=1.e-8, atol=1.e-10)
