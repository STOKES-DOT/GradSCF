"""Physical finite-width CD with a shared lossless response preconditioner."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradscf.gw import _ri_panel as ri
from gradscf.gw._retarded import _panel_action


@pytest.mark.parametrize("spin", [False, True])
def test_pole_preconditioner_retains_derivatives(spin):
    v = jnp.asarray(np.random.default_rng(7).normal(size=(5, 2, 3)) * 0.17)
    e = jnp.array([-0.83, -0.34, 0.09, 0.43, 0.81])
    w = jnp.array([0.0, 0.37, 0.43, 0.71, 1.12, 2.0])
    rhs = jnp.asarray(np.random.default_rng(4).normal(size=(6, 5, 2)))

    def run(t, mode):
        ene = e + t * jnp.arange(5) * 0.003
        b = v * (1.0 + 0.06 * t)
        width = 0.003 * (1.0 + 0.09 * t)
        ch = ((ene, b, 2.0),)
        if spin:
            ch = ((ene, b, 1.0), (ene + 0.01, b * 0.8, 1.0))
        probes = w + t * 0.002
        values = rhs * (1.0 - 0.01 * t)
        if mode == 0:
            return _panel_action(probes, values, ch, width)
        state = ri.spectral_panel(ri.prepare_ri_panel(ch, width))
        return ri.ri_action(state, probes, values, maxiter=0 if mode == 2 else 192)

    def loss(t, mode):
        y = run(t, mode)
        return jnp.sum(y.real**2 + 0.7 * y.imag**2)

    def check(t, mode):
        return jax.jvp(lambda x: run(x, mode), (t,), (1.0,)), jax.grad(lambda x: loss(x, mode))(t)

    check = jax.jit(check, static_argnums=1)
    ref = check(0.0, 0)
    for mode in [1, 2]:
        y = check(0.0, mode)
        for a, b in zip(jax.tree.leaves(y), jax.tree.leaves(ref)):
            np.testing.assert_allclose(a, b, rtol=2.0e-9, atol=2.0e-9)


def test_spectral_cost_and_budget():
    from gradscf.gw._memory import GWExecutionPlan

    plan = GWExecutionPlan(22500.0, 1903572272, 14696073216, 1, 7623, ri_panel_size=256)
    assert ri.spectral_fits(plan, 1184, 8918, 231**2)
    assert not ri.spectral_fits(replace(plan, allow_spectral_ri=False), 1184, 8918, 231**2)
    assert not ri.spectral_fits(plan, 1184, 8918, 231)
    assert not ri.spectral_fits(plan, 1184, 30000, 231**2)


@pytest.mark.parametrize("spin", [False, True])
def test_shared_poles_used_in_predictor_and_physical_cd(monkeypatch, spin):
    from gradscf import gw
    from gradscf.gw import _adaptive, _memory
    from test_gw_outer_response import _inputs, _open_shell_inputs, _AD

    kw = _open_shell_inputs() if spin else _inputs()
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    # Select the panel planner on both CPU and GPU even for this tiny model.
    options = dict(
        differentiation=_AD,
        ev_solver="adaptive",
        update_w=False,
        retarded_config=gw.RetardedBatch(4),
    )
    b = kw.pop("df_factors")

    def loss(t):
        out = driver(**kw, df_factors=b * (1.0 + t), **options)
        return jnp.sum(out.mo_energy**2)

    ref = jax.jit(jax.value_and_grad(loss))(0.0)
    monkeypatch.setattr(_memory, "_ri_layout", lambda *a, **k: (4, 8192))
    monkeypatch.setattr(_adaptive, "_stream_pairs", lambda *a: True)
    monkeypatch.setattr(ri, "spectral_fits", lambda *a: True)
    state = []
    old = ri.spectral_panel

    def seen(*a, **kw):
        state.append(1)
        return old(*a, **kw)

    monkeypatch.setattr(ri, "spectral_panel", seen)
    observed = jax.jit(jax.value_and_grad(lambda t: loss(t)))(0.0)
    assert state
    np.testing.assert_allclose(observed, ref, rtol=1.0e-8, atol=1.0e-10)
