"""Independent CD shifts may finish at different COCG iterations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _ri_panel as ri
from gradscf.gw._retarded import _panel_action


def _probe(t, spin=False):
    # Single-component inputs converge after one step at t=0. Two
    # multi-component probes (one per RHS index) require all four.
    e = jnp.array([-.3, .2, .4, .6, .8]) * (1.+.04*t)
    ov = jnp.diag(jnp.array([.2, .35, .41, .3]))[:, None, :]
    ov = ov + t*jnp.arange(16).reshape(4, 1, 4)*.002
    channels = ((e, ov, 2.),)
    if spin:
        channels = ((e, ov, 1.), (e[:4]*1.02, ov[:, :, :3]*.7, 1.))
    w = jnp.linspace(.1, .9, 32) + t*.03
    b = jnp.ones((32, 4, 2)).at[:, 1:, :].set(0.)
    b = b.at[2, :, 1].set(1.).at[-1, :, 0].set(.6)
    return w, b + .02*t, channels, .04+.01*t


def test_sparse_cocg_tail_reduces_operator_columns(monkeypatch):
    # Record the widths of actual dielectric products, including the final
    # full residual test. Compaction must preserve the remaining iterates.
    widths = []
    monkeypatch.setattr(ri, "_compact", lambda _: True)
    original = ri._matvec

    def record(v, d, x):
        jax.debug.callback(lambda width: widths.append(int(width)), x.shape[1], ordered=True)
        return original(v, d, x)

    monkeypatch.setattr(ri, "_matvec", record)
    freq, rhs, channels, eta = _probe(0.)
    state = ri.prepare_ri_panel(channels, eta)
    result = jax.jit(ri.ri_action)(state, freq, rhs)
    jax.block_until_ready(result)
    jax.effects_barrier()
    assert widths[0] == widths[-1] == 64
    assert len(widths) >= 5 and max(widths[1:-1]) <= 16
    np.testing.assert_allclose(result, _panel_action(freq, rhs, channels, eta), atol=2.e-11)


@pytest.mark.parametrize("spin", [False, True])
def test_active_tail_and_lu_repair_preserve_implicit_response(spin, monkeypatch):
    monkeypatch.setattr(ri, "_compact", lambda _: True)
    def check(t, cap):
        w, b, channels, eta = _probe(t, spin)
        if cap is None:
            y = _panel_action(w, b, channels, eta)
        else:
            y = ri.ri_action(ri.prepare_ri_panel(channels, eta), w, b, maxiter=cap)
        return jnp.sum((y.real-.7*y.imag)**2)

    def derivatives(t, budget):
        return jax.jvp(jax.value_and_grad(lambda a: check(a, budget)), (t,), (1.,))

    run = jax.jit(derivatives, static_argnums=1)
    reference = run(0., None)
    for budget in (2, 8):
        np.testing.assert_allclose(run(0., budget), reference, atol=2.e-9, rtol=1.e-9)
