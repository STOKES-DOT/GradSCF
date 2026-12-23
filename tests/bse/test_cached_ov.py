"""One-panel direct BSE screening in a moving electronic geometry."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse
from gradscf.bse import kernel
from gradscf.gw.screened import build_static_screening
from test_full import independent_blocks, model
from test_unrestricted import model as spin_model, oracle


def _inputs(singlet):
    if singlet is None:
        e, l, _ = spin_model()
        return e, e, l, bse.make_bse_space(4, (2, 1))
    qp, e, l, _ = model()
    return qp, e, l, bse.make_bse_space(5, 2)


@pytest.mark.parametrize("singlet", [True, False, None])
def test_single_panel_screens_once_per_channel(monkeypatch, singlet):
    qp, e, l, space = _inputs(singlet)
    state = build_static_screening(e, l, occupied=space.occupied, virtual=space.virtual)
    if singlet is None:
        _, a, b = oracle(e, l, space.nocc)
        panels = [4, 3]
    else:
        a, b = independent_blocks(qp, e, l, singlet)
        panels = [6]
    calls = []
    screen = kernel.apply_static_screening

    def record(state, values):
        if values.ndim == 2:
            calls.append(values.shape[1])
        return screen(state, values)

    monkeypatch.setattr(kernel, "apply_static_screening", record)
    ops = bse.build_bse_operators(qp, l, space, state, singlet=singlet, block_size=max(panels))
    assert calls == panels

    def forbidden(*args):
        raise AssertionError("No dielectric solves inside a cached BSE action")

    monkeypatch.setattr(kernel, "apply_static_screening", forbidden)
    monkeypatch.setattr(kernel, "solve_static_screening", forbidden)
    for op, expected in zip(ops, (a, b)):
        np.testing.assert_allclose(op.diagonal, np.diag(expected), atol=2.e-13, rtol=0.)
        for width in (1, 5):
            x = jnp.arange(space.size * width, dtype=e.dtype).reshape(space.size, width)
            np.testing.assert_allclose(op.apply(x), expected @ x, atol=2.e-12, rtol=0.)


@pytest.mark.parametrize("singlet", [True, False, None])
def test_live_cached_panel_matches_streamed_jvp_and_vjp(singlet):
    qp, e, l, space = _inputs(singlet)
    x = jnp.asarray(np.random.default_rng(23).normal(size=(space.size, 4)))

    def loss(t, block):
        levels, factors = e*(1-.02*t), l*(1+.15*t)
        state = build_static_screening(levels, factors, occupied=space.occupied, virtual=space.virtual)
        _, b = bse.build_bse_operators(qp, factors, space, state, singlet=singlet, block_size=block)
        return jnp.sum(b.apply(x)**2) + jnp.sum(b.apply(x[:, 0])**2)

    live = lambda t: loss(t, space.size)
    streamed = lambda t: loss(t, 1)
    value, grad = jax.jit(jax.value_and_grad(live))(0.)
    reference = jax.jit(jax.value_and_grad(streamed))(0.)
    assert abs(grad) > 1.e-8
    np.testing.assert_allclose((value, grad), reference, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(jax.jvp(live, (0.,), (1.,))[1], grad, atol=2.e-12, rtol=0.)
