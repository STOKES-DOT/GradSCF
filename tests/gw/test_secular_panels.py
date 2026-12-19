"""GPU interval panels, exercised explicitly on any available JAX device."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _qp_anchor as anchor


def _compare(bath, base, couplings, width):
    first = np.searchsorted(bath, bath)
    inputs = tuple(map(jnp.asarray, (base, bath, first, couplings)))

    def solve(size):
        lane = partial(anchor._dominant, panel_size=size)
        return jax.jit(jax.vmap(lane, in_axes=(0, None, None, 0)))(*inputs)

    reference, tiled = solve(1), solve(width)
    np.testing.assert_array_equal(tiled.valid, reference.valid)
    np.testing.assert_array_equal(tiled.intervals_solved, reference.intervals_solved)
    for key in ("energy", "weight", "weight_gap", "pole_gap", "residual"):
        np.testing.assert_allclose(getattr(tiled, key), getattr(reference, key),
                                   atol=1.e-11, rtol=1.e-11, equal_nan=True)
    return tiled


@pytest.mark.parametrize("width", [7, 64, 128])
def test_panels_match_first_certified_prefix_and_deflation(width):
    rng = np.random.default_rng(412)
    bath = np.linspace(-2., 2., 129)
    bath[21::3] = bath[20:-1:3]
    vertices = rng.normal(size=(8, bath.size)) * .07
    vertices[:, 2::5] = 0.
    vertices[0] *= 1.e-5
    vertices[-1] = 0.
    base = np.linspace(-2.7, 1.8, len(vertices))
    result = _compare(bath, base, vertices, width)
    assert result.valid.all()
    assert result.intervals_solved[0] == 1
    assert result.intervals_solved[-1] == 0
    assert result.intervals_solved.max() > 7


def test_last_partial_panel_and_tie_rejection():
    bath = np.arange(-32., 33.)
    vertices = np.zeros((4, len(bath)))
    vertices[0, 32] = .75
    vertices[1, 32] = .75
    vertices[2, 32] = .75
    result = _compare(bath, [0., .3, -.3, 1.], vertices, 32)
    np.testing.assert_array_equal(result.valid, [False, True, True, False])
    assert result.intervals_solved[0] == 2
    assert np.isnan(result.energy[0])


def test_panel_width_obeys_workspace_and_scratch_cap():
    size, aux, green = 240, 188, 38
    bath = size*green
    one = anchor.anchor_workspace(size, aux, green)
    eight = anchor.anchor_workspace(size, aux, green, panel_size=8)
    assert anchor._panel_width(bath, 0) == 1
    assert anchor._panel_width(bath, eight-one-1) < 8
    assert anchor._panel_width(bath, eight-one) == 8
    assert anchor._panel_width(127, 1 << 30) == 1
    assert anchor._panel_width(128, 1 << 30) > 1
    for size in (95, 240, 3000, 30000):
        bath = size*green
        one = anchor.anchor_workspace(size, aux, green)
        for spare in (1 << 20, 1 << 28, 1 << 32):
            width = anchor._panel_width(bath, spare)
            assert 1 <= width <= 128
            required = anchor.anchor_workspace(size, aux, green, panel_size=width)
            assert 0 <= required-one <= min(spare, 128 << 20)


def test_jitted_device_dispatch_selects_the_same_physical_anchors(monkeypatch):
    from gradscf.gw._memory import GWExecutionPlan

    # Force the CUDA branch on a CPU reference, independently of available
    # devices. This exercises the outer orbital map and the RPA eigensystem.
    rng = np.random.default_rng(311)
    energy = jnp.linspace(-1., 1., 9)
    b = jnp.asarray(rng.normal(size=(5, 9, 9))*.04)
    b = b + b.swapaxes(-1, -2)
    vertices = b.transpose(1, 0, 2)
    plan = GWExecutionPlan(128., 0, 0, 1, 1)

    def solve(b, vertices):
        shared = dict(channels=((energy, b[:, :3, 3:], 2.),), mo_energy=energy,
                      ef=0., execution_plan=plan)
        return anchor.secular_anchor(energy, shared, dict(b_mp=vertices, b_pm=vertices))

    original = jax.lax.platform_dependent
    default = jax.jit(solve)(b, vertices)
    calls = []
    def select(*args, **kw):
        if kw.get("default") is anchor._dominant:
            calls.append(True)
            return kw["cuda"](*args)
        return original(*args, **kw)

    monkeypatch.setattr(jax.lax, "platform_dependent", select)
    tiled = jax.jit(lambda b, v: solve(b, v))(b, vertices)
    assert calls and np.all(default.valid)
    np.testing.assert_array_equal(tiled.intervals_solved, default.intervals_solved)
    np.testing.assert_allclose(tiled.energy, default.energy, atol=1.e-11, rtol=0.)
