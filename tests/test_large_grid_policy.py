"""Large-molecule AO planning from shapes, plus a small differentiable quadrature."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import _memory
from gradscf.integrals.basis import CartesianAO, CartesianBasis
from gradscf.scf.execution import ExecutionPlan
from gradscf.scf.inputs import grid


def _shape(*dims):
    return jax.ShapeDtypeStruct(dims, np.float64)


def _basis(n):
    return SimpleNamespace(nao=n, ao_centers=_shape(n, 3), ao_exponents_padded=_shape(n, 5),
                           ao_coefficients_padded=_shape(n, 5))


@pytest.fixture
def planning(monkeypatch):
    monkeypatch.setattr(grid, "_GRID_AO_INPUT_CACHE", {})
    monkeypatch.setattr(_memory, "available_memory_bytes", lambda device=None: 80_000_000_000)
    monkeypatch.setattr(grid.AOGrid, "from_basis", lambda *a, **kw: SimpleNamespace(**kw))

    def plan(n, *, points=9_000_000, requested=0, mode="cpu", cycles=80, **kwargs):
        device = SimpleNamespace(platform=ExecutionPlan(mode).compute_device)
        monkeypatch.setattr(grid, "_grid_device", lambda _: device)
        return grid._streamed_grid(_basis(7075), _shape(points, 3), _shape(points),
            needs_ao_laplacian=False, grid_block_size=requested, grid_max_memory=None,
            scf_max_cycle=cycles, ao_transform=_shape(7075, n), **kwargs)
    return plan


@pytest.mark.parametrize("mode", ["cpu", "gpu", "hybrid"])
def test_full_tpm_grid_streams_within_budget(planning, mode):
    # The shell evaluator uses 7075 Cartesian components for 6706 physical AOs.
    auto = planning(6706, mode=mode, fixed_workspace_bytes=3_000_000_000)
    assert 0 < 4 * auto.block_size <= 6706
    assert auto.block_size % 64 == 0
    assert not auto.adaptive
    assert planning(6706, mode=mode, requested=2048).block_size == 2048
    with pytest.raises(ValueError, match="memory"):
        planning(6706, mode=mode, requested=-1)
    with pytest.raises(ValueError, match="memory"):
        planning(6706, mode=mode, fixed_workspace_bytes=48_000_000_000)


def test_large_grid_boundary_is_physical_ao_count(planning):
    assert planning(5000, points=100, cycles=4) is None
    assert planning(5001, points=100, cycles=4).block_size == 100
    assert planning(5001, points=100, cycles=4, requested=-1) is None


@pytest.mark.parametrize("history", [2, 6, 48])
def test_large_scf_iteration_limit_only_adds_scalar_history(history):
    def estimate(cycles):
        return grid._grid_resident_bytes(_basis(7075), _shape(9_000_000, 3), _shape(9_000_000),
            _shape(7075, 6706), scf_max_cycle=cycles, scf_history_matrices=history)

    assert 0 <= estimate(200) - estimate(20) <= 180 * 8 * 5
    assert estimate(20) >= {2: 32, 6: 64, 48: 256}[history] * 6706**2 * 8


def test_auto_stream_keeps_live_geometry_and_does_not_rematerialize(monkeypatch):
    monkeypatch.setattr(grid, "is_large_ao", lambda _: True)
    x = jnp.array([[.3, .1, .9], [.7, -.4, .2], [.11, .42, .15]])
    weights = jnp.asarray([.2, .5, .3])
    basis = CartesianBasis(aos=(CartesianAO(
        center=jnp.zeros(3), angular=(0, 0, 0), exponents=jnp.array([.5]),
        coefficients=jnp.array([1.])),))

    def observable(coords, requested):
        raw = grid._streamed_grid(basis, coords, weights, needs_ao_laplacian=False,
                                  grid_block_size=requested, grid_max_memory=None)
        assert grid.prepare_scf_grid(raw, max_memory=256.) is raw
        return raw.reduce(lambda acc, ao, grad, lapl, r, w: acc + w @ ao[:, 0]**2, 0., deriv=1)

    for requested in (0, 2):
        value, derivative = jax.jit(jax.value_and_grad(lambda q: observable(q, requested)))(x)
        if requested == 0:
            expected = value, derivative
        else:
            np.testing.assert_allclose(value, expected[0], rtol=1.e-12)
            np.testing.assert_allclose(derivative, expected[1], rtol=1.e-12)
            assert jnp.linalg.norm(derivative) > 1.e-4
