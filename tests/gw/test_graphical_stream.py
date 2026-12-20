"""FP64 pole batches in the full graphical search, including BODIPY planning."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _graphical as grid


@pytest.mark.parametrize("size", [33, 64, 95])
def test_ragged_stream_matches_exhaustive_crossings(monkeypatch, size):
    # Include one-pole, full and nearly full prefixes. The first two lanes
    # isolate opposite ends of the input for both bounds and fine sampling.
    monkeypatch.setattr(grid, "_BATH_CHUNK", 128)
    rng = np.random.default_rng(323)
    poles = rng.uniform(-.8, .8, size)
    poles[-1] = .36
    vertices = np.zeros((4, size))
    vertices[0, -1] = .45
    vertices[1, 0] = .18
    vertices[2:] = .02 * rng.normal(size=(2, size))
    base = .011
    eta = .002
    options = (1., 4003, 4)
    scan = jax.jit(jax.vmap(lambda v: grid.graphical_root(
        jnp.array(base), 0., jnp.asarray(poles), v, eta, options, panel=4)))
    result = scan(vertices)
    x = np.linspace(-1., 1., options[1])
    dx = x[:, None]-poles
    for i, v in enumerate(vertices):
        f = x-base-(dx/(dx**2+eta**2))@(v*v)
        crossings = np.where((f[:-1] < 0.) & (f[1:] > 0.))[0]
        z = (x[1]-x[0])/np.diff(f)[crossings]
        roots = x[crossings]-z*f[crossings]
        top = np.argsort(-z)[:options[2]]
        assert result.count[i] == crossings.size and result.valid[i]
        np.testing.assert_allclose(result.energies[i, :len(top)], roots[top], atol=2.e-12, rtol=0.)
        np.testing.assert_allclose(result.weights[i, :len(top)], z[top], atol=2.e-12, rtol=1.e-9)
        assert np.isnan(result.energies[i, len(top):]).all()
        assert np.all(result.weights[i, len(top):] == 0.)
        for j, k in enumerate(top):
            radius = min(1.-abs(roots[k]), np.min(abs(np.delete(roots, k)-roots[k]), initial=np.inf)/2)
            np.testing.assert_allclose(result.radii[i, j], radius, atol=2.e-12, rtol=0.)


def test_two_level_bounds_match_single_pass_and_window_hits(monkeypatch):
    rng = np.random.default_rng(8521)
    d = jnp.array(rng.uniform(-1.2, 1.2, 423))
    v = jnp.array(rng.normal(size=(5, d.size)) * .011).at[:3].set(0.)
    # Empty, boundary and multi-root cases in one group, with a short last tile.
    bases = jnp.array([-2., -1., 1., 0., .3])

    def evaluate():
        return jax.jit(jax.vmap(lambda b, x: grid.graphical_root(
            b, 0., d, x, .001, (1., 4171, 4), panel=4)))(bases, v)

    dense = evaluate()
    monkeypatch.setattr(grid, "_BATH_CHUNK", 128)
    result = evaluate()
    assert not result.valid[0]
    np.testing.assert_array_equal(result.energy[1:3], [-1., 1.])
    for actual, expected in zip(result, dense):
        np.testing.assert_allclose(actual, expected, atol=2.e-11, rtol=1.e-10)


def test_bodipy_tile_planning_and_complete_grid_shape():
    # 49 occupied, 182 virtual, 231 internal and external orbitals.
    poles = 49*182*231
    targets, points, keep = 231, 40001, 4
    workspace = grid.grid_workspace(points, poles, targets, keep)
    assert workspace < 256 << 20
    assert grid.grid_layout(points, poles, targets, 0) == (1, 1)
    assert grid.grid_layout(points, poles, targets, 1 << 30) == (4, 4)
    # Compilation only traces shapes. No BODIPY spectrum is solved here.
    column = jax.ShapeDtypeStruct((poles,), jnp.float64)
    scan = jax.jit(lambda b, v: grid.graphical_root(
        jnp.array(.01), 0., b, v, .001, (1., points, keep)))
    temp = scan.lower(column, column).compile().memory_analysis().temp_size_in_bytes
    assert temp <= workspace
