"""Tangential dRPA projections and independent checks for satellite roots."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _drpa, _local_drpa, _shifted_cd
from gradscf.gw._memory import GWExecutionPlan
from gradscf.gw._retarded import RetardedBatch
from gradscf.gw._graphical import GraphicalRoots


@pytest.mark.parametrize("degenerate", [False, True])
def test_target_transfer_moments_and_shift_derivative(degenerate):
    rng = np.random.default_rng(407)
    gap = jnp.asarray(rng.uniform(.15, 1.7, 31))
    vertex = jnp.asarray(rng.normal(size=(12, 31))*.16)
    rhs = jnp.asarray(rng.normal(size=(12, 3)))
    if degenerate:
        rhs = rhs.at[:, 1].set(rhs[:, 0]).at[:, 2].set(0.)
    shift = .61
    factors = [_drpa.charge_factor(gap, vertex, s) for s in (0., shift)]
    poles = _drpa.local_spectrum(gap, vertex, jnp.argsort(gap), 7, rhs, *factors, shift)
    a = jnp.diag(gap**2)+vertex.T@vertex
    c = vertex.T@rhs
    v = poles.amplitudes
    assert v.shape == (16, 3) and np.all(poles.omega > 0)
    np.testing.assert_allclose(v.T@v, c.T@c, rtol=1.e-11, atol=1.e-12)
    for s in (0., shift):
        dense = jnp.linalg.solve(a+s*jnp.eye(len(a)), c)
        y = v / (poles.omega[:, None]**2+s)
        np.testing.assert_allclose(v.T@y, c.T@dense, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(y.T@y, dense.T@dense, rtol=1.e-11, atol=1.e-12)


def test_real_interpolation_uses_spectral_width_and_ordered_directions():
    rng = np.random.default_rng(33)
    gap = jnp.linspace(.08, 1.4, 43)
    vertex = jnp.asarray(rng.normal(size=(15, 43))*.07)
    rhs = jnp.asarray(rng.normal(size=(15, 3)))
    peaks, energy = jnp.array([.91, .80, .94]), jnp.array([-.6, .2, .4])
    sign, eta = jnp.array([-1., 1., 1.]), .02
    static = _drpa.charge_factor(gap, vertex, 0.)
    inverse = jax.scipy.linalg.cho_solve((static, True), jnp.eye(15))
    order, extra, distance, ok = _local_drpa._interior_directions(
        gap, vertex, rhs, sign, energy, peaks, eta, inverse, 2)
    assert ok and extra.shape == (43, 12) and np.all(np.diff(distance) >= 0.)
    poles = _drpa.local_spectrum(gap, vertex, order, 8, rhs, static,
                                _drpa.charge_factor(gap, vertex, .4), .4, extra)
    a = jnp.diag(gap**2)+vertex.T@vertex
    for center in peaks:
        for i in [1, 2]:
            z = (center-energy[i]+1j*eta)**2
            c = vertex.T@rhs[:, i]
            expected = c@jnp.linalg.solve(a-z*jnp.eye(gap.size), c)
            observed = jnp.sum(poles.amplitudes[:, i]**2/(poles.omega**2-z))
            np.testing.assert_allclose(observed, expected, atol=1.e-9, rtol=1.e-9)


def test_sparse_satellite_refinement_retains_stable_row_and_avoids_full_matrix():
    # Two bright dRPA poles give three separated crossings with no Z > 0.5.
    gap = jnp.concatenate((jnp.array([.15, .39]), jnp.linspace(1., 4., 78)))
    omega = jnp.array([.22, .47])
    strength = jnp.sqrt(omega**2-gap[:2]**2)
    vertex = jnp.zeros((12, 80)).at[0, 0].set(strength[0]).at[1, 1].set(strength[1])
    b = jnp.zeros((2, 12, 1)).at[1, :2, 0].set(.11*jnp.sqrt(2*omega)/strength)
    energy, center = jnp.array([-.18]), jnp.array([-.6, -.6])
    plan = GWExecutionPlan(500., 0, 0, 1, 1, retarded_config=RetardedBatch(2))

    def run(v, b, ranks):
        channels = ((jnp.r_[0., gap], (v/(2*jnp.sqrt(gap)))[:, None, :], 2.),)
        sh = dict(execution_plan=plan, channels=channels, eta=.001)
        targets = ((energy, jnp.array([-1.]), center, center),)
        ctx, _ = _shifted_cd.prepare_cd(sh, dict(b_mp=b, b_pm=b), None,
                                       graphical=True, drpa_rank=ranks, targets=targets)
        return ctx["rank_grids"][0]

    grid, used, checked = jax.jit(lambda v, b: run(v, b, (16, 32, 64)))(vertex, b)
    assert np.all(grid.valid) and np.all(checked) and grid.weights[1, 0] < .5
    np.testing.assert_array_equal(used, [32, 19])
    full, _, _ = run(vertex, b, (16, 80))
    np.testing.assert_allclose(full.energy, grid.energy, atol=1.e-11)
    # With no third stage requested, preserve the existing two-rank rejection.
    short, _, _ = run(vertex, b, (16, 32))
    np.testing.assert_array_equal(short.valid, [True, False])


def test_low_weight_competitors_require_ordering_and_isolation():
    def root(weights):
        return GraphicalRoots(jnp.array([.17, .23, .28]), jnp.asarray(weights), jnp.int32(3),
                              jnp.array(True), jnp.full(3, .02), jnp.int32(123), jnp.int32(0))
    grid = root([.27, .063, .051])
    assert _local_drpa._agree_three(grid, grid, .001)
    assert not _local_drpa._agree_three(grid._replace(count=jnp.int32(4)), grid, .001)
    tied = grid._replace(weights=jnp.array([.27, .063, .051, .050]), count=jnp.int32(4))
    assert not _local_drpa._agree_three(tied, tied, .001)
    assert not _local_drpa._agree_three(grid, root([.27, .062, .061]), .001)
    assert not _local_drpa._agree_three(grid, grid._replace(energies=grid.energies+.002), .001)
    assert not _local_drpa._same_satellite(grid, grid._replace(valid=jnp.array(False)), .001)
