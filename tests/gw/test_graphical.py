"""Grid crossing ranks, analytical screening bounds and live CD correction."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import qp
from gradscf.gw._graphical import graphical_root, grid_layout, GraphicalRoots
from test_conventional import model
from test_gw_qp import _context


@pytest.mark.parametrize("points", [39, 257, 2087, 40001])
def test_lorentzian_envelope_recovers_all_crossings(points):
    rng = np.random.default_rng(123)
    bath = rng.uniform(-.7, .8, 47)
    vertices = rng.normal(size=47) * .03
    grid = np.linspace(-1., 1., points)
    eta = .003
    delta = grid[:, None]-bath
    residual = grid-.02-(delta/(delta**2+eta**2))@(vertices**2)
    hit = np.where((residual[:-1] < 0.) & (residual[1:] > 0.))[0]
    z = 2./(points-1)/np.diff(residual)[hit]
    indices = np.argsort(-z)[:4]
    expected = grid[hit]-residual[hit]*z
    actual = jax.jit(lambda b, v: graphical_root(
        jnp.array(.02), 0., b, v, eta, (1., points, 4)))(bath, vertices)
    assert actual.valid and actual.count == len(hit)
    n = len(indices)
    np.testing.assert_allclose(actual.energies[:n], expected[indices], rtol=0., atol=2.e-12)
    np.testing.assert_allclose(actual.weights[:n], z[indices], rtol=1.e-9, atol=1.e-12)
    assert np.isnan(actual.energies[n:]).all() and (actual.weights[n:] == 0.).all()
    if points == 40001:
        assert actual.intervals_scanned < points//2


def test_parallel_tiles_preserve_ragged_orbitals_grid_and_rank_order():
    # Exercise the CUDA layout on any JAX backend, including the short
    # final orbital group, partially filled tiles and a no-root lane.
    rng = np.random.default_rng(501)
    bath = jnp.array(rng.uniform(-.9, .9, 58))
    vertices = jnp.array(rng.normal(size=(7, 58)) * .03).at[0].set(0.)
    base = jnp.array([2., .04, .05, -.12, .33, .1, -.59])
    grid = (1., 2087, 4)
    assert grid_layout(grid[1], bath.size, base.size, 0) == (1, 1)
    assert grid_layout(grid[1], bath.size, base.size, 1 << 28) == (4, 4)

    def run(group, panel):
        def one(row):
            x, v = row
            return graphical_root(x, 0., bath, v, .003, grid, panel=panel)
        return jax.lax.map(one, (base, vertices), batch_size=group)
    serial, parallel = run(None, 1), run(4, 4)
    assert not parallel.valid[0] and parallel.count[0] == 0
    assert jnp.any(parallel.count > grid[-1])
    for actual, expected in zip(parallel, serial):
        np.testing.assert_allclose(actual, expected, atol=2.e-11, rtol=1.e-10)


def test_grid_nodes_window_endpoints_ties_and_missing_crossings():
    def single(base, coupling=0., eta=.002):
        return graphical_root(jnp.array(float(base)), 0., jnp.zeros(1),
                              jnp.array([coupling]), eta, (1., 1001, 4))

    for x in (-1., 0., 1.):
        result = single(x)
        assert result.valid and result.count == 1
        assert result.energy == x
    assert not single(1.01).valid
    assert not single(0., eta=0.).valid
    tied = single(0., .4)
    assert tied.count == 2 and not tied.valid


@pytest.mark.parametrize("four", [False, True])
def test_graphical_cd_response_and_window(four):
    b, kw = model()

    def evaluate(t, mode="implicit"):
        factors = b*(1+t)
        src = (dict(eri=jnp.einsum("Pij,Pkl->ijkl", factors, factors)) if four
               else dict(df_factors=factors))
        return gw.g0w0_cd_restricted(**kw, **src, qp_solver="graphical",
            qp_scan=gw.QPScan(half_width=.5, points=257, max_brackets=3),
            eta=.01, diff_mode=mode, retarded_config=gw.RetardedBatch(2))

    q = jax.jit(evaluate)(0.)
    assert q.converged and q.qp_anchor is None
    grid = q.qp_graphical
    assert grid.energies.shape == (4,3)
    np.testing.assert_array_equal(grid.selected_index, [-1, 0, 0, -1])
    assert jnp.max(jnp.abs(q.qp_residual)) < 1.e-10
    loss = lambda t: evaluate(t).mo_energy[1:3].sum()
    _, tangent = jax.jvp(loss, (0.,), (1.,))
    vjp = jax.jit(jax.grad(loss))(0.)
    h = 1.e-4
    fd = (loss(h)-loss(-h))/(2*h)
    np.testing.assert_allclose(tangent, vjp, atol=1.e-9, rtol=1.e-7)
    np.testing.assert_allclose(vjp, fd, atol=1.e-8, rtol=1.e-6)
    if not four:
        explicit = jax.jit(jax.grad(lambda t: evaluate(t, "explicit").mo_energy[1:3].sum()))(0.)
        np.testing.assert_allclose(vjp, explicit, atol=1.e-8, rtol=1.e-6)


def test_unrestricted_grid_preserves_spin_and_global_orbital_indices():
    from test_qp_policy_api import _spin_model

    inputs = dict(_spin_model(), eta=.001, qp_solver="graphical")
    result = gw.g0w0_cd_unrestricted(**inputs)
    assert result.converged
    grid = result.qp_graphical
    assert grid.energies.shape == (2, 3, 4)
    np.testing.assert_array_equal(grid.selected_index, [[-1, -1, 0]]*2)
    assert (grid.count[:, 2] >= 2).all()
    np.testing.assert_allclose(result.mo_energy[0], result.mo_energy[1], atol=1.e-12)


def test_grid_checks_controls_and_workspace_before_search():
    shared, stacked = _context()
    def solve(**kwargs):
        e = jnp.array([.1])
        return qp.solve_qp_batch(e, jnp.zeros_like(e), shared, stacked, occupied=e<0,
                                 method="graphical", **kwargs)
    with pytest.raises(ValueError, match="graphical.*max_memory"):
        solve(max_memory=.1)
    with pytest.raises(ValueError, match="fixed"):
        solve(root_scan=gw.QPScan(adaptive=True), policy="largest_weight")
    with pytest.raises(ValueError, match="qp_initial"):
        solve(initial_guess=jnp.array([.2]))


def test_only_failed_target_tries_next_rank(monkeypatch):
    shared, stacked = _context()
    anchors = GraphicalRoots(jnp.array([[.1, .4], [.3, .7]]), jnp.ones((2,2)),
        jnp.array([2,2]), jnp.ones(2, bool), jnp.full((2,2), .1), jnp.array([2,2]),
        jnp.zeros(2, jnp.int32))
    monkeypatch.setattr(qp, "secular_anchor", lambda *a, **k: anchors)
    monkeypatch.setattr(qp, "sigma_cd_batch", lambda x, *a, **k: jnp.zeros_like(x))
    def solve(e):
        return qp.solve_qp_batch(e, jnp.zeros_like(e), shared,
            jax.tree.map(lambda x: jnp.repeat(x, 2, axis=0), stacked), occupied=e<0,
            method="graphical", return_diagnostics=True)
    e = jnp.array([.4, .3])
    x, ok, diag = jax.jit(solve)(e)
    assert ok.all()
    np.testing.assert_array_equal(diag.anchor.selected_index, [1, 0])
    np.testing.assert_allclose(jax.grad(lambda y: solve(y)[0].sum())(e), jnp.ones_like(x))
    _, valid, failed = solve(jnp.array([.9, .3]))
    assert not valid[0] and failed.anchor.valid[0]
    assert failed.anchor.selected_index[0] == -1 and jnp.isnan(failed.anchor.energy[0])
    assert failed.candidates.scanned.all()


def test_cached_self_energy_and_weight_have_live_branch_derivatives(monkeypatch):
    # A nonlinear, complex self-energy has independent parameter and
    # frequency dependence. Its moving-root derivative includes both.
    shared, stacked = _context()
    x = jnp.array([.17])
    def sigma(w, sh, rows, **kwargs):
        t = sh["perturbation"]
        return .12*w**2+t*w + 1j*(t+.03*w**2)
    monkeypatch.setattr(qp, "sigma_cd_batch", sigma)

    def observables(t, replay=False):
        sh = dict(shared, perturbation=t)
        w, ok, d = qp.solve_qp_batch(x, jnp.zeros_like(x), sh, stacked, occupied=x<0,
            tol=1.e-12, return_diagnostics=True, diff_mode="explicit" if replay else "implicit",
            root_scan=gw.QPScan(points=129, half_width=.5))
        value, slope = d.cd_point
        return jnp.stack([w[0], value.real[0], value.imag[0], d.weight[0], slope[0]])

    t = .021
    value, tangent = jax.jvp(observables, (t,), (1.,))
    w, _, _, z, slope = value
    np.testing.assert_allclose(slope, 1.-.24*w-t, atol=1.e-13, rtol=0.)
    dw = w*z
    expected = jnp.array([dw, dw, 1.+.06*w*dw, z**2*(1.+.24*dw), -1.-.24*dw])
    np.testing.assert_allclose(tangent, expected, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(jax.jit(jax.jacrev(observables))(t), expected, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(observables(t, True), value, atol=1.e-12, rtol=0.)


def test_default_cd_batch_is_bounded_and_respects_explicit_screening(monkeypatch):
    from types import SimpleNamespace
    from gradscf import _memory
    from gradscf.gw.g0w0 import _graphical_batch

    for name in ("cpu", "gpu"):
        monkeypatch.setattr(_memory, "array_device", lambda *a: SimpleNamespace(platform=name))
        for nmo, width in ((2, 2), (10, 8), (24, 16), (38, 32), (320, 32)):
            batch = _graphical_batch("graphical", np.empty((2, nmo)), None)
            assert batch == (gw.RetardedBatch(width) if name == "gpu" else None)
        assert _graphical_batch("newton", None, None) is None
        assert _graphical_batch("graphical", None, object()) is None
