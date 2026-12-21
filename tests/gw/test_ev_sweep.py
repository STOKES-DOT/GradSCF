"""Frontier-ordered repairs for large fixed-screening predictors."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.gw import _adaptive as ev


def test_active_clusters_keep_ties_and_bad_slopes():
    # A doublet and a singleton contribute the same squared residual.
    groups = ev._TraceGroups(jnp.array([0, 0, 2, 3, 4]), jnp.array([2, 2, 1, 1, 1]))
    f = jnp.array([3., 4., 5., .01, .002])
    slope = jnp.array([1., 1., 1., 1., -1.])
    mask = ev._repair_mask(f, slope, groups)
    np.testing.assert_array_equal(mask, [True, True, True, False, True])
    np.testing.assert_array_equal(ev._repair_mask(0*f, slope, groups),
                                  [False, False, False, False, True])


def test_sweep_updates_internal_pole_before_outer_orbital():
    # Two virtual orbitals. The inner one moves by .02 Ha and the outer
    # one couples to it through a single pole. Permute orbital labels.
    for perm in ([0, 1, 2], [0, 2, 1]):
        ids = jnp.array(perm)
        x = jnp.array([-.6, .2, .52])[ids]
        base = jnp.array([-.6, .22, .52])[ids]
        signals = jnp.array([-1., 1., 1.])
        poles = (x + .25*signals)[None, :]
        w = jnp.zeros((3, 1, 3)).at[2, 0, 1].set(.001)[ids][:, :, ids]
        groups = ev._TraceGroups(jnp.arange(3), jnp.ones(3, dtype=int))

        def repair(x, w):
            return ev._repair(x, base, poles, w, 1.e-6, ids > 0, .09, groups=groups,
                              sweep=ev._sweep_order(x, signals, jnp.arange(3), groups))

        energy = jax.jit(repair)(x, w)[ids]
        d = energy[2]-energy[1]-.25
        np.testing.assert_allclose(energy[:2], [-.6, .22], atol=1.e-12)
        np.testing.assert_allclose(energy[2]-.52-.001*d/(d*d+1.e-6), 0., atol=1.e-11)


def test_selection_budget_keeps_exact_ties_without_hard_coded_levels():
    n = 32
    groups = ev._TraceGroups(jnp.arange(n), jnp.ones(n, dtype=int))
    power = jnp.linspace(1., 1.1, n).at[15].set(1.+1.6/31)
    mask = ev._repair_mask(jnp.sqrt(power), jnp.ones(n), groups)
    np.testing.assert_array_equal(mask, jnp.arange(n) >= 15)
    single = ev._repair_mask(power.at[3].set(40.), jnp.ones(n), groups)
    np.testing.assert_array_equal(single, jnp.arange(n) == 3)


def test_doublet_updates_together_and_never_shifts_the_other_spin():
    # The alpha doublet moves as one. Only the alpha outer level sees
    # its shifted G poles. The beta outer level sees its own bath.
    ids = jnp.arange(8).reshape(2, 4)
    x = jnp.tile(jnp.array([-.6, .2, .2, .52]), 2)
    signals = jnp.tile(jnp.array([-1., 1., 1., 1.]), (2, 1))
    poles = (x.reshape(2, 4)+.25*signals)[:, None, :]
    groups = ev._TraceGroups(jnp.array([0, 1, 1, 3, 4, 5, 5, 7]),
                             jnp.array([1, 2, 2, 1, 1, 2, 2, 1]))
    weights = jnp.zeros((8, 1, 4)).at[jnp.array([3, 7]), 0, 2].set(.001)
    mask = jnp.zeros(8, dtype=bool).at[jnp.array([2, 3, 7])].set(True)
    result = ev._repair(x, x.at[1:3].add(.02), poles, weights, 1.e-6, mask,
                        jnp.full_like(x, .09), groups=groups,
                        sweep=ev._sweep_order(x, signals, ids, groups))
    np.testing.assert_allclose(result[jnp.array([1, 2, 5, 6])], [.22, .22, .2, .2], atol=1.e-12)
    levels = result.reshape(2, 4)
    d = levels[:, 3]-levels[:, 2]-.25
    np.testing.assert_allclose(levels[:, 3]-.52-.001*d/(d*d+1.e-6), 0., atol=1.e-11)


def test_crowding_counts_groups_within_each_spin():
    ids = jnp.arange(36)
    groups = ev._TraceGroups(ids, jnp.ones_like(ids))
    # Sixteen in each channel still fit. Splitting a reference pair into
    # two rows cannot make it count twice in the repair budget.
    suspect = (ids % 18) < 16
    assert not ev._crowded(suspect, groups, 2)
    extra = suspect.at[16].set(True)
    assert ev._crowded(extra, groups, 2)
    paired = ev._TraceGroups(ids.at[16].set(15), groups.size.at[15:17].set(2))
    assert not ev._crowded(extra, paired, 2)


def test_inactive_sweep_keeps_the_common_bath():
    x = jnp.array([-.6, .2, .52])
    base = x.at[1].add(.02)
    signs = jnp.array([-1., 1., 1.])
    poles = (x+.25*signs)[None, :]
    weights = jnp.zeros((3, 1, 3)).at[2, 0, 1].set(.001)
    groups = ev._TraceGroups(jnp.arange(3), jnp.ones(3, dtype=int))
    args = x, base, poles, weights, 1.e-6, x > 0., .09
    ordinary = ev._repair(*args, groups=groups)
    disabled = ev._sweep_order(x, signs, jnp.arange(3), groups, enabled=False)
    np.testing.assert_array_equal(ev._repair(*args, groups=groups, sweep=disabled), ordinary)


def test_cold_predictor_only_limits_newton_steps_for_crowded_fixed_screen(monkeypatch):
    # An empty pole model has identity Jacobian. The ordinary trajectory
    # solves it in one step. For a crowded seed only the bounded step fits.
    n = 19
    rows = jnp.arange(n, dtype=jnp.int32)
    energy = -.2 + .05*rows
    signs = jnp.where(rows < 1, -1., 1.)
    monkeypatch.setattr(ev, "_stream_pairs", lambda *args: True)
    monkeypatch.setattr(ev, "_on_shell_start", lambda x, *args: (x, 0))

    def run(count, moving=False, limit=3):
        base = energy + .02*(rows >= n-count)
        return ev._predict(energy, base, energy, jnp.zeros((n-1, n-1)),
                           jnp.zeros((n-1, n*n)), rows, rows, rows[:1], rows[1:],
                           signs, moving, .001, limit, 1.e-10, 1)[0]

    ev._predict.clear_cache()
    try:
        np.testing.assert_allclose(run(16)[-1], energy[-1]+.02)
        np.testing.assert_allclose(run(17)[-1], energy[-1]+.004)
        np.testing.assert_allclose(run(17, moving=True)[-1], energy[-1]+.02)
        np.testing.assert_array_equal(run(17, limit=1), energy)
    finally:
        ev._predict.clear_cache()
