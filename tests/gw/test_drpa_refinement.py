"""Rank agreement, explicit exact rescue and stopped numerical decisions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _adaptive, _drpa, _shifted_cd
from gradscf.gw._graphical import GraphicalRoots
from test_projected_drpa import _molecule, _AD
from test_spin_shifted_cd import _solve


@pytest.mark.parametrize("bad", [(), (2,), (2, 2), (4, 3), (False, 3), (2, 9), (1, 2.)])
def test_rank_sequence_rejects_invalid_schedules(bad):
    with pytest.raises(ValueError, match="drpa_rank"):
        gw.g0w0_cd_restricted(**_molecule(0.), drpa_rank=bad)


@pytest.mark.parametrize("equal", [False, True])
def test_rational_blocks_match_transfer_and_its_derivative(equal):
    t, q, low = 27, 3, 2
    gap = jnp.ones(t) if equal else jnp.linspace(.1, 3.1, t)
    v = jnp.array(np.random.default_rng(410).normal(size=(q, t))*.1)
    shifts, factors = _drpa._rational_blocks(gap[low:]**2, 2)
    assert jnp.all(jnp.isfinite(factors))
    if not equal:
        assert shifts[0] != shifts[1]
    spectrum = _drpa.projected_spectrum(gap, v, 4*q+low)
    assert jnp.all(spectrum.omega > 0)
    h = jnp.diag(gap**2)+v.T@v
    a = spectrum.amplitudes
    np.testing.assert_allclose(a.T@a, v@v.T, atol=1.e-12)
    for s in (0., *shifts):
        x = jnp.linalg.solve(h + s*jnp.eye(t), v.T)
        y = a / (s+spectrum.omega[:, None]**2)
        np.testing.assert_allclose(a.T@y, v@x, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(y.T@y, x.T@x, rtol=1.e-11, atol=1.e-12)


def test_peak_agreement_rejects_same_slot_on_a_different_branch():
    def candidates(energy, weight=.8, runner=.1, radius=.1):
        return GraphicalRoots(jnp.array([[energy, .5]]), jnp.array([[weight, runner]]),
                              jnp.array([2]), jnp.array([True]), jnp.array([[radius, .1]]),
                              jnp.array([80]), jnp.array([0]))
    def accepted(x, y):
        return bool(_shifted_cd._same_peak(x, y, .001)[0])

    ref = candidates(.1)
    assert accepted(ref, candidates(.1001, weight=.81))
    assert not accepted(ref, candidates(.102))
    assert not accepted(ref, candidates(.1, weight=.6))
    assert not accepted(ref, candidates(.1, runner=.79))
    assert not accepted(ref, candidates(.1, radius=.001))
    assert not accepted(candidates(.1, weight=.4), candidates(.1, weight=.4))


def test_only_unresolved_rows_use_explicit_dense_rescue(monkeypatch):
    # Different order from the internal Green levels. The checked estimate
    # should be restored to the original MO indices even under jit.
    orbs = (5, 1, 3)
    def run(ranks):
        return jax.jit(lambda t: gw.g0w0_cd_restricted(
            **_molecule(t), orbs=orbs, drpa_rank=ranks, qp_tol=1.e-11))(0.)

    ref = run(None)
    monkeypatch.setattr(_shifted_cd, "_same_peak",
                        lambda old, new, eta: jnp.array([True, False, True]))
    reject = run((3, 5))
    assert not reject.converged
    assert not reject.qp_branch_valid[1]
    assert not reject.converged_mask[1]
    assert reject.qp_graphical.selected_index[1] == -1
    corrected = run((3, 5, 8))
    assert corrected.converged
    np.testing.assert_array_equal(corrected.drpa_used, [-1, 8, -1, 5, -1, 5])
    np.testing.assert_allclose(corrected.mo_energy, ref.mo_energy, atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(corrected.qp_graphical.energies[1], ref.qp_graphical.energies[1],
                               rtol=0., atol=1.e-12, equal_nan=True)


@pytest.mark.parametrize("drift", [.0001, .1])
def test_coupled_refinement_checks_whole_spectrum_and_never_splices(drift):
    def predict(rank):
        x = jnp.array([-.8, .4-drift if rank == 2 else .4])
        return x, jnp.int32(2), jnp.zeros(2, bool), jnp.eye(2), jnp.array(True)

    def solve(pred):
        x = pred[0]
        x = x.at[1].set(jnp.where(x[1] < .4, .3, .4))
        return x, jnp.array(1.e-12), pred[3], jnp.array(3), jnp.array(.01)

    def run(ranks):
        return _adaptive._check_ranks(predict, solve, ranks, 6, .001, 1.e-8)

    _, delta, ok, _, info = run((2, 4))
    assert not ok and delta > .09
    # Skip both physical solves for clearly separated predictors.
    assert info.cd_steps == (0 if drift > .002 else 6)
    x, _, done, _, info = run((2, 4, 6))
    assert done and info.rank_used == 6 and info.cd_steps == (3 if drift > .002 else 9)
    np.testing.assert_array_equal(x, [-.8, .4])


@pytest.mark.parametrize("method", ["g0w0", "ugw", "evgw0", "evgw"])
def test_checked_dyson_response_matches_full_on_same_branch(method):
    def loss(t, checked):
        if method == "ugw":
            r = _solve(jnp.full(6, t), drpa_rank=(2, 3, 4) if checked else None)
        else:
            ranks = (3, 5, 8) if checked else None
            if method == "g0w0":
                r = gw.g0w0_cd_restricted(**_molecule(t), drpa_rank=ranks, qp_tol=1.e-11)
            else:
                r = gw.evgw_cd_restricted(**_molecule(t), drpa_rank=ranks, ev_solver="adaptive",
                    update_w=method == "evgw", max_iter=40, tol=1.e-10, differentiation=_AD)
        value = r.mo_energy.ravel() @ jnp.linspace(-.4, .6, r.mo_energy.size)
        return jnp.where(r.converged, value, jnp.nan)
    checked = lambda t: loss(t, True)
    actual = jax.jit(jax.value_and_grad(checked))(0.)
    expected = jax.jit(jax.value_and_grad(lambda t: loss(t, False)))(0.)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1.e-9, rtol=2.e-8)
    tangent = jax.jit(lambda x: jax.jvp(checked, (x,), (1.,))[1])(0.)
    np.testing.assert_allclose(tangent, actual[1], atol=1.e-10, rtol=2.e-8)
