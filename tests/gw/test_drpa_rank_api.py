"""Opt-in ranks select numerical RI predictors, never a different CD model."""
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _adaptive, _shifted_cd, rgw
from gradscf.solvers import LinearSolverConfig
from test_facade_resolvent import _metadata_reference
from test_qp_policy_api import _model, _spin_model


@pytest.fixture
def projected_ranks(monkeypatch):
    """Trace the numerical projection, including the common two-spin frame."""
    ranks = []
    project = _shifted_cd.projected_spectrum

    def trace(gap, vertex, rank):
        ranks.append((gap.size, rank))
        return project(gap, vertex, rank)

    for module in (_shifted_cd, _adaptive):
        monkeypatch.setattr(module, "projected_spectrum", trace)
    return ranks


@pytest.mark.parametrize("driver,model", [
    (gw.g0w0_cd_restricted, _model),
    (gw.g0w0_cd_unrestricted, _spin_model),
])
def test_graphical_rank_one_preserves_single_bright_transition(driver, model, projected_ranks):
    # Both spin channels couple to the same auxiliary direction.
    inputs = dict(model(), eta=.001, nw=31)
    full = driver(**inputs, drpa_rank=4)
    with pytest.warns(RuntimeWarning, match="quasiparticle branch"):
        reduced = driver(**inputs, drpa_rank=1)
    assert full.drpa_rank is None and reduced.drpa_rank == 1
    assert projected_ranks == [(2 if model is _model else 4, 1)]
    assert full.converged and reduced.converged
    np.testing.assert_array_equal(reduced.qp_graphical.selected_index, full.qp_graphical.selected_index)
    np.testing.assert_allclose(reduced.mo_energy, full.mo_energy, rtol=0., atol=1.e-10)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_rank_requires_positive_static_integer(bad):
    with pytest.raises(ValueError, match="drpa_rank"):
        gw.g0w0_cd_restricted(**dict(_model(), eta=.001), drpa_rank=bad)


@pytest.mark.parametrize("options", [
    dict(qp_solver="newton"), dict(evaluate_only=True), dict(linearized=True),
    dict(resolvent_expansion=True), dict(df_factors=None), dict(df_factors=1.j),
    dict(screening_config=LinearSolverConfig(method="gmres")),
    dict(retarded_config=LinearSolverConfig(method="gmres")),
])
def test_rank_requires_selected_graphical_ri(options):
    for driver, model in ((gw.g0w0_cd_restricted, _model), (gw.g0w0_cd_unrestricted, _spin_model)):
        with pytest.raises(ValueError, match="drpa_rank"):
            driver(**dict(model(), eta=.001, drpa_rank=1, **options))


@pytest.mark.parametrize("update_w", [False, True])
def test_adaptive_rank_is_static_and_only_applies_to_the_predictor(update_w, projected_ranks):
    inputs = _model()
    inputs.update(drpa_rank=1, update_w=update_w, eta=.008, nw=31, tol=1.e-9,
                  hcore_matrix=inputs["fock_matrix"], df_factors=.05*inputs["df_factors"])
    with pytest.raises(ValueError, match="drpa_rank"):
        gw.evgw_cd_restricted(**inputs)
    with pytest.raises(ValueError, match="drpa_rank"):
        gw.evgw_cd_restricted(**dict(inputs, df_factors=None, ev_solver="adaptive"))
    result = rgw._compiled_ev(**inputs, ev_solver="adaptive")
    assert projected_ranks and set(projected_ranks) == {(2, 1)}
    assert result.converged and result.ev_iterations.cd_steps > 0
    assert result.drpa_rank == 1


def test_facade_disables_automatic_resolvent_and_rejects_unsupported_paths(monkeypatch):
    mf = _metadata_reference(4, 2, "cpu")

    def check_inputs(**kwargs):
        assert kwargs["drpa_rank"] == 2 and not kwargs["resolvent_expansion"]
        return gw.GWResult(mo_energy=mf.mo_energy, mo_coeff=mf.mo_coeff, converged=True)

    monkeypatch.setattr(rgw, "_run_g0w0_numerics", check_inputs)
    model = gw.GW(mf, drpa_rank=2).run()
    model.drpa_rank = 1
    with pytest.raises(RuntimeError, match="changed"):
        model.state_signature()
    for factory in (gw.GW, gw.UGW):
        with pytest.raises(ValueError, match="drpa_rank"):
            factory(mf, drpa_rank=1).conventional().run()
        with pytest.raises(ValueError, match="drpa_rank"):
            factory(mf, drpa_rank=1, method="evgw").run()
