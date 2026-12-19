"""Public molecular QP defaults, local continuation and inactive solvers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, gw, scf
from test_conventional import model
from test_qp_policy_api import _spin_model


def _restricted():
    factors, inputs = model()
    return dict(inputs, df_factors=factors)


@pytest.mark.parametrize("driver,make", [
    (gw.g0w0_cd_restricted, _restricted),
    (gw.g0w0_cd_unrestricted, _spin_model),
])
def test_graphical_default_requires_positive_width_only_for_root_search(driver, make):
    inputs = dict(make(), eta=.001)
    result = driver(**inputs)
    assert result.converged and result.qp_graphical is not None
    assert result.qp_graphical.energies.shape[-1] == 4
    with pytest.raises(ValueError, match="qp_solver"):
        driver(**inputs, qp_solver="secant")
    for eta in (0., -.01, jnp.nan, .1j):
        with pytest.raises(ValueError, match="eta"):
            driver(**dict(inputs, eta=eta))
    for mode in ("linearized", "evaluate_only"):
        controls = dict(inputs, eta=0., **{mode: True})
        assert driver(**controls).qp_graphical is None
        with pytest.raises(ValueError, match="nonlinear"):
            driver(**controls, qp_solver="graphical")


def test_empty_graphical_window_never_falls_back_to_another_solver():
    inputs = _restricted()
    scan = gw.QPScan(half_width=1.e-8, points=33, max_brackets=2)
    solve = jax.jit(lambda eta: gw.g0w0_cd_restricted(**inputs, qp_scan=scan, eta=eta))
    for eta in (.001, 0.):
        result = solve(eta)
        requested = result.qp_computed_mask
        assert not result.converged and not result.converged_mask[requested].any()
        assert (result.qp_graphical.selected_index[requested] == -1).all()


def test_qp_initial_requests_local_newton_unless_solver_is_explicit():
    inputs = _restricted()
    seed = inputs["mo_energy"]
    result = gw.g0w0_cd_restricted(**inputs, qp_initial=seed)
    explicit = gw.g0w0_cd_restricted(**inputs, qp_solver="newton", qp_initial=seed)
    assert result.converged and result.qp_graphical is None
    np.testing.assert_allclose(result.mo_energy, explicit.mo_energy, atol=1.e-11, rtol=0.)
    with pytest.raises(ValueError, match="qp_initial"):
        gw.g0w0_cd_restricted(**inputs, qp_solver="graphical", qp_initial=seed)


@pytest.mark.parametrize("driver,mean_field", [(gw.GW, scf.RHF), (gw.UGW, scf.UHF)])
def test_graphical_default_is_single_shot_only(driver, mean_field):
    mf = mean_field(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")).run()
    with pytest.raises(ValueError, match="qp_solver"):
        driver(mf, qp_solver="secant")
    qp = driver(mf, nw=12).run()
    assert qp.qp_solver == "graphical" and qp.result.qp_graphical is not None
    assert driver(mf, method="evgw").qp_solver is None
    with pytest.raises(ValueError, match="outer"):
        driver(mf, method="evgw", qp_solver="graphical").run()
