"""Unrestricted CD must share programs, never physical inputs between solves."""
import weakref

import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import evgw, g0w0, integrals


def _inputs(scale=1.):
    return dict(
        mo_energy=(jnp.array([-.8, -.35, .7]), jnp.array([-.7, .3, .85])),
        mo_coeff=(jnp.eye(3), jnp.eye(3)), nocc=(2, 1), nw=8, orbs=(1, 2),
        df_factors=scale*jnp.array([[.16, .04, .12, .06, -.03, .13],
                                    [.05, -.03, .09, .07, .02, .08]]),
        density_matrix=(jnp.diag(jnp.array([1., 1., 0.])),
                        jnp.diag(jnp.array([1., 0., 0.]))))


@pytest.mark.parametrize("method", ["g0w0", "evgw0", "evgw"])
def test_new_frames_reuse_programs_and_refresh_vertices(method, monkeypatch):
    traces, frames, projections = [], [], []
    solve, prepare, screen = g0w0._qp_loop, integrals.prepare_selected_factors, evgw._screen_unrestricted

    def counted_solve(**kw):
        traces.append(kw["nocc"])
        return solve(**kw)

    def counted_prepare(*args, **kw):
        frames.append(kw["nocc"])
        return prepare(*args, **kw)

    def counted_screen(*args):
        projections.append(1)
        return screen(*args)

    monkeypatch.setattr(integrals, "prepare_selected_factors", counted_prepare)
    monkeypatch.setattr(g0w0, "_qp_loop", counted_solve)
    monkeypatch.setattr(evgw, "_screen_unrestricted", counted_screen)

    def run(scale):
        if method == "g0w0":
            return g0w0.g0w0_cd_unrestricted(**_inputs(scale))
        return evgw.evgw_cd_unrestricted(**_inputs(scale), update_w=method == "evgw",
                                         tol=1e-10, max_iter=40)

    programs = (g0w0._run_ugw_numerics, g0w0._run_ugw_residual)
    for program in programs:
        program.clear_cache()
    first, changed = run(1.), run(1.3)
    assert bool(first.converged) and bool(changed.converged)
    assert frames == [2, 1, 2, 1]
    assert traces == [2, 1] * (1 if method == "g0w0" else 2)
    assert len(projections) == (2 if method == "evgw0" else 0)
    assert np.max(np.abs(changed.mo_energy-first.mo_energy)) > 1e-6
    np.testing.assert_array_equal(changed.qp_computed_mask, [[False, True, True]]*2)
    np.testing.assert_array_equal(changed.mo_energy[:, 0], first.mo_energy[:, 0])
    for program in programs:
        program.clear_cache()
    fresh = run(1.3)
    np.testing.assert_allclose(fresh.mo_energy, changed.mo_energy, rtol=0., atol=1e-12)
    np.testing.assert_allclose(fresh.qp_weight, changed.qp_weight, rtol=0., atol=1e-12)


def test_evgw_budget_checked_before_preparation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Insufficient memory must fail before AO to MO transformation")

    monkeypatch.setattr(integrals, "prepare_selected_factors", forbidden)
    with pytest.raises(ValueError, match="memory budget"):
        evgw.evgw_cd_unrestricted(**_inputs(), max_memory=1., reserved_bytes=1_000_000)


def test_live_ugw_bse_factors_respect_limits_and_source_freshness():
    from gradscf import gto, gw, scf

    mol = gto.M(atom="H 0 0 -.41; H 0 0 .41; H 2.95 0 .17", unit="Angstrom",
                basis="sto-3g", spin=1)
    mf = scf.UHF(mol, init_guess="hcore").density_fit("weigend").run()
    model = gw.UGW(mf, nw=8).run()
    snapshot = model.get_bse_inputs()
    factors = snapshot["mo_factors"]
    assert model.get_bse_inputs()["mo_factors"] is factors
    expected = jnp.stack([g0w0._mo_factors(model._ao_factors, c) for c in model.mo_coeff])
    np.testing.assert_allclose(factors, expected, atol=1e-12, rtol=0.)
    with pytest.raises(ValueError, match="max_factor_elements"):
        model.get_bse_inputs(max_factor_elements=factors.size-1)
    with pytest.raises(ValueError, match="max_aux"):
        model.get_bse_inputs(max_aux=factors.shape[1]-1)
    model.eta *= 1.1
    with pytest.raises(RuntimeError, match="changed"):
        model.get_bse_inputs()
    model.run()
    updated = model.get_bse_inputs()["mo_factors"]
    assert updated is not factors
    live = weakref.ref(updated)
    del updated
    assert live() is None
