"""Only a converged physical CD endpoint can supply evGW derivatives."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw._adaptive import _on_shell_start, _repair
from test_gw_outer_response import _inputs, _AD


@pytest.mark.parametrize("four", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_corrected_adaptive_root_and_moving_w_response(four, update):
    p = _inputs()
    b = p.pop("df_factors")

    def run(t, mode):
        v = b*(1.+.15*t)
        src = (dict(eri=jnp.einsum("Pij,Pkl->ijkl", v, v)) if four
               else dict(df_factors=v))
        x = p["mo_energy"].at[0].add(t*.1)
        return gw.evgw_cd_restricted(**dict(p, mo_energy=x), **src,
            eta=.008, update_w=update, ev_solver=mode,
            differentiation=_AD if mode == "adaptive" else None)

    def loss(t, mode="adaptive"):
        return run(t,mode).mo_energy @ jnp.array([.3,-.7])

    result = jax.jit(lambda t: run(t, "adaptive"))(0.)
    assert result.converged and result.qp_computed_mask.all()
    assert result.ev_iterations.cd_steps > 0
    assert result.ev_iterations.initial_cd_residual >= jnp.max(jnp.abs(result.qp_residual))
    np.testing.assert_allclose(result.mo_energy,run(0.,"standard").mo_energy,atol=3.e-11,rtol=0.)
    assert jnp.max(jnp.abs(result.qp_residual)) < p["tol"]
    assert jnp.all(result.qp_weight > 0.)
    step=1.e-4
    fd = (loss(step,"standard")-loss(-step,"standard"))/(2*step)
    grad = jax.jit(jax.grad(loss))(0.)
    tangent = jax.jit(lambda t: jax.jvp(loss,(t,),(1.,))[1])(0.)
    np.testing.assert_allclose(grad,tangent,atol=1.e-9,rtol=1.e-8)
    np.testing.assert_allclose(grad,fd,atol=1.e-8,rtol=1.e-6)


def test_on_shell_history_keeps_frozen_levels_and_best_tested_iterate():
    x = jnp.array([-.5, .4])
    rows = jnp.array([1])
    def seed(evaluate, limit):
        return _on_shell_start(x, x, rows, evaluate, 1, limit, 1.e-10)

    constant = lambda y: jnp.array([.1])
    warm, used = seed(constant, 1)
    assert used == 0
    np.testing.assert_array_equal(warm, x)
    improved, used = seed(constant, 8)
    assert 1 < used < 8
    np.testing.assert_allclose(improved, [-.5, .5], atol=1.e-9, rtol=0.)
    # A worse iterate cannot displace the tested initial state.
    rejected, used = seed(lambda y: .1 + 3*(y[rows]-x[rows]), 3)
    assert used == 2
    np.testing.assert_array_equal(rejected, x)


def test_single_pole_repair_only_changes_flagged_spectrum():
    x = jnp.array([.03,.03])
    base = jnp.array([.01,.01])
    result = jax.jit(_repair)(x,base,jnp.zeros((1,1)),jnp.full((2,1,1),.001),
                              .001**2,jnp.array([True,False]),.12)
    assert result[1]==x[1] and result[0]>x[0]
    np.testing.assert_allclose(result[0]-.01-.001*result[0]/(result[0]**2+.001**2),
                               0.,atol=1.e-9)


def test_adaptive_freezes_only_unrequested_outputs_and_checks_controls():
    kw = dict(_inputs(), orbs=(0,), ev_solver="adaptive")
    solve = lambda t: gw.evgw_cd_restricted(**dict(kw,mo_energy=kw["mo_energy"].at[1].add(t)),
                                             differentiation=_AD)
    r = solve(0.)
    np.testing.assert_array_equal(r.qp_computed_mask,[True,False])
    np.testing.assert_allclose(jax.jacfwd(lambda t: solve(t).mo_energy)(0.)[1],1.,atol=1.e-9)
    with pytest.raises(ValueError,match="DIIS"):
        gw.evgw_cd_restricted(**kw,diis_space=3)
    with pytest.raises(ValueError,match="eta"):
        gw.evgw_cd_restricted(**kw,eta=0.)
    with pytest.raises((ArithmeticError, jax.errors.JaxRuntimeError),match="convergence"):
        gw.evgw_cd_restricted(**dict(kw,max_iter=1))


def test_empty_window_with_compiled_facade_and_live_inputs():
    from gradscf import scf, gto
    from gradscf.gw import rgw

    rgw._compiled_ev.clear_cache()
    values = []
    for distance in (.74, .79):
        mf = scf.RHF(gto.M(atom=f"H 0 0 0; H 0 0 {distance}",basis="sto-3g")).run()
        calc = gw.GW(mf, method="evgw", nw=12, ev_solver="adaptive",
                     screening_virtual=[]).conventional().run()
        assert calc.converged and calc.result.ev_iterations.predictor_steps == 0
        values.append(float(calc.mo_energy[0]))
    assert abs(values[0]-values[1]) > 1.e-4
    assert rgw._compiled_ev._cache_size() == 1


def test_converged_warm_start_is_checked_without_a_new_branch_search():
    p = dict(_inputs(), ev_solver="adaptive")
    first = gw.evgw_cd_restricted(**p)
    again = gw.evgw_cd_restricted(**p, initial_guess=first.mo_energy)
    assert again.converged and again.ev_iterations.cd_steps == 1
    assert not again.ev_iterations.repaired.any()
    np.testing.assert_array_equal(first.mo_energy,again.mo_energy)


def test_invalid_endpoint_cannot_report_global_convergence():
    from gradscf.gw.evgw import _converged_result
    bad = gw.GWResult(mo_energy=jnp.array([-.5,.4]), mo_coeff=jnp.eye(2),
                      converged=True, qp_residual=jnp.array([0.,.01]))
    with pytest.raises((ArithmeticError,jax.errors.JaxRuntimeError),match="endpoint"):
        _converged_result(bad,jnp.ones(2,bool),1.e-7,True)
