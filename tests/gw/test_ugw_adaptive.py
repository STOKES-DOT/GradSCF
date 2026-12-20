"""Coupled adaptive evGW/evGW0 for unequal and empty spin sectors (FP64 Ha)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, gw, io, scf
from gradscf.gw import ugw
from test_gw_outer_response import _AD, _inputs as restricted
from test_spin_boundary import _spin_inputs
from test_ugw_program_reuse import _inputs


@pytest.mark.parametrize("update_w", [False, True])
def test_frozen_alpha_level_drives_live_beta_response(update_w):
    # W0 remains dependent on the reference even when beta is empty.
    d = _inputs(1.5) if update_w else dict(_spin_inputs((1, 0)), nw=24, orbs=(1,))
    ea, eb = d["mo_energy"]

    def solve(x, adaptive):
        p = dict(d, mo_energy=(ea.at[0].add(x), eb))
        if adaptive:
            p.update(ev_solver="adaptive", differentiation=_AD, response_preconditioner=True)
        return gw.evgw_cd_unrestricted(**p, update_w=update_w, eta=.008, max_iter=50, tol=1.e-11)

    def loss(x):
        return solve(x, True).mo_energy[1, -1]

    result = jax.jit(lambda x: solve(x, True))(0.)
    assert result.converged and result.ev_iterations.cd_steps > 0
    np.testing.assert_array_equal(result.qp_computed_mask, [[False]+[True]*(ea.size-1)]*2)
    np.testing.assert_array_equal(result.mo_energy[:, 0], [ea[0], eb[0]])
    np.testing.assert_array_equal(result.screening_energy,
                                  result.mo_energy if update_w else jnp.stack((ea, eb)))
    np.testing.assert_allclose(result.mo_energy, solve(0., False).mo_energy, atol=3.e-11, rtol=0.)
    grad = jax.jit(jax.grad(loss))(0.)
    tangent = jax.jit(lambda x: jax.jvp(loss, (x,), (1.,))[1])(0.)
    step = 1.e-4
    fd = (solve(step, False).mo_energy[1, -1] - solve(-step, False).mo_energy[1, -1])/(2*step)
    assert abs(grad) > 1.e-5
    np.testing.assert_allclose(grad, tangent, rtol=1.e-8, atol=1.e-10)
    np.testing.assert_allclose(grad, fd, rtol=2.e-5, atol=2.e-8)


def test_adaptive_four_center_closed_shell_limit():
    p = restricted()
    ref = gw.evgw_cd_restricted(**p, ev_solver="adaptive")
    b = p.pop("df_factors")
    p["density_matrix"] *= .5
    for field in ("mo_energy", "mo_coeff", "density_matrix", "fock_matrix", "nocc"):
        p[field] = (p[field], p[field])
    eri = jnp.einsum("Qij,Qkl->ijkl", b, b)
    result = gw.evgw_cd_unrestricted(**p, eri=eri, ev_solver="adaptive")
    assert result.converged and result.qp_computed_mask.all()
    np.testing.assert_allclose(result.mo_energy, jnp.stack([ref.mo_energy]*2), atol=3.e-11, rtol=0.)


def test_ugw_facade_reuses_program_with_live_inputs_and_records_adaptive_steps(tmp_path):
    ugw._compiled_uev.clear_cache()
    values = []
    for distance in (2., 2.1):
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {distance}", unit="Bohr", basis="sto-3g", charge=1, spin=1)
        mf = scf.UHF(mol, init_guess="hcore", conv_tol=1.e-12).density_fit("weigend").run()
        model = gw.UGW(mf, method="evgw0", ev_solver="adaptive", nw=24,
                       max_cycle=60, conv_tol=1.e-9)
        with io.record(None, save="none", verbose=0):
            model.run(orbs=[1, 0])
        assert model.converged and model.get_bse_inputs()["qp_computed_mask"].all()
        history = model.iteration_history
        assert history["residual_norm"][0] < model.conv_tol
        assert history["cd_steps"][0] == model.result.ev_iterations.cd_steps
        values.append(float(model.mo_energy[1, 1]))
    assert abs(values[0]-values[1]) > 1.e-5
    assert ugw._compiled_uev._cache_size() == 1
    model.ev_solver = "standard"
    with pytest.raises(RuntimeError, match="changed"):
        model.state_signature()
    model.ev_solver = "adaptive"
    with pytest.raises(ValueError, match="checkpoint"):
        model.run(progress_file=tmp_path/"ev.h5")
    with pytest.raises(ValueError, match="ev_solver"):
        gw.UGW(mf, ev_solver="adaptive").run()
    with pytest.raises(ValueError, match="drpa_rank"):
        gw.UGW(mf, method="evgw", ev_solver="adaptive", drpa_rank=1).run()


@pytest.mark.parametrize("kwargs,message", [
    (dict(ev_solver="other"), "ev_solver"),
    (dict(diis_space=4), "DIIS"),
    (dict(eta=0.), "eta"),
])
def test_adaptive_control_validation(kwargs, message):
    controls = dict(_inputs(), ev_solver="adaptive")
    controls.update(kwargs)
    with pytest.raises(ValueError, match=message):
        gw.evgw_cd_unrestricted(**controls)
