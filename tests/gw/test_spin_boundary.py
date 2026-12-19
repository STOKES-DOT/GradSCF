"""One-sided molecular spin spectra retain their Green poles and fixed filling."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, gw, scf
from test_gw_outer_response import _AD, _inputs


def _spin_inputs(occupations):
    energies = tuple(jnp.array([-.6, .7]) if no == 1 else jnp.array([-.39, .31])
                     for no in occupations)
    densities = tuple(jnp.diag(1.*(jnp.arange(2) < no)) for no in occupations)
    return dict(mo_energy=energies, mo_coeff=(jnp.eye(2), jnp.eye(2)), nocc=occupations,
                density_matrix=densities, df_factors=_inputs()["df_factors"])


def _both_routes(inputs, **options):
    """Use exact products of the same factors for an independent four-center check."""
    ri = gw.g0w0_cd_unrestricted(**inputs, **options)
    direct = inputs.copy()
    b = direct.pop("df_factors")
    direct["eri"] = jnp.einsum("Qij,Qkl->ijkl", b, b)
    four = gw.g0w0_cd_unrestricted(**direct, **options)
    assert ri.converged and four.converged
    np.testing.assert_allclose(four.mo_energy, ri.mo_energy, atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(four.qp_weight, ri.qp_weight, atol=2.e-10, rtol=0.)
    return ri


@pytest.mark.parametrize("occupations", [(1, 0), (2, 1)])
def test_one_sided_spin_obeys_the_single_active_transition_pole_formula(occupations):
    inputs = _spin_inputs(occupations)
    result = _both_routes(inputs, nw=100, eta=1.e-5, qp_tol=1.e-11)
    # One active spin gives a scalar dRPA problem, independent of the
    # levels of the empty/full spin. Both spins contribute external G poles.
    factors = inputs["df_factors"]
    gap = 1.3
    omega = jnp.sqrt(gap**2 + 2*gap*jnp.sum(factors[:, 0, 1]**2))
    projections = jnp.einsum("Q,Qpm->pm", factors[:, 0, 1], factors)
    residues = gap/omega * projections**2
    for spin, no in enumerate(occupations):
        sign = jnp.where(jnp.arange(2) < no, -1., 1.)
        bath = inputs["mo_energy"][spin] + sign*omega
        delta = result.mo_energy[spin, :, None]-bath[None, :]
        expected = jnp.sum(residues/delta, axis=1)
        weight = 1/(1+jnp.sum(residues/delta**2, axis=1))
        # Compare finite-width CD to the isolated zero-width limit.
        np.testing.assert_allclose(result.sigma_qp.real[spin], expected, atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(result.qp_weight[spin], weight, atol=2.e-8, rtol=0.)


@pytest.mark.parametrize("occupations", [(2, 0), (0, 0), (2, 2)])
def test_no_particle_hole_pairs_have_zero_correlation_and_unit_weights(occupations):
    inputs = _spin_inputs(occupations)
    result = _both_routes(inputs, nw=8, qp_tol=1.e-11)
    np.testing.assert_allclose(result.mo_energy, inputs["mo_energy"], atol=1.e-12)
    np.testing.assert_allclose(result.sigma_qp, 0., atol=1.e-12)
    np.testing.assert_allclose(result.qp_weight, 1., atol=1.e-12)


@pytest.mark.parametrize("update_w", [False, True])
def test_empty_spin_responds_to_active_spin_under_self_consistency(update_w):
    inputs = _spin_inputs((1, 0))
    ea, eb = inputs["mo_energy"]

    def beta_level(t, config):
        args = dict(inputs, mo_energy=(ea.at[1].add(t), eb))
        result = gw.evgw_cd_unrestricted(**args, nw=24, eta=.003, max_iter=40,
            tol=1.e-11, update_w=update_w, differentiation=config)
        return result.mo_energy[1, 1]

    loss = lambda t: beta_level(t, _AD)
    reverse = jax.jit(jax.grad(loss))(0.)
    tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,))[1])(0.)
    assert abs(reverse) > 1.e-6
    np.testing.assert_allclose(reverse, tangent, atol=1.e-10, rtol=1.e-8)
    h = 1.e-4
    fd = (beta_level(h, None)-beta_level(-h, None))/(2*h)
    np.testing.assert_allclose(reverse, fd, atol=2.e-8, rtol=2.e-5)


def test_empty_spin_does_not_hide_nonfinite_poles_or_inverted_active_gap():
    inputs = _spin_inputs((1, 0))
    a, b = inputs["mo_energy"]
    for poles in ((a[::-1], b), (a, b.at[0].set(jnp.nan))):
        with pytest.raises(Exception, match="occupation gap"):
            out = gw.g0w0_cd_unrestricted(**inputs, mo_energy_poles=poles, nw=8)
            jax.block_until_ready(out)


def test_h2_plus_empty_beta_still_has_screened_particle_addition_poles():
    mol = gto.M(atom="H 0 0 0; H 0 0 2.", unit="Bohr", basis="sto-3g", charge=1, spin=1)
    mf = scf.UHF(mol, init_guess="hcore", conv_tol=1.e-12).density_fit("weigend").run()
    assert mf.converged and not np.any(mf.mo_occ[1])
    for method in ("g0w0", "evgw0", "evgw"):
        qp = gw.UGW(mf, method=method, nw=40, max_cycle=100,
                    conv_tol=1.e-9).density_fit("weigend").run()
        assert qp.converged and qp.result.qp_computed_mask.all()
        assert np.all(np.isfinite(qp.mo_energy)) and np.all(np.asarray(qp.result.qp_weight) > 0.)
        assert np.linalg.norm(qp.result.sigma_qp[1]) > 1.e-3
