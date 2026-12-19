"""Molecular G0W0 branch selection across RI, four-center and spin drivers (FP64 Ha)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw, gto, scf


def _model():
    # The only coupled OV transition has gap 0.08 and RPA frequency 0.10 Ha.
    # Orbital 2 sees Sigma(w)=0.01/(w-0.20) and a static baseline of 0.05.
    # This is a mathematical root test only, without a physical filling check.
    energy = jnp.array([.02, .10, .24])
    b = np.sqrt((.10**2 - .08**2) / (4 * .08))
    a = np.sqrt(.01 * .10 / (2 * .08 * b**2))
    factors = jnp.array([[[0., b, 0.], [b, 0., a], [0., a, 0.]]])
    return dict(mo_energy=energy, mo_coeff=jnp.eye(3), nocc=1, df_factors=factors,
                fock_matrix=jnp.diag(energy), hcore_matrix=jnp.diag(jnp.array([.02, .10, .05])),
                density_matrix=jnp.diag(jnp.array([2., 0., 0.])), nw=64, eta=0., orbs=(2,))


def _spin_model():
    inputs = _model()
    inputs["density_matrix"] /= 2
    for name in ("mo_energy", "mo_coeff", "nocc", "density_matrix", "fock_matrix"):
        inputs[name] = (inputs[name], inputs[name])
    return inputs


def test_restricted_policy_continuation_and_implicit_response():
    inputs = _model()
    nearest = gw.g0w0_cd_restricted(**inputs, qp_solver="newton")
    np.testing.assert_allclose(nearest.mo_energy[2], .25, atol=1e-9)
    np.testing.assert_allclose(nearest.qp_weight[2], .2, atol=1e-9)
    # The continuation target takes precedence over the static branch preference.
    options = dict(qp_solver="newton", qp_policy="largest_weight", qp_tol=1e-10)
    tracked = gw.g0w0_cd_restricted(**inputs, **options, qp_initial=nearest.mo_energy)
    np.testing.assert_allclose(tracked.mo_energy[2], .25, atol=1e-9)

    def solve(shift):
        h = inputs["hcore_matrix"].at[2, 2].add(shift)
        return gw.g0w0_cd_restricted(**{**inputs, "hcore_matrix": h}, **options)

    def energy(shift):
        return solve(shift).mo_energy[2]

    value, tangent = jax.jvp(energy, (0.,), (1.,))
    gradient = jax.jit(jax.grad(energy))(0.)
    plus, minus = solve(1e-5), solve(-1e-5)
    continued = plus.qp_candidates.tracks(minus.qp_candidates, max_shift=2e-5)
    np.testing.assert_array_equal(continued, plus.qp_computed_mask)
    fd = (plus.mo_energy[2] - minus.mo_energy[2]) / 2e-5
    # A change in the static diagonal gives dE/dh = Z at this root.
    np.testing.assert_allclose(value, 0., atol=1e-9)
    np.testing.assert_allclose([tangent, gradient, fd], .8, atol=2e-8, rtol=0.)


@pytest.mark.parametrize("path", ["ri", "four_center", "unrestricted"])
def test_molecular_candidate_diagnostics_use_original_orbital_indices(path):
    driver, inputs = gw.g0w0_cd_restricted, _model()
    if path == "four_center":
        b = inputs.pop("df_factors")
        inputs["eri"] = jnp.einsum("Qij,Qkl->ijkl", b, b)
    elif path == "unrestricted":
        driver, inputs = gw.g0w0_cd_unrestricted, _spin_model()

    scan = gw.QPScan(half_width=.34, points=13, max_brackets=3)
    result = driver(**inputs, qp_solver="newton", qp_policy="largest_weight", qp_scan=scan)
    c = result.qp_candidates
    assert result.converged
    assert c.energies.shape == result.mo_energy.shape + (6 + scan.max_brackets,)
    np.testing.assert_array_equal(c.scanned, result.qp_computed_mask)
    np.testing.assert_array_equal(c.valid.sum(-1), result.qp_candidate_count)
    assert np.all(c.selected_index[..., :2] == -1)
    assert np.isnan(c.energies[..., :2, :]).all()
    assert np.all(result.qp_candidate_count[..., 2] == 2)
    assert np.all(c.selected_index[..., 2] >= 0)
    assert not np.any(c.ambiguous | c.truncated)
    for values, expected in ((c.energies, 0.), (c.weights, .8), (c.residuals, 0.)):
        selected = np.take_along_axis(np.asarray(values)[..., 2, :],
                                      np.asarray(c.selected_index)[..., 2, None], axis=-1)
        np.testing.assert_allclose(selected, expected, atol=1e-8, rtol=0.)
    np.testing.assert_allclose(result.mo_energy[..., 2], 0., atol=1e-9)


def test_open_shell_cd_forwards_selection_controls():
    fock = jnp.diag(jnp.array([-.9, -.4, .6]))
    options = dict(qp_solver="newton", qp_policy="largest_weight", qp_scan=gw.QPScan(points=5, max_brackets=2))
    args = (jnp.stack([fock, fock]), fock, .04 * _model()["df_factors"])
    result = gw.ro_gw_from_integrals(*args, ncore=1, nopen=1, **options)
    assert result.gw.converged and result.gw.qp_candidates.energies.shape == (2, 3, 8)
    with pytest.raises(ValueError, match="no CD"):
        gw.ro_gw_from_integrals(*args, ncore=1, nopen=1, frequency="poles", **options)


@pytest.mark.parametrize("driver,make", [
    (gw.g0w0_cd_restricted, _model), (gw.g0w0_cd_unrestricted, _spin_model),
])
def test_noniterative_modes_reject_branch_controls(driver, make):
    with pytest.raises(ValueError, match="qp_policy"):
        driver(**make(), qp_policy="unsupported")
    with pytest.raises(TypeError, match="qp_scan"):
        driver(**make(), qp_scan={})
    with pytest.raises(ValueError, match="nonlinear"):
        driver(**make(), qp_policy="largest_weight", linearized=True)
    with pytest.raises(ValueError, match="nonlinear"):
        driver(**make(), qp_scan=gw.QPScan(), evaluate_only=True)
    assert driver(**make(), evaluate_only=True).qp_candidates is None


@pytest.mark.parametrize("mf_type,driver", [(scf.RHF, gw.GW), (scf.UHF, gw.UGW)])
def test_facade_branch_controls_invalidate_cached_bse_inputs(mf_type, driver):
    mf = mf_type(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")).run()
    scan = gw.QPScan(points=5, max_brackets=2)
    obj = driver(mf, nw=8, qp_solver="newton", qp_policy="largest_weight", qp_scan=scan).run()
    assert obj.converged and obj.result.qp_candidates.energies.shape[-1] == 8
    obj.state_signature()
    obj.qp_policy = "nearest_on_shell"
    with pytest.raises(RuntimeError, match="changed"):
        obj.get_bse_inputs()
    obj.qp_policy = "largest_weight"
    obj.qp_scan = None
    with pytest.raises(RuntimeError, match="changed"):
        obj.get_bse_inputs()
    for controls in ({"qp_policy": "largest_weight"}, {"qp_scan": scan}):
        with pytest.raises(ValueError, match="outer"):
            driver(mf, method="evgw0", **controls).run()
