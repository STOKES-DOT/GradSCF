"""Check SCF state reuse in H2/STO-3G workflows on the CPU in float64.

Grid level 0 and a small frequency grid exercise assembly and convergence.
Basis, frequency and derivative convergence are tested separately.
"""
import jax
import numpy as np
import pytest


def _mean_field(mode):
    from gradscf import dft, gto, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", unit="Angstrom", cart=True)
    cls = getattr(scf if mode.endswith("hf") else dft, mode.upper())
    kwargs = {"xc": "pbe"} if mode.endswith("ks") else {}
    return cls(
        mol, conv_tol=1e-11, conv_tol_density=1e-10, conv_tol_grad=1e-9,
        max_cycle=100, grids_level=0, max_memory=4096., execution_device="cpu",
        jk_backend="full", direct_scf_workers=1, direct_scf_tol=0., **kwargs,
    ).run()


def _td(source, full):
    factory = source.TDDFT if full else source.TDA
    return factory(nstates=1, eigensolver="davidson", davidson_tol=1e-9, davidson_max_iter=80)


@pytest.fixture(scope="module", params=("rhf", "uhf", "ghf", "rks", "uks", "gks"))
def mean_field(request):
    source = _mean_field(request.param)
    jax.block_until_ready((source.e_tot, source.mo_energy, source.mo_coeff))
    assert source.converged
    return request.param, source


def test_six_ground_states_keep_completed_state_at_response_boundary(mean_field, monkeypatch):
    from gradscf.scf import builders, facade, gks

    name, source = mean_field
    energy = float(source.e_tot)
    ground_result = source.scf_result
    density = np.asarray(source.make_rdm1()).copy()
    cycles = source.cycles

    def forbidden(*args, **kwargs):
        raise AssertionError("A response consumer must reuse the completed ground-state solve")

    for module, names in ((builders, ("run_rks_from_integrals", "run_uks_from_integrals")),
                          (facade, ("run_rks_from_integrals",)),
                          (gks, ("run_gks_from_integrals",))):
        for attribute in names:
            monkeypatch.setattr(module, attribute, forbidden)
    for full in (False, True):
        if name in ("ghf", "gks"):
            with pytest.raises(NotImplementedError, match="spinor response"):
                _td(source, full)
        else:
            response = _td(source, full)
            jax.block_until_ready(response.kernel())
            assert response.converged
            assert np.isfinite(response.e).all()
    assert source.scf_result is ground_result
    assert source.cycles == cycles and float(source.e_tot) == energy
    np.testing.assert_array_equal(source.make_rdm1(), density)


@pytest.fixture(scope="module")
def dft_source():
    source = _mean_field("rks")
    assert source.converged
    return source


@pytest.fixture(scope="module", params=("g0w0", "evgw", "qsgw", "scgw"))
def quasiparticles(request, dft_source):
    from gradscf import gw

    calculation = gw.GW(
        dft_source, method=request.param, nw=16, max_cycle=80, conv_tol=1e-7,
        damp=.3, beta=20., mixing=.5, max_memory=4096.,
    ).run()
    jax.block_until_ready(calculation.result)
    assert calculation.converged
    return request.param, calculation


@pytest.mark.parametrize("full", [False, True], ids=["tda", "full"])
def test_four_gw_drivers_preserve_real_screening_and_bse_capabilities(quasiparticles, dft_source, full):
    from gradscf import bse

    name, calculation = quasiparticles
    result = calculation.result
    ground_result = dft_source.scf_result

    def excitons():
        return bse.BSE(calculation, nroots=1, tda=not full, solver="davidson",
                       conv_tol=1e-9, max_cycle=100).run()

    if name == "scgw":
        assert result.mo_energy is None
        assert np.isfinite(result.self_energy_iw).all()
        assert float(result.fixed_point_residual) < 1e-6
        assert abs(float(result.particle_number_error)) < 1e-6
        with pytest.raises(NotImplementedError, match="QP|continuation"):
            excitons()
    else:
        assert np.asarray(result.qp_computed_mask).all()
        assert np.asarray(result.converged_mask).all()
        if name == "g0w0":
            np.testing.assert_array_equal(result.screening_energy, dft_source.mo_energy)
        elif name == "evgw":
            np.testing.assert_allclose(result.screening_energy, result.mo_energy, atol=2e-7, rtol=0)
        response = excitons()
        jax.block_until_ready(response.result)
        assert np.asarray(response.converged).all()
        assert np.asarray(response.result.stable).all()
        assert np.asarray(response.result.screening_valid).all()
        assert np.isfinite(response.e).all()
        np.testing.assert_allclose(response.reference.screening_energy, result.screening_energy, atol=0, rtol=0)
        np.testing.assert_allclose(response.result.residual_norms, 0., atol=2e-8, rtol=0)
        assert np.isfinite(response.oscillator_strength()).all()
    assert dft_source.scf_result is ground_result
