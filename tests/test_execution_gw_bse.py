"""Opt-in FP64 molecular GW and BSE from converged RI-RHF/RI-UHF.

Run GRADSCF_MATRIX_MODE=cpu|strict|hybrid in independent processes.
CD frequencies use 40 points and eta=1e-3 Hartree. The scGW result is a
finite-temperature internal energy at beta=80 Hartree^-1, not a QP pole.
"""
import os

import jax
import numpy as np
import pytest

from gradscf import bse, gto, gw, scf
from _method_metrics import emit, run_fitted


_MODE = os.environ.get("GRADSCF_MATRIX_MODE")
pytestmark = pytest.mark.skipif(_MODE is None, reason="Set GRADSCF_MATRIX_MODE to run the method matrix")
_TOL = 1.e-8


def _reference(spin):
    assert _MODE in {"cpu", "strict", "hybrid"} and jax.config.jax_enable_x64
    # H2 singlet and asymmetric H3 doublet with virtuals in both spin blocks.
    atom = "H 0 0 0; H 0 0 1.4" + ("; H .1 0 4.4" if spin else "")
    mol = gto.M(atom=atom, unit="Bohr", basis="sto-3g", spin=spin, cart=False)
    mf = run_fitted((scf.UHF if spin else scf.RHF)(
        mol, execution_device="gpu" if _MODE == "strict" else _MODE, strict_gpu=_MODE == "strict",
        conv_tol=1.e-11, conv_tol_density=1.e-9, conv_tol_grad=1.e-8, max_cycle=100,
    ), "weigend")
    assert mf.converged and mf.mo_coeff.device.platform == ("cpu" if _MODE == "cpu" else "gpu")
    assert mf._scf_inputs.df_factors.device == mf.mo_coeff.device
    return mf


def _run(mf, method):
    driver = gw.UGW if mf.mol.spin else gw.GW
    model = driver(mf, method=method, nw=40, eta=1.e-3, conv_tol=_TOL, max_cycle=100, damp=.3).run()
    assert model.converged
    result = model.result
    assert result.mo_energy.device == mf.mo_coeff.device
    assert np.all(result.qp_computed_mask) and np.all(result.converged_mask)
    assert np.max(np.abs(result.qp_residual)) < _TOL
    poles = result.mo_energy if method == "evgw" else mf.mo_energy
    np.testing.assert_allclose(result.screening_energy, poles, atol=1.e-12, rtol=0.)
    return model


@pytest.fixture(scope="module")
def rhf():
    return _reference(0)


@pytest.fixture(scope="module")
def uhf():
    return _reference(1)


@pytest.fixture(scope="module")
def rg0w0(rhf):
    return _run(rhf, "g0w0")


@pytest.fixture(scope="module")
def ug0w0(uhf):
    return _run(uhf, "g0w0")


@pytest.mark.parametrize("reference", ["rhf", "uhf"])
@pytest.mark.parametrize("method", ["g0w0", "evgw0", "evgw"])
def test_cd_gw(reference, method, request):
    mf = request.getfixturevalue(reference)
    model = request.getfixturevalue(reference[0]+"g0w0") if method == "g0w0" else _run(mf, method)
    assert np.max(np.abs(model.mo_energy - mf.mo_energy)) > 1.e-5
    emit(("U" if mf.mol.spin else "") + method, model.mo_energy)


@pytest.mark.parametrize("tda", [True, False], ids=["tda", "full"])
@pytest.mark.parametrize("singlet", [True, False, None], ids=["singlet", "triplet", "unrestricted"])
def test_bse(singlet, tda, request):
    source = request.getfixturevalue("ug0w0" if singlet is None else "rg0w0")
    job = bse.BSE(source, nroots=2 if singlet is None else 1,
                  tda=tda, singlet=singlet, solver="dense").run()
    assert job.e.device == source.mo_energy.device
    assert np.all(job.converged) and np.all(job.result.stable) and np.all(job.e > 0.)
    assert np.all(np.isfinite(job.oscillator_strength()))
    label = "unrestricted" if singlet is None else "singlet" if singlet else "triplet"
    emit("BSE-" + ("TDA-" if tda else "full-") + label, job.e)


@pytest.mark.parametrize("method", ["qsgw", "scgw"])
def test_matrix_gw(method, rhf):
    mf = rhf
    model = gw.GW(mf, method=method, nw=40, eta=1.e-3, conv_tol=_TOL, max_cycle=100,
                  damp=.3, beta=80., mixing=.5).run()
    result = model.result
    assert model.converged
    if method == "qsgw":
        assert np.all(result.qp_computed_mask) and np.all(result.converged_mask)
        assert model.mo_energy[1] > model.mo_energy[0]
        value = model.mo_energy
    else:
        assert model.mo_energy is None
        assert abs(result.particle_number_error) < 1.e-9 and result.fixed_point_residual < _TOL
        assert result.correlation_energy < 0. and result.total_energy < mf.e_tot
        value = result.total_energy
    assert value.device == mf.mo_coeff.device
    emit(method, value)
