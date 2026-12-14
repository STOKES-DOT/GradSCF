"""Opt-in FP64 molecular post-HF placement matrix.

GRADSCF_MATRIX_MODE=cpu|strict|hybrid selects the reference integral path.
Use a fresh process per backend. H4 and H5 have enough virtual and occupied
spin orbitals for actual triples and quadruples. Energies are in hartree.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import cc, ci, fci, gto, mc, mp, scf
from _method_metrics import emit, run_fitted


_MODE = os.environ.get("GRADSCF_MATRIX_MODE")
pytestmark = pytest.mark.skipif(_MODE is None, reason="Set GRADSCF_MATRIX_MODE to run the method matrix")
_H4 = "H 0 0 0; H 0 0 1.35; H .3 .2 4.84; H .45 .25 6.34"
_H5 = _H4 + "; H -.6 .3 9.7"


def _reference(spin):
    assert _MODE in {"cpu", "strict", "hybrid"}
    mol = gto.M(atom=_H5 if spin else _H4, unit="Bohr", basis="sto-3g", cart=False, spin=spin)
    mf = run_fitted((scf.UHF if spin else scf.RHF)(
        mol, execution_device="gpu" if _MODE == "strict" else _MODE, strict_gpu=_MODE == "strict",
        conv_tol=1.e-12, conv_tol_grad=1.e-9, conv_tol_density=1.e-10, max_cycle=100,
    ), "def2-universal-jkfit")
    assert mf.converged and mf.mo_coeff.dtype == jnp.float64
    assert mf.mo_coeff.device.platform == ("cpu" if _MODE == "cpu" else "gpu")
    assert mf._scf_inputs.df_factors.device == mf.mo_coeff.device
    return mf


@pytest.fixture(scope="module")
def rhf():
    return _reference(0)


@pytest.fixture(scope="module")
def uhf():
    return _reference(1)


def _check(label, value):
    assert isinstance(value, jax.Array)
    assert value.device.platform == ("cpu" if _MODE == "cpu" else "gpu")
    emit(label, value)


@pytest.mark.parametrize("reference", ["rhf", "uhf"])
@pytest.mark.parametrize("order", [2, 3, 4])
def test_mp(reference, order, request):
    mf = request.getfixturevalue(reference)
    if order == 4:
        model = mp.MP(mf, order=4, with_t2=False)
    else:
        model = getattr(mp, f"MP{order}")(mf, with_t2=False)
    model.run()
    assert model.converged and model.e2 < 0.
    np.testing.assert_allclose(model.e_tot, mf.e_tot + model.e_corr, atol=1.e-10, rtol=0.)
    _check(("U" if reference == "uhf" else "") + f"MP{order}", model.e_tot)


@pytest.mark.parametrize("name", ["CIS-singlet", "CIS-triplet", "CIS(D)", "UCIS"])
def test_singles(name, request):
    mf = request.getfixturevalue("uhf" if name == "UCIS" else "rhf")
    if name.startswith("CIS-"):
        model = ci.CIS(mf, solver="dense", singlet=name == "CIS-singlet")
    elif name == "CIS(D)":
        model = ci.CIS_D(mf, solver="dense")
    else:
        model = ci.UCIS(mf, solver="dense")
    model.run()
    assert np.all(model.converged) and np.all(np.asarray(model.e) > 0.)
    _check(name, model.e)


@pytest.mark.parametrize("name", ["CID", "CISD", "CISDT", "CISDTQ", "UCID", "UCISD", "UCISDT", "UCISDTQ"])
def test_truncated_ci(name, request):
    mf = request.getfixturevalue("uhf" if name.startswith("U") else "rhf")
    model = getattr(ci, name)(mf, solver="dense").run()
    assert model.converged and model.e_tot < mf.e_tot
    _check(name, model.e_tot)


@pytest.fixture(scope="module")
def full_ci(rhf):
    model = fci.FCI(rhf, solver="dense").run()
    assert model.converged and model.e_tot < rhf.e_tot
    return model


def test_fci(full_ci):
    np.testing.assert_allclose(jnp.trace(full_ci.make_rdm1()), 4., atol=1.e-9, rtol=0.)
    _check("FCI", full_ci.e_tot)


@pytest.mark.parametrize("name", ["CASCI", "CASSCF"])
def test_active_space(name, rhf, full_ci):
    # The full CASCI equality and the variational CASSCF bracket have different scopes.
    if name == "CASCI":
        model = mc.CASCI(rhf, 4, (2, 2), spin2=0, solver="dense").run()
        np.testing.assert_allclose(model.e_tot, full_ci.e_tot, rtol=0., atol=2.e-9)
    else:
        model = mc.CASSCF(rhf, 2, (1, 1), spin2=0, solver="dense",
                          max_cycle=200, conv_tol=1.e-9, conv_tol_grad=1.e-6).run()
        assert full_ci.e_tot - 2.e-9 <= model.e_tot <= rhf.e_tot + 2.e-9
    assert model.converged
    _check(name, model.e_tot)


@pytest.fixture(scope="module")
def ccsd(rhf):
    return cc.CCSD(rhf).run()


@pytest.fixture(scope="module")
def qcisd(rhf):
    return cc.QCISD(rhf).run()


@pytest.mark.parametrize("name", ["CCS", "CCD", "CCSD", "CC2", "LCCD", "LCCSD", "QCISD", "UCCD", "UCCSD"])
def test_cluster(name, request):
    mf = request.getfixturevalue("uhf" if name.startswith("U") else "rhf")
    if name in ("CCSD", "QCISD"):
        model = request.getfixturevalue(name.lower())
    else:
        model = getattr(cc, name)(mf).run()
    assert model.converged and model.result.residual_norm <= model.residual_tol
    if name == "CCS":
        np.testing.assert_allclose(model.e_tot, mf.e_tot, atol=1.e-9, rtol=0.)
    else:
        assert model.e_tot < mf.e_tot
    _check(name, model.e_tot)


@pytest.mark.parametrize("name", ["CCSD", "QCISD"])
def test_triples(name, request):
    ground = request.getfixturevalue(name.lower())
    assert ground.converged
    delta = ground.ccsd_t() if name == "CCSD" else ground.qcisd_t()
    assert abs(delta) > 1.e-14
    _check(name+"(T)", ground.e_tot + delta)


@pytest.mark.parametrize("sector", ["EE", "IP", "EA"])
def test_eom(sector, ccsd):
    assert ccsd.converged
    model = getattr(cc, "EOM"+sector)(ccsd, nroots=1, solver="dense").run()
    assert np.all(model.converged)
    _check("EOM-"+sector, model.e)


def test_ccsd_lambda_rdms(ccsd):
    d1 = ccsd.make_rdm1()
    assert ccsd.converged_lambda
    d2 = ccsd.make_rdm2()
    np.testing.assert_allclose(jnp.trace(d1), 4., atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(jnp.einsum("iijj->", d2), 12., atol=1.e-8, rtol=0.)
    _check("CCSD-Lambda-RDM", jnp.stack([jnp.linalg.norm(d1), jnp.linalg.norm(d2)]))


@pytest.fixture(scope="module")
def uccsd(uhf):
    return cc.UCCSD(uhf).run()


def test_extra_urban_triples(ccsd):
    assert ccsd.converged
    delta = ccsd.triples(variant="ccsd+t(ccsd)")
    assert delta.valid and abs(delta.energy) > 1.e-14
    _check("CCSD+T(CCSD)", ccsd.e_tot + delta.energy)


def test_extra_unrestricted_triples(uccsd):
    assert uccsd.converged
    delta = uccsd.ccsd_t()
    assert abs(delta) > 1.e-14
    _check("UCCSD(T)", uccsd.e_tot + delta)


def test_extra_unrestricted_lambda_rdms(uccsd):
    d1a, d1b = uccsd.make_rdm1()
    assert uccsd.converged_lambda
    np.testing.assert_allclose([jnp.trace(d1a), jnp.trace(d1b)], [3., 2.], atol=2.e-8, rtol=0.)
    _check("UCCSD-Lambda-RDM", jnp.stack([jnp.linalg.norm(d1a), jnp.linalg.norm(d1b)]))


@pytest.fixture(scope="module")
def rohf():
    # Common-orbital, open-shell reference with direct (unfitted) integrals.
    mol = gto.M(atom="H 0 0 0; H 0 0 .90; H .85 0 .31", unit="Angstrom",
                basis="6-31g", spin=1, cart=False)
    mf = scf.ROHF(mol, execution_device="gpu" if _MODE == "strict" else _MODE,
                  strict_gpu=_MODE == "strict", jk_backend="direct", direct_scf_tol=0.,
                  conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=100).run()
    assert mf.converged
    return mf


@pytest.mark.parametrize("name", ["FCI", "CASCI", "CASSCF"])
def test_extra_open_shell_mc(name, rohf):
    if name == "FCI":
        model = fci.FCI(rohf, solver="dense").run()
    else:
        model = getattr(mc, name)(rohf, 3, (2, 1), spin2=1, solver="dense").run()
        ref = {"CASCI": -1.510677772022706, "CASSCF": -1.524105411664464}
        np.testing.assert_allclose(model.e_tot, ref[name], atol=2.e-8, rtol=0.)
    assert model.converged and model.e_tot < rohf.e_tot
    _check("ROHF-"+name, model.e_tot)
