"""Small ab initio SCF and linear-response comparisons across execution modes."""
import os

import jax
import numpy as np
import pytest

from gradscf import dft, gto, scf, tdscf
from _method_metrics import emit, run_fitted

_MODE = os.getenv("GRADSCF_MATRIX_MODE")
pytestmark = pytest.mark.skipif(_MODE is None, reason="Opt in with GRADSCF_MATRIX_MODE")
_HF = ("RHF", "UHF", "ROHF", "GHF")
_KS = ("RKS", "UKS", "ROKS", "GKS")


def _solve(name, xc=None):
    opened = name not in ("RHF", "RKS")
    mol = gto.M(atom="Li 0 0 0; H 0 0 3", unit="Bohr", basis="sto-3g",
                charge=int(opened), spin=int(opened), cart=False)
    options = {} if xc is None else dict(xc=xc, grids_level=0)
    factory = getattr(scf if xc is None else dft, name)
    strict = _MODE == "strict"
    mf = factory(mol, execution_device="gpu" if strict else _MODE, strict_gpu=strict,
                 max_cycle=100, conv_tol=1.e-10, conv_tol_grad=1.e-7, conv_tol_density=1.e-8,
                 direct_scf_tol=0., **options)
    if os.getenv("GRADSCF_MATRIX_STORAGE") and name not in ("ROHF", "ROKS") and xc != "cam-b3lyp":
        run_fitted(mf, "def2-universal-jkfit")
    else:
        mf.direct_scf().run()
    assert mf.converged and mf.mo_coeff.dtype in (np.float64, np.complex128)
    assert mf.mo_coeff.device.platform == ("cpu" if _MODE == "cpu" else "gpu")
    assert np.isfinite(mf.e_tot)
    return mf


@pytest.mark.parametrize("name", _HF+_KS)
def test_mean_field(name):
    mf = _solve(name, "pbe" if name in _KS else None)
    emit(name, mf.e_tot)


@pytest.mark.parametrize("xc", ["svwn", "b3lyp", "r2scan", "cam-b3lyp"])
def test_functional_families(xc):
    emit("RKS-"+xc, _solve("RKS", xc).e_tot)


@pytest.mark.parametrize("name", ["RHF", "UHF", "RKS", "UKS"])
def test_excitation_and_transition(name):
    mf = _solve(name, "pbe" if name in _KS else None)
    mode = "df" if mf.jk_backend == "df" else "direct"
    for cls, label in ((tdscf.TDA, "TDA"), (tdscf.TDDFT, "TDHF" if name in _HF else "TDDFT")):
        driver = cls(mf, nstates=2, davidson_tol=1.e-8, davidson_max_iter=120,
                     response_kernel_options={"two_electron_mode": mode, "integral_cache": "none",
                                              "direct_tol": 0., "direct_workers": 1})
        result = driver.kernel()
        e = result.excitation_energies
        assert e.device == mf.mo_coeff.device
        assert np.all(result.converged) and np.all(np.asarray(e) > 0.)
        f = jax.block_until_ready(driver.oscillator_strength())
        assert np.all(np.asarray(f) >= -1e-10)
        emit(name+"-"+label, e)
        emit(name+"-"+label+"-oscillator-sum", np.sum(np.asarray(f)))


@pytest.mark.parametrize("cart", [False, True], ids=["spherical", "cartesian"])
def test_spdfg_water_ri(cart):
    """Both the cc-pVQZ orbital basis and the auxiliary basis reach g."""
    from gradscf import integrals

    mol = gto.M(atom="O 0 0 0; H 0 -.757 .587; H 0 .757 .587", basis="cc-pvqz", cart=cart)
    aux = "def2-universal-jkfit"
    for basis in (mol.basis, aux):
        top, _ = integrals.prepare_basis(mol.to_spec(), basis, cart=cart)
        assert set(top.angular_momenta) == set(range(5))
    mf = run_fitted(scf.RHF(mol, execution_device="gpu" if _MODE == "strict" else _MODE,
                 strict_gpu=_MODE=="strict", max_cycle=100, conv_tol=1.e-10,
                 conv_tol_density=1.e-8, conv_tol_grad=1.e-7), aux)
    assert mf.converged and mf.mo_coeff.device.platform == ("cpu" if _MODE == "cpu" else "gpu")
    assert mf.mo_coeff.shape[0] == (140 if cart else 115)
    emit("RHF-cc-pVQZ-"+("cart" if cart else "sph"), mf.e_tot)
