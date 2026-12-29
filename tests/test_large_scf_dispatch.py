"""Molecular J/K defaults depend on the contracted physical AO dimension."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import _memory, gto, scf


def molecule(n):
    return gto.M("He 0 0 0", basis=[[0, [1.] + [1.] * n]])


@pytest.mark.parametrize("driver", [scf.RHF, scf.RKS, scf.UHF, scf.UKS,
                                    scf.ROHF, scf.ROKS, scf.GHF, scf.GKS])
def test_default_respects_physical_ao_boundary(driver):
    small = driver(molecule(5000))
    assert small.jk_backend == small._config().jk_backend == "full"
    large = replace(small, mol=molecule(5001))
    assert large.jk_backend == large._config().jk_backend == "direct"
    assert large._config().direct_scf_tol == 0.
    large.mol = small.mol
    assert large._config().jk_backend == large.jk_backend == "full"


def test_cartesian_dimension_and_in_place_basis_updates():
    shells = [[2, [1.] + [1.] * 1000]]
    mol = gto.M([("He", (0., 0., 0.))], basis={"He": shells})
    mf = scf.RHF(mol)
    assert mf.jk_backend == "full"   # 5000 real spherical d functions
    assert scf.RHF(replace(mol, cart=True)).jk_backend == "direct"
    shells[0][1].append(1.)
    assert mf._config().jk_backend == "direct"
    mf.jk_backend = "full"
    assert mf._config().jk_backend == "full"


def test_named_tpm_composition_and_explicit_selection():
    # Only inspect shells. The atomic positions have no effect on the decision.
    atoms = "".join(f"{s} 0 0 0;" * n for s, n in (("C", 337), ("H", 308), ("N", 16), ("O", 16)))
    mol = gto.M(atoms, basis="def2-svp")
    mf = scf.RKS(mol, xc="cam-b3lyp", execution_device="gpu", strict_gpu=True)
    assert mf._config().jk_backend == "direct"
    assert type(mf._config().jk_backend) is str
    assert mf.execution_plan.integral_device == "gpu"
    pinned = replace(mf, jk_backend="full")
    assert pinned._config().jk_backend == "full"
    with pytest.raises(NotImplementedError, match="full ERI"):
        pinned.execution_plan.check_scf(pinned._config(), "hcore")
    assert mf.density_fit()._config().jk_backend == "df"
    assert mf.direct_scf()._config().jk_backend == "direct"
    assert replace(mf, mol=molecule(1)).jk_backend == "direct"
    assert scf.RHF(mol, direct_scf_tol=1.e-11)._config().direct_scf_tol == 1.e-11


def test_static_dispatch_accepts_live_basis_parameters_and_coordinates(monkeypatch):
    monkeypatch.setattr(_memory, "LARGE_AO_THRESHOLD", 2)

    def energy_scale(x):
        records = (("H", (0., 0., r)) for r in (0., x))
        mf = scf.RHF(gto.M(records, basis=[[0, [x, 1., x]]]))
        assert mf._config().jk_backend == "direct"
        assert mf.mol.to_spec().symbols == ("H", "H")
        return mf.mol.to_spec().coords_bohr[1, 2] * mf.mol.basis[0][1][2]

    value, grad = jax.jit(jax.value_and_grad(energy_scale))(1.)
    np.testing.assert_allclose(grad, 2. * value)


def test_auto_direct_geometry_ad_matches_explicit(monkeypatch):
    from gradscf_tools.molecular_response import MolecularEnergy

    monkeypatch.setattr(_memory, "LARGE_AO_THRESHOLD", 1)
    mol = gto.M("H 0 0 0; H 0 0 .8", basis="sto-3g")

    def evaluate(**kwargs):
        mf = scf.RHF(mol, **kwargs).run()
        assert mf.converged and mf.jk_backend == "direct"
        model = MolecularEnergy(mf, forward="reference")
        assert model.jk_backend == "direct"
        return jax.value_and_grad(model)(model.coordinates)

    actual = evaluate()
    reference = evaluate(jk_backend="direct")
    assert jnp.linalg.norm(actual[1]) > 1.e-5
    for x, y in zip(actual, reference):
        np.testing.assert_allclose(x, y, atol=1.e-10, rtol=0.)
