"""End-to-end placement and convergence without relying on a GPU as JAX default."""
import os

import jax
import numpy as np
import pytest

from gradscf import dft, gto, scf
from gradscf.integrals.molecular.host_ri import HostRIFactors

pytestmark = pytest.mark.skipif(os.getenv("GRADSCF_TEST_GPU") != "1", reason="CUDA opt-in")


def _water(factory, mode, *, storage="auto", direct=False):
    mol = gto.M(atom="O 0 0 0; H 0 -.757 .587; H 0 .757 .587", basis="def2-svp", cart=False)
    extra = dict(xc="b3lyp", grids_level=1) if factory is dft.RKS else {}
    mf = factory(mol, execution_device="gpu" if mode == "strict" else mode, strict_gpu=mode=="strict",
                 integral_storage=storage, conv_tol=1.e-11, conv_tol_density=1.e-9, conv_tol_grad=1.e-8,
                 max_memory=12000, **extra)
    if direct:
        return mf.direct_scf().run()
    return mf.density_fit("def2-universal-jkfit").run()


@pytest.mark.parametrize("direct,storage", [(True, "auto"), (False, "device"), (False, "packed")])
@pytest.mark.parametrize("mode", ["hybrid", "strict"])
def test_cuda_closed_shell_policy(direct, storage, mode):
    from gradscf.mp.integrals import from_scf
    from gradscf.mp.mp2 import evaluate_mp2
    from gradscf.mp import MPConfig
    # Deliberately prepare input coordinates on a different default device.
    with jax.default_device(jax.devices("cpu")[0]):
        mf = _water(dft.RKS if direct else scf.RHF, mode, direct=direct, storage=storage)
        assert mf.converged and mf.mo_coeff.device.platform == "gpu"
        ref = mf.to_reference()
        assert ref.h1e.device.platform == ref.dipole_integrals.device.platform == "gpu"
        if direct:
            assert mf._scf_inputs.direct_basis.integral_device == ("gpu" if mode=="strict" else "cpu")
            np.testing.assert_allclose(mf.e_tot, -76.35812082984758, atol=2e-9, rtol=0)
        else:
            assert mf._scf_inputs.df_factors.ndim == (2 if storage == "packed" else 3)
            np.testing.assert_allclose(mf.e_tot, -75.96091927371786, atol=2e-9, rtol=0)
            result = evaluate_mp2(from_scf(mf), MPConfig(with_t2=False), max_memory=12000.)
            assert result.valid and result.total_energy.device.platform == "gpu"
            np.testing.assert_allclose(result.total_energy, -76.1645347781186, atol=2e-9, rtol=0)


def test_host_table_stays_off_device():
    mf = _water(scf.RHF, "hybrid", storage="host")
    assert isinstance(mf._scf_inputs.df_factors, HostRIFactors)
    assert mf.converged and mf.mo_coeff.device.platform == "gpu"
    np.testing.assert_allclose(mf.e_tot, -75.96091927371786, atol=2.e-9, rtol=0.)
    from gradscf import mp
    mf.mo_coeff = mf.mo_coeff.copy()
    result = mp.MP2(mf, with_t2=False).run()
    assert result.converged
    assert result.e_tot.device.platform == "gpu"
    np.testing.assert_allclose(result.e_tot, -76.1645347781186, atol=2e-9, rtol=0.)
    with pytest.raises(NotImplementedError, match="Host-resident"):
        mf.to_reference()
    mf.mo_coeff = mf.mo_coeff.at[0, 0].add(.001)
    with pytest.raises(RuntimeError, match="Orbital state changed"):
        mp.MP2(mf, with_t2=False).run()


@pytest.mark.parametrize("factory", [scf.UHF, scf.ROHF, scf.GHF, dft.UKS, dft.ROKS, dft.GKS])
def test_open_shell_hybrid(factory):
    def run(mode):
        mol = gto.M(atom="Li 0 0 0; H 0 0 3.", unit="Bohr", basis="sto-3g", charge=1, spin=1)
        return factory(mol, execution_device=mode, strict_gpu=mode=="gpu",
                       jk_backend="direct", max_cycle=100).run()
    ref = run("cpu")
    assert ref.converged and ref.mo_coeff.device.platform == "cpu"
    for mode in ("hybrid", "gpu"):
        actual = run(mode)
        assert actual.converged and actual.mo_coeff.device.platform == "gpu"
        np.testing.assert_allclose(actual.e_tot, ref.e_tot, atol=2e-8, rtol=0)


def test_hybrid_full_and_long_range_direct():
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")
    for xc in ("b3lyp", "cam-b3lyp"):
        ref = dft.RKS(mol, xc=xc, execution_device="cpu", jk_backend="direct").run()
        assert ref.converged
        for kind in ("direct", "full"):
            mf = dft.RKS(mol, xc=xc, execution_device="hybrid", jk_backend=kind).run()
            assert mf.converged and mf.mo_coeff.device.platform == "gpu"
            np.testing.assert_allclose(mf.e_tot, ref.e_tot, atol=2e-9, rtol=0.)


@pytest.mark.parametrize("device", ["gpu", "hybrid"])
def test_molecular_hf_directional_response(device):
    from gradscf_tools.molecular_response import MolecularEnergy

    def evaluate(mode):
        with jax.default_device(jax.devices("gpu" if mode != "cpu" else "cpu")[0]):
            mol = gto.M(atom="H 0 0 0; H .05 0 1.45", basis="sto-3g", unit="Bohr")
            mf = scf.RHF(mol, execution_device=mode, strict_gpu=mode=="gpu",
                         jk_backend="direct").run()
            target = MolecularEnergy(mf, jk_backend="direct", forward="reference")
            def energy(x):
                return target(x)
            xyz = target.coordinates
            vec = jax.numpy.zeros_like(xyz).at[0, 2].set(.1)
            return jax.jit(lambda x: jax.jvp(jax.value_and_grad(energy), (x,), (vec,)))(xyz)
    expected = evaluate("cpu")
    actual = evaluate(device)
    for ref, array in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        assert array.device.platform == "gpu"
        np.testing.assert_allclose(array, ref, atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize("factory", [scf.ROHF, dft.ROKS])
@pytest.mark.parametrize("only_dfj", [False, True])
def test_common_orbital_ri_placement(factory, only_dfj):
    """Match CPU, device and streamed fits without relying on the JAX default."""
    options = {}
    if factory is dft.ROKS:
        pytest.importorskip("jax_xc")
        options = dict(xc="b3lyp", grids_level=0)

    def solve(mode, storage):
        mol = gto.M(atom="Li 0 0 0; H 0 0 3", unit="Bohr", charge=1, spin=1,
                    cart=False, basis="sto-3g")
        mf = factory(mol, execution_device=mode, strict_gpu=mode == "gpu",
                     integral_storage=storage, **options)
        mf.density_fit("weigend", only_dfj=only_dfj).run()
        assert mf.converged
        target = "cpu" if mode == "cpu" else "gpu"
        assert mf.mo_coeff.device.platform == target
        inputs = mf._scf_inputs
        if storage == "host":
            assert isinstance(inputs.df_factors, HostRIFactors)
        else:
            assert inputs.df_factors.device.platform == target
            assert inputs.df_factors.ndim == (2 if storage == "packed" else 3)
        if only_dfj:
            assert inputs.direct_basis.integral_device == ("gpu" if mode == "gpu" else "cpu")
        else:
            assert inputs.direct_basis is None
        return mf

    with jax.default_device(jax.devices("cpu")[0]):
        ref = solve("cpu", "device")
        for mode, storage in (("gpu", "packed"), ("hybrid", "packed"), ("hybrid", "host")):
            actual = solve(mode, storage)
            np.testing.assert_allclose(actual.e_tot, ref.e_tot, rtol=0., atol=2e-9)
            np.testing.assert_allclose(actual.make_rdm1(), ref.make_rdm1(), rtol=0., atol=2e-7)
