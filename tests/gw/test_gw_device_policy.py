"""Independent GW fitting inherits the numerical device boundary of the SCF."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, gw
from gradscf.gw.integrals import _auxiliary_plan, auxiliary_factors


def _source(route, device):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", cart=False)
    return SimpleNamespace(execution_plan=SimpleNamespace(integral_device=route),
                           _scf_inputs=SimpleNamespace(), mol=mol, _spec=mol.to_spec,
                           mo_energy=jax.device_put(jnp.array([-1., .2]), device),
                           mo_coeff=jax.device_put(jnp.eye(2), device))


def test_gw_inherits_cpu_integrals_and_rejects_implicit_host_paths():
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        mf = _source("cpu", cpu)
        plan, p, a = _auxiliary_plan(mf, "weigend")
        assert plan.integral_device == "cpu"
        packed = auxiliary_factors(mf, "weigend", max_memory=100., packed=True)
        np.testing.assert_allclose(packed, plan.host_factors(p, a), atol=1.e-12)
        direct = gw.GW(mf).conventional()._conventional_source()["direct_basis"]
        assert direct.integral_device == "cpu"
        strict = _source("gpu", cpu)
        with pytest.raises(NotImplementedError, match="streamed"):
            gw.GW(strict).density_fit("weigend", streamed=True)
        strict._scf_inputs.eri_pair_matrix = jnp.eye(3)
        with pytest.raises(NotImplementedError, match="factorization"):
            gw.GW(strict)._df_factors()
        with pytest.raises(RuntimeError, match="GPU"):
            auxiliary_factors(strict, "weigend", max_memory=100.)


def test_gw_rejects_scf_only_storage_before_hashing():
    from gradscf.integrals.molecular.host_ri import HostRIFactors

    mf = _source("cpu", jax.devices("cpu")[0])
    mf.converged = True
    mf.scf_result = object()
    mf._scf_inputs.df_factors = HostRIFactors(np.ones((1, 3)), 2)
    with pytest.raises(NotImplementedError, match="Host-resident RI"):
        gw.GW(mf).kernel()


def test_independent_ri_gpu_routes(monkeypatch):
    from gradscf.integrals._native import register_integrals
    from gradscf.integrals.molecular.density_fitting import AuxiliaryPlan

    if jax.default_backend() != "gpu" or not hasattr(register_integrals(), "GradSCFLibintXRICUDA"):
        pytest.skip("CUDA RI required")
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    with jax.default_device(cpu):
        expected = np.asarray(auxiliary_factors(_source("cpu", cpu), "weigend", max_memory=100.))

    def forbidden(*args, **kwargs):
        raise AssertionError("Strict GW RI must not factor the metric on the host")

    with jax.default_device(gpu):
        hybrid = auxiliary_factors(_source("cpu", gpu), "weigend", max_memory=100.)
        monkeypatch.setattr(AuxiliaryPlan, "_factor_metric", forbidden)
        strict = auxiliary_factors(_source("gpu", gpu), "weigend", max_memory=100.)
        for factors in (hybrid, strict):
            assert factors.device == gpu
            np.testing.assert_allclose(factors, expected, atol=2.e-9, rtol=2.e-9)
