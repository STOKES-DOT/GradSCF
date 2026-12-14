"""Placement is independent of SCF physics and must survive reference reuse."""
from dataclasses import FrozenInstanceError

import jax
import numpy as np
import pytest
from gradscf import scf, dft, gto


def test_execution_contract_and_budgets():
    plan = scf.ExecutionPlan("hybrid", max_memory=400, max_gpu_memory=90)
    assert plan.integral_device == "cpu" and plan.compute_device == "gpu"
    assert plan.compute_memory == 90 and plan.max_memory == 400
    with pytest.raises(FrozenInstanceError):
        plan.mode = "gpu"
    with pytest.raises(ValueError, match="max_gpu_memory"):
        scf.ExecutionPlan("hybrid", max_gpu_memory=-1)
    with pytest.raises(ValueError, match="hybrid"):
        scf.ExecutionPlan("gpu", integral_storage="host")
    with pytest.raises(ValueError, match="strict_gpu"):
        scf.ExecutionPlan("hybrid", strict_gpu=True)
    with pytest.raises(ValueError, match="execution_device"):
        scf.ExecutionPlan("cuda")


def test_ri_storage_fits_remaining_workspace():
    plan = scf.ExecutionPlan("hybrid", max_memory=5000)
    # The method, full auxiliary space and thresholds stay fixed.
    for available, layout in [(500_000_000, "device"), (100_000_000, "packed"),
                              (30_000_000, "host")]:
        chosen, workspace = plan.ri_layout(120, 900, available)
        assert chosen == layout and workspace <= available
    with pytest.raises(ValueError, match="workspace"):
        plan.ri_layout(120, 900, 1000)
    with pytest.raises(ValueError, match="workspace"):
        scf.ExecutionPlan("gpu", strict_gpu=True).ri_layout(120, 900, 30_000_000)


@pytest.mark.parametrize("factory", [scf.RHF, scf.UHF, scf.GHF, scf.ROHF, dft.RKS, dft.UKS, dft.GKS, dft.ROKS])
def test_facade_inherits_hybrid_controls(factory):
    mol = gto.M(atom="H 0 0 0; H 0 .1 .71", basis="sto-3g")
    mf = factory(mol, execution_device="hybrid", max_gpu_memory=40, max_memory=120)
    assert mf._config().execution_plan == mf.execution_plan
    assert mf._config().max_memory == 40
    assert mf.max_memory == 120


def test_device_only_unsupported_operators_are_diagnosed_before_dispatch(monkeypatch):
    from gradscf.integrals.backends.native.autodiff import libintx_jk
    monkeypatch.setattr(libintx_jk, "cuda_range_available", lambda: False)
    mol = gto.M(atom="H 0 0 0; H 0 0 .7", basis="sto-3g")
    with pytest.raises(NotImplementedError, match="full"):
        scf.RHF(mol, execution_device="gpu", strict_gpu=True).run()
    with pytest.raises(NotImplementedError, match="range"):
        dft.RKS(mol, xc="cam-b3lyp", jk_backend="direct", execution_device="gpu", strict_gpu=True).run()


@pytest.mark.parametrize("factory", [scf.RHF, scf.UHF, scf.GHF])
def test_cpu_packed_scf(factory):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g")
    def run(storage):
        return factory(mol, execution_device="cpu", integral_storage=storage).density_fit("weigend").run()
    a, b = run("device"), run("packed")
    assert a.converged and b.converged
    assert a._scf_inputs.df_factors.ndim == 3 and b._scf_inputs.df_factors.ndim == 2
    np.testing.assert_allclose(a.e_tot, b.e_tot, rtol=0, atol=2e-9)
    assert b.mo_coeff.device.platform == "cpu"


def test_policy_change_invalidates_solution():
    mol = gto.M(atom="H 0 0 0; H 0 0 .7", basis="sto-3g")
    mf = scf.RHF(mol, execution_device="cpu").run()
    mf.execution_device = "auto"
    with pytest.raises(RuntimeError, match="changed|kernel"):
        mf.to_reference()


def test_cuda_workspace_matches_static_pair_schedule():
    from gradscf import integrals
    from gradscf.integrals.backends.native.autodiff import libintx_jk as jk
    from gradscf.integrals.backends.native.jk import NativeDirectBasis
    from gradscf.scf.inputs.grid import _scf_operator_reservation

    top, p = integrals.prepare_basis("Li 0 0 0; H 0 .1 .8", "def2-svp", cart=False)
    plan = integrals.make_plan(top)
    ao, (pairs, _, ends), *_ = jk._schedule(tuple(map(tuple, plan.atm)), tuple(map(tuple, plan.bas)), False)
    width = jk._cache_size(ends[-1], max(top.angular_momenta), True, True)
    device = jk.cuda_jk_workspace_bytes(top)
    assert device == 32*len(ao) + 12*len(pairs) + 8*(width + 3*len(ao)**2 + len(ao)*top.nao)
    assert jk.cuda_jk_workspace_bytes(top, 1e-8) > device
    basis = NativeDirectBasis(plan, p, integral_device="gpu")
    assert _scf_operator_reservation(direct_basis=basis) == (device, 0)


@pytest.mark.parametrize("mode", ["gpu", "hybrid"])
def test_auto_ri_accounts_for_exchange_pressure_and_respects_overrides(mode):
    from dataclasses import replace

    plan = scf.ExecutionPlan(mode, strict_gpu=mode == "gpu")
    n, q = 384, 1808
    f = 8*q*n*n
    costs = plan.ri_costs(n, q)
    assert plan.ri_layout(n, q, 5*f)[0] == "device"
    # Even if the nominal dense peak fits, leave space for a layout copy.
    assert plan.ri_layout(n, q, costs["device"]+f-1)[0] == "packed"
    assert plan.ri_layout(n, q, costs["device"]+f)[0] == "device"
    assert plan.ri_layout(n, q, 5*f, with_k=False)[0] == "packed"
    for layout in ("device", "packed"):
        explicit = replace(plan, integral_storage=layout)
        size = costs[layout]
        assert explicit.ri_layout(n, q, size) == (layout, size)
        with pytest.raises(ValueError, match="budget"):
            explicit.ri_layout(n, q, size-1)
    if mode == "gpu":
        from gradscf.integrals.molecular.density_fitting import ri_whitening_workspace_bytes
        assert costs["packed"] == ri_whitening_workspace_bytes(q, n*(n+1)//2)
        with pytest.raises(ValueError, match="budget"):
            plan.ri_layout(n, q, costs["packed"]-1)
    else:
        assert plan.ri_layout(n, q, costs["packed"]-1)[0] == "host"
        with pytest.raises(ValueError, match="budget"):
            plan.ri_layout(n, q, costs["packed"]-1, allow_host=False)


def test_ri_j_only_and_cpu_costs_preserve_device_contract():
    cpu = scf.ExecutionPlan("cpu")
    assert cpu.ri_layout(192, 904, 4_000_000_000, with_k=False)[0] == "device"
    gpu = scf.ExecutionPlan("gpu")
    assert gpu.ri_layout(288, 1356, 8_000_000_000, with_k=False)[0] == "packed"
    assert gpu.ri_layout(288, 1356, 8_000_000_000, with_k=True)[0] == "device"
    assert gpu.ri_layout(576, 2712, 23_000_000_000)[0] == "packed"
    assert "host" not in scf.ExecutionPlan("hybrid").ri_costs(512, 2048, allow_host=False)
