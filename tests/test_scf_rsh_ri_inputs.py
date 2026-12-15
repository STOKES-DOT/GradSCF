"""Coulomb and erf-Coulomb input assembly, in bohr and float64."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals, scf
from gradscf.data.molecule import parse_molecule_spec
from gradscf.integrals.molecular.host_ri import HostRIFactors, host_ri_rows
from gradscf.scf.inputs import assembly, grid


ATOM = "H 0 0 0; H 0 0 1.4"


def _config(storage, *, spin=False):
    policy = scf.ExecutionPlan("hybrid" if storage == "host" else "cpu",
                               integral_storage=storage, max_memory=128.)
    cls = scf.UKSConfig if spin else scf.RKSConfig
    return cls(xc_spec="cam-b3lyp", jk_backend="df", auxbasis="weigend",
               execution_plan=policy, max_memory=policy.compute_memory)


@pytest.mark.parametrize("storage", ["device", "packed", "host"])
@pytest.mark.parametrize("spin", [False, True])
def test_two_metrics_and_static_range_match_the_scf_source(storage, spin):
    atom = ATOM + ("; H 5 0 .3" if spin else "")
    cfg = _config(storage, spin=spin)
    build = assembly.build_uks_integral_inputs if spin else assembly.build_rks_integral_inputs
    data = build(atom=atom, basis="sto-3g", config=cfg, spin=int(spin), unit="Bohr", cart=False)
    export = data.as_uks_kwargs if spin else data.as_rks_kwargs
    assert data.df_omega == .33 and data.eri_lr is None and data.direct_basis is None
    assert data.eri is None or not data.eri.size
    assert export(config=cfg)["df_factors_lr"] is data.df_factors_lr
    with pytest.raises(ValueError, match="df_omega"):
        export(config=replace(cfg, xc_spec="lc-wpbe"))
    with pytest.raises(ValueError, match="df_omega"):
        export(config=replace(cfg, only_dfj=True))

    top, p = integrals.prepare_basis(atom, "sto-3g", unit="Bohr", cart=False)
    aux, a = integrals.prepare_basis(atom, "weigend", unit="Bohr", cart=False)
    for omega, table in ((0., data.df_factors), (.33, data.df_factors_lr)):
        if storage == "host":
            assert isinstance(table, HostRIFactors)
            table = table.packed
        if storage == "device":
            i, j = np.tril_indices(top.nao)
            table = table[:, i, j]
        assert table.ndim == 2
        metric, raw = integrals.make_auxiliary_plan(top, aux, omega=omega).evaluate(p, a)
        expected = raw.T @ np.linalg.solve(metric, raw)
        np.testing.assert_allclose(table.T @ table, expected, atol=2.e-9, rtol=2.e-9)


def test_dual_fit_geometry_response_includes_both_metric_derivatives():
    cfg = _config("packed")
    spec = parse_molecule_spec(ATOM, unit="Bohr")

    def pair(r):
        coords = jnp.asarray(spec.coords_bohr).at[1, 2].set(r)
        data = assembly.build_rks_integral_inputs(
            atom=replace(spec, coords_bohr=coords), basis="sto-3g", config=cfg, cart=False)
        return jnp.stack([(x.T @ x)[0, -1] for x in (data.df_factors, data.df_factors_lr)])

    r, step = jnp.asarray(1.4), 1.e-4
    tangent = jax.jvp(pair, (r,), (jnp.ones_like(r),))[1]
    diff = (pair(r+step)-pair(r-step))/(2*step)
    np.testing.assert_allclose(tangent, diff, atol=2.e-8, rtol=2.e-7)
    weights = jnp.array([.21, .39])
    loss = lambda t: weights @ pair(t)
    np.testing.assert_allclose(jax.grad(loss)(r), weights @ diff, atol=2.e-8)
    step = 2.e-3
    curvature = (loss(r+step)-2*loss(r)+loss(r-step))/step**2
    np.testing.assert_allclose(jax.grad(jax.grad(loss))(r), curvature, atol=2.e-7)


def test_no_auxiliary_basis_does_not_switch_to_four_center_fitting(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Missing auxiliary basis must fail before integral preparation")

    monkeypatch.setattr(assembly, "prepare_basis", unexpected)
    cfg = scf.RKSConfig(xc_spec="cam-b3lyp", jk_backend="df")
    with pytest.raises(NotImplementedError, match="explicit auxiliary"):
        assembly.build_rks_integral_inputs(atom=ATOM, basis="sto-3g", config=cfg)


def test_ri_j_direct_k_keeps_one_table():
    cfg = replace(_config("packed"), only_dfj=True)
    data = assembly.build_rks_integral_inputs(atom=ATOM, basis="sto-3g", config=cfg, unit="Bohr")
    assert data.df_factors is not None and data.direct_basis is not None
    assert data.df_factors_lr is None and data.df_omega is None
    assert "df_factors_lr" not in data.as_rks_kwargs(config=cfg)


def test_dual_host_memory_charges_the_first_table_before_the_second_fit(monkeypatch):
    top, _ = integrals.prepare_basis(ATOM, "weigend", unit="Bohr", cart=False)
    available = 8*5*top.nao**2 + 1
    assert host_ri_rows(2, top, available) > 0
    original = assembly.workspace_bytes

    def budget(maximum, **kw):
        return available if kw.get("device") == "cpu" else original(maximum, **kw)

    monkeypatch.setattr(assembly, "workspace_bytes", budget)
    with pytest.raises(ValueError, match="host max_memory"):
        assembly.build_rks_integral_inputs(atom=ATOM, basis="sto-3g", config=_config("host"),
                                           unit="Bohr", cart=False)


def test_dual_layout_and_grid_reservations_charge_both_ranks():
    cpu = scf.ExecutionPlan("cpu").ri_costs(2, 22, range_separated=True)
    # Five square arrays may be live in an eigenspace metric fit, plus a
    # previously retained Coulomb factor and the LR raw three-center table.
    assert cpu["packed"] >= 8*(5*22**2 + 2*22*3)
    policy = scf.ExecutionPlan("hybrid")
    single = policy.ri_costs(120, 900, spin_channels=2)
    dual = policy.ri_costs(120, 900, spin_channels=2, range_separated=True)
    assert dual == {name: 2*cost for name, cost in single.items()}
    with pytest.raises(ValueError, match="workspace"):
        policy.ri_layout(120, 900, min(dual.values())-1, spin_channels=2, range_separated=True)
    b, lr = jnp.zeros((8, 10)), jnp.zeros((5, 10))
    work = grid.scf_operator_workspace_bytes
    assert work(b, with_k=True, df_factors_lr=lr) == work(b, with_k=True)+work(lr, with_k=True)


def test_strict_gpu_distinguishes_ri_and_direct_exchange_capabilities(monkeypatch):
    from gradscf.integrals.backends.native import density_fitting
    from gradscf.integrals.backends.native.autodiff import libintx_jk

    policy = scf.ExecutionPlan("gpu", strict_gpu=True)
    cfg = _config("packed")
    for ri in (False, True):
        monkeypatch.setattr(density_fitting, "cuda_ri_range_available", lambda: ri)
        monkeypatch.setattr(libintx_jk, "cuda_range_available", lambda: not ri)
        policy.check_scf(replace(cfg, only_dfj=not ri), "hcore")
        with pytest.raises(NotImplementedError, match="range-separated"):
            policy.check_scf(replace(cfg, only_dfj=ri), "hcore")
