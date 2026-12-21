"""Opt-in CD observations from the numerical adaptive solve only (FP64 Ha)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import evgw_cd_restricted, evgw_cd_unrestricted
from test_gw_outer_response import _AD, _inputs, _open_shell_inputs


@pytest.mark.parametrize("spin", [False, True])
def test_adaptive_cd_monitor_orders_steps_and_preserves_spin_shape(spin):
    params = _open_shell_inputs() if spin else _inputs()
    driver = evgw_cd_unrestricted if spin else evgw_cd_restricted
    energy = jnp.asarray(params.pop("mo_energy"))
    rows = []

    def solve(x):
        return driver(**params, mo_energy=tuple(x) if spin else x, ev_solver="adaptive",
                      initial_guess=x, on_cd_step=lambda **row: rows.append(row))

    result = jax.jit(solve)(energy)
    jax.effects_barrier()
    assert result.converged
    assert [r["step"] for r in rows] == list(range(1, int(result.ev_iterations.cd_steps)+1))
    np.testing.assert_array_equal(rows[0]["energy"], energy)
    assert rows[0]["refreshed"] is False and not rows[0]["rejected"]
    assert rows[1]["refreshed"] is True
    assert all(r["energy"].shape == energy.shape for r in rows)
    assert all(0 <= r["worst_orbital"] < energy.shape[-1] for r in rows)
    assert all(r["spin"] in (0, 1) if spin else r["spin"] is None for r in rows)
    np.testing.assert_allclose(rows[0]["residual_norm"], result.ev_iterations.initial_cd_residual,
                               rtol=0., atol=1e-13)
    np.testing.assert_allclose(rows[-1]["energy"], result.mo_energy, rtol=0., atol=1e-13)
    assert rows[-1]["residual_norm"] < params["tol"]


def test_adaptive_monitor_initial_spectrum_and_implicit_derivatives(tmp_path):
    params = _inputs()
    x = params.pop("mo_energy")
    path = tmp_path / "latest.npy"
    steps = []

    def record(*, step, energy, **info):
        steps.append(step)
        np.save(path, energy)

    def loss(t, monitor=None):
        result = evgw_cd_restricted(**params, mo_energy=x.at[0].add(t), ev_solver="adaptive",
                                    on_cd_step=monitor, update_w=False, differentiation=_AD)
        return result.mo_energy[1]

    # No ordered host I/O in the default compiled numerical path.
    assert "io_callback" not in str(jax.make_jaxpr(loss)(0.))
    plain = jax.jit(jax.value_and_grad(loss))(0.)
    monitored = lambda t: loss(t, record)
    actual = jax.jit(jax.value_and_grad(monitored))(0.)
    jax.effects_barrier()
    np.testing.assert_allclose(actual, plain, atol=1e-12, rtol=0.)
    assert steps and steps == list(range(1, len(steps)+1))
    once = steps.copy()
    steps.clear()
    fwd = jax.jit(lambda t: jax.jvp(monitored, (t,), (1.,)))(0.)
    jax.effects_barrier()
    np.testing.assert_allclose(fwd, plain, atol=1e-10, rtol=1e-9)
    assert steps == once
    steps.clear()
    resumed = evgw_cd_restricted(**params, mo_energy=x, ev_solver="adaptive", update_w=False,
                                  on_cd_step=record, initial_guess=np.load(path))
    jax.effects_barrier()
    assert resumed.converged and steps == [1]
    np.testing.assert_allclose(resumed.mo_energy[1], plain[0], atol=1e-12, rtol=0.)


def test_no_screening_transitions_emit_a_single_evaluation():
    params = _inputs()
    rows = []

    def solve(x):
        return evgw_cd_restricted(**params, ev_solver="adaptive", screening_virtual=(),
                                  initial_guess=x, on_cd_step=lambda **row: rows.append(row))

    result = jax.jit(solve)(params["mo_energy"])
    jax.effects_barrier()
    assert result.converged and len(rows) == 1
    assert rows[0]["step"] == 1 and not rows[0]["refreshed"]
    np.testing.assert_array_equal(rows[0]["energy"], result.mo_energy)


def test_monitor_rejects_unsupported_controls():
    with pytest.raises(ValueError, match="adaptive"):
        evgw_cd_restricted(**_inputs(), on_cd_step=print)
    with pytest.raises(TypeError, match="callable"):
        evgw_cd_restricted(**_inputs(), ev_solver="adaptive", on_cd_step=True)


@pytest.mark.parametrize("spin", [0, 1])
def test_facade_exposes_optional_monitor(spin):
    from gradscf import gto, gw, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 .8", basis="sto-3g", charge=spin, spin=spin)
    mf = (scf.UHF if spin else scf.RHF)(mol, init_guess="hcore").density_fit("weigend").run()
    calc = (gw.UGW if spin else gw.GW)(mf, method="evgw0", ev_solver="adaptive", nw=16,
                                      max_cycle=60, conv_tol=1.e-9)
    seen = []
    calc.run(on_cd_step=lambda **row: seen.append(row))
    jax.effects_barrier()
    assert calc.converged and len(seen) == int(calc.result.ev_iterations.cd_steps)
    np.testing.assert_allclose(seen[-1]["energy"], calc.mo_energy, atol=1e-12)
    calc.ev_solver = "standard"
    with pytest.raises(ValueError, match="adaptive"):
        calc.run(on_cd_step=print)


def test_cuda_only_rejects_host_io_before_solve(monkeypatch):
    from types import SimpleNamespace
    from gradscf.gw import evgw

    monkeypatch.setattr(evgw, "jax", SimpleNamespace(config=SimpleNamespace(jax_platforms="cuda")))
    args = ("adaptive", True, .001, 0, None, None, False)
    evgw._validate_solver(*args)
    with pytest.raises(ValueError, match="JAX_PLATFORMS=cuda,cpu"):
        evgw._validate_solver(*args, on_cd_step=print)
