"""Outer GW records reuse the eager convergence checks, including certification."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, gw, io, scf


@pytest.fixture(scope="module")
def h2():
    return scf.RHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g"),
                   grids_level=0, conv_tol=1e-12).run()


@pytest.mark.parametrize("method", ["evgw0", "evgw", "qsgw", "scgw"])
def test_gw_outer_iterations_do_not_repeat_driver_work(h2, method, monkeypatch):
    from gradscf.gw import evgw, qsgw, scgw

    module, name = {"qsgw": (qsgw, "_static_self_energy"),
                    "scgw": (scgw, "_scgw_step")}.get(method, (evgw, "_run_g0w0_residual"))
    original = getattr(module, name)
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    owner = gw.GW(h2, method=method, nw=40, beta=80., max_cycle=60, conv_tol=1e-6)
    with io.record(None, save="none", verbose=0) as job:
        owner.run()
    history = owner.iteration_history
    result = owner.result
    n = len(history["residual_norm"])
    assert 1 < n <= owner.max_cycle
    assert all(isinstance(column, np.ndarray) and column.shape == (n,)
               and np.isfinite(column).all() for column in history.values())
    for key, column in history.items():
        np.testing.assert_array_equal(job.records[-1].history[key], column)
    assert history["residual_norm"][-1] < owner.conv_tol
    if method == "scgw":
        assert n == result.n_iter
        for field, expected in (("residual_norm", result.fixed_point_residual),
                                ("particle_number_error", result.particle_number_error),
                                ("chemical_potential", result.chemical_potential)):
            np.testing.assert_allclose(history[field][-1], expected, atol=1e-12, rtol=0)
    elif method == "qsgw":
        assert history["energy_change"][-1] < owner.conv_tol
        assert history["density_change"][-1] < 1e-5
    else:
        np.testing.assert_allclose(history["residual_norm"][-1],
                                   np.max(np.abs(result.qp_residual)), atol=1e-14, rtol=0)

    recorded_calls = len(calls)
    assert recorded_calls == n + int(method == "scgw")  # scGW assembles final observables once.
    calls.clear()
    owner.run()
    assert len(calls) == recorded_calls and not owner.iteration_history
    key = "total_energy" if method == "scgw" else "mo_energy"
    np.testing.assert_array_equal(getattr(owner.result, key), getattr(result, key))


def test_ugw_records_spin_resolved_dyson_maximum():
    mf = scf.UHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g"), grids_level=0).run()
    with io.record(None, save="none", verbose=0):
        owner = gw.UGW(mf, method="evgw0", nw=24, max_cycle=40).run()
    residuals = owner.iteration_history["residual_norm"]
    assert len(residuals) > 1
    np.testing.assert_allclose(residuals[-1], np.max(np.abs(owner.result.qp_residual)), atol=1e-14)


def test_gw_history_archive_and_single_shot_reset(h2, tmp_path):
    pytest.importorskip("h5py")
    owner = gw.GW(h2, method="evgw0", nw=24, max_cycle=40)
    with io.record(tmp_path, save="summary", verbose=0) as job:
        owner.run()
        saved = io.load(tmp_path / "results.h5", key=job.records[0].key)
        np.testing.assert_array_equal(saved.history["residual_norm"],
                                      owner.iteration_history["residual_norm"])
        owner.method = "g0w0"
        owner.run()
    assert not owner.iteration_history and not job.records[1].history


def test_evgw_records_only_the_certified_residual_per_cycle():
    from gradscf.gw.evgw import _evgw_loop
    from gradscf.gw.types import GWResult

    def driver(mo_energy_poles, **kwargs):
        return GWResult(mo_energy_poles, jnp.eye(2), converged=True,
                        qp_residual=mo_energy_poles - jnp.array([-.75, .8]))

    rows = []
    _evgw_loop(driver, jnp.array([-.5, .8]), nocc=1, max_iter=2,
               residual_driver=lambda **kwargs: jnp.zeros(2),
               _on_iteration=lambda **fields: rows.append(fields))
    assert rows == [{"residual_norm": .25}, {"residual_norm": 0.}]


def test_compiled_evgw_response_has_no_host_observer():
    from gradscf.gw.evgw import _evgw_loop
    from gradscf.gw.types import GWResult

    def observe(**fields):
        pytest.fail("Traced solves must not emit eager history")

    def energy(scale):
        def driver(mo_energy_poles, **kwargs):
            target = jnp.array([-.5 - .2 * scale, .8])
            return GWResult(mo_energy_poles, jnp.eye(2), converged=True,
                            qp_residual=mo_energy_poles - target)

        return _evgw_loop(driver, jnp.array([-.5, .8]), nocc=1, max_iter=3,
                          differentiation=scf.SCFDifferentiationConfig(),
                          _on_iteration=observe).mo_energy[0]

    value, tangent = jax.jvp(jax.jit(energy), (1.,), (1.,))
    np.testing.assert_allclose([value, tangent, jax.jit(jax.grad(energy))(1.)],
                               [-.7, -.2, -.2], rtol=0., atol=1e-12)


def test_failed_outer_iteration_keeps_diagnostics_but_no_checkpoint(tmp_path, h2):
    import json
    owner = gw.GW(h2, method="evgw", nw=40, max_cycle=1, conv_tol=1e-14)
    with io.record(tmp_path, checkpoint="restart", save="none", verbose=0) as job:
        with pytest.raises(ArithmeticError, match="converge"):
            owner.run()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [row["event"] for row in rows] == ["cycle", "error"]
    assert rows[0]["key"] == rows[1]["key"]
    assert rows[0]["residual_norm"] == owner.iteration_history["residual_norm"][0]
    assert not job.records and not (tmp_path / "checkpoints").exists()
