"""CC recording reuses the actual post-DIIS observable and residual."""
from dataclasses import replace
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import cc, gto, io, scf
from gradscf.solvers.nonlinear import NonlinearConfig, solve_nonlinear


def test_nonlinear_trace_uses_existing_evaluations_and_preserves_ad():
    def solve(a, record):
        return solve_nonlinear(
            lambda x: x - a,
            jnp.zeros(1),
            update=lambda x, r: x - r,
            observable=lambda x: x[0] ** 2,
            config=NonlinearConfig(maxiter=4, record_history=record),
        )

    plain = solve(2., False)
    result, trace = jax.jit(lambda x: solve(x, True))(2.)
    assert len(plain) == len(result) == 5
    assert result.iterations == 2 and result.converged
    np.testing.assert_allclose(trace[:2], [[4., 4., 0.], [4., 0., 0.]], atol=1e-12)
    np.testing.assert_allclose(result.solution, plain.solution)
    np.testing.assert_allclose(jax.grad(lambda a: solve(a, True)[0].solution[0])(2.), 1.)
    assert "callback" not in str(jax.make_jaxpr(lambda a: solve(a, True))(2.))


def test_iteration_storage_is_optional_and_budgeted_before_residual():
    cfg = NonlinearConfig(maxiter=100)
    assert cfg.history_bytes(jnp.float64) == 0
    logged = replace(cfg, record_history=True)
    assert logged.history_bytes(jnp.float64) == 2400

    def forbidden(*args):
        pytest.fail("Iteration budget should be checked before numerical work")

    with pytest.raises(ValueError, match="budget"):
        solve_nonlinear(forbidden, jnp.zeros(1), update=forbidden, observable=forbidden,
                        config=logged, max_memory=.001)


def test_cc_implicit_response_is_independent_of_logging():
    h = jnp.diag(jnp.array([-1., .4]))
    v = jnp.array([[0., 1.], [1., 0.]])
    g = jnp.einsum("pq,rs->pqrs", v, v)

    def energy(x, logged):
        result = cc.run_cc(h, x * g, nocc=1, return_history=logged)
        return (result[0] if logged else result).total_energy

    plain = jax.value_and_grad(lambda x: energy(x, False))(.1)
    logged = jax.value_and_grad(lambda x: energy(x, True))(.1)
    assert abs(float(plain[1])) > 1e-3
    np.testing.assert_allclose(logged, plain, rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def hf():
    return scf.RHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g"), grids_level=0).run()


def test_cc_iteration_archive_and_warm_start(tmp_path, hf):
    pytest.importorskip("h5py")
    plain = cc.CCSD(hf).run()
    assert not plain.iteration_history
    with io.record(tmp_path, save="restart", verbose=0) as job:
        calc = cc.CCSD(hf).run()
    np.testing.assert_allclose(calc.e_tot, plain.e_tot, atol=1e-12, rtol=0)
    assert calc.result.iterations == plain.result.iterations
    path = tmp_path / "results.h5"
    snap = io.load(path)
    history = snap.history
    assert len(history["energy"]) == calc.result.iterations
    rows = [json.loads(row) for row in (tmp_path / "events.jsonl").read_text().splitlines()]
    cycles = [row for row in rows if row["event"] == "cycle"]
    np.testing.assert_allclose([row["energy_change"] for row in cycles], history["energy_change"])
    np.testing.assert_allclose(history["energy"], history["correlation_energy"] + hf.e_tot)
    for field in ("energy_change", "residual_norm", "correlation_energy"):
        np.testing.assert_allclose(history[field][-1], getattr(calc.result, field), atol=1e-13)
    np.testing.assert_allclose(np.abs(np.diff(history["energy"])), history["energy_change"][1:], atol=1e-14)
    warm = cc.CCSD(hf).run(restart=path, key=job.records[0].key)
    assert warm.converged and warm.result.iterations < plain.result.iterations
    assert not warm.iteration_history
    np.testing.assert_allclose(warm.e_tot, plain.e_tot, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="fingerprint"):
        cc.CCD(hf).run(restart=snap)
    with pytest.raises(ValueError, match="fingerprint"):
        cc.CCSD(hf, frozen=1).run(restart=snap)
    with pytest.raises(ValueError, match="amplitudes"):
        cc.CCSD(hf).kernel(t1=plain.t1, restart=snap)
    with pytest.raises(ValueError, match="finite"):
        cc.CCSD(hf).run(restart=replace(snap, arrays={**snap.arrays, "t1": np.array([[np.nan]])}))


def test_cc_unconverged_history_is_diagnostic_only(tmp_path, hf):
    pytest.importorskip("h5py")
    with io.record(tmp_path, save="restart", verbose=0):
        calc = cc.CCSD(hf, max_cycle=1).run()
    assert not calc.converged and len(calc.iteration_history["energy"]) == 1
    with pytest.raises(ValueError, match="converged|convergence"):
        cc.CCSD(hf).run(restart=tmp_path / "results.h5")


def test_uhf_cc_restart_checks_spin_blocks_and_orbital_frame(tmp_path):
    pytest.importorskip("h5py")
    h = np.diag([-1., -.3, .4])
    g = np.zeros((3,) * 4)
    reference = cc.UnrestrictedReference((h, h), (g, g, g), (2, 1))
    with io.record(tmp_path, save="restart", verbose=0):
        calc = cc.UCCSD(reference).run()
    snap = io.load(tmp_path / "results.h5")
    assert len(snap.history["residual_norm"]) == calc.result.iterations
    warm = cc.UCCSD(reference).run(restart=snap)
    assert warm.converged
    for block, expected in zip((*warm.t1, *warm.t2), (*calc.t1, *calc.t2)):
        np.testing.assert_array_equal(block, expected)
    other = replace(reference, h1=(h + .01, h))
    with pytest.raises(ValueError, match="fingerprint"):
        cc.UCCSD(other).run(restart=snap)


def test_stale_cc_cannot_export_changed_reference(tmp_path, monkeypatch, hf):
    model = cc.CCSD(hf).run()
    monkeypatch.setattr(hf, "mo_coeff", -hf.mo_coeff)
    with pytest.raises(RuntimeError, match="changed"):
        io.save(tmp_path / "stale.chk", model)
    assert not (tmp_path / "stale.chk").exists()
