"""Host recording, restart and derivative contracts on molecular CPU calculations."""

import io as streams
import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, io, scf


def h2(**kwargs):
    return gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", **kwargs)


def test_default_quiet_and_output_only_changes_preserve_reference(tmp_path, capsys):
    mf = scf.RHF(h2()).run()
    assert not capsys.readouterr().out
    before = mf._scf_signature()
    mf.output = tmp_path / "out.log"
    mf.chkfile = tmp_path / "out.chk"
    mf.verbose = 4
    assert before == mf._scf_signature()
    assert not mf.chkfile.exists()


@pytest.mark.parametrize("method,spin", [(scf.RHF, 0), (scf.UHF, 1)])
def test_io_and_density_restart(tmp_path, method, spin):
    pytest.importorskip("h5py")
    mol = h2() if not spin else gto.M(atom="H 0 0 0", spin=1, basis="sto-3g")
    path = tmp_path / "scf.chk"
    events = []
    with io.record(tmp_path, save="restart", callback=events.append) as job:
        mf = method(mol, chkfile=path).run()
    assert mf.converged and len(job.records) == 1
    saved = io.load(path)
    assert saved.energy == pytest.approx(float(mf.e_tot), abs=1e-12)
    np.testing.assert_array_equal(saved.mo_coeff, mf.mo_coeff)
    np.testing.assert_allclose(saved.density_matrix, mf.make_rdm1(), atol=1e-12)
    assert saved.mo_coeff.dtype == mf.mo_coeff.dtype
    assert io.load(tmp_path / "results.h5").method == saved.method
    assert saved.method in (tmp_path / "calculation.log").read_text()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len([r for r in rows if r["event"] == "cycle"]) == mf.cycles
    assert len(events) == len(rows)
    warm = method(mol, init_guess="chkfile", chkfile=path).run()
    assert warm.converged
    np.testing.assert_allclose(warm.e_tot, mf.e_tot, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="fingerprint"):
        method(replace(mol, cart=True), init_guess="chkfile", chkfile=path).run()


def test_log_only_and_failed_run_preserves_checkpoint(tmp_path):
    pytest.importorskip("h5py")
    out = streams.StringIO()
    path = tmp_path / "valid.chk"
    mf = scf.RHF(h2(verbose=4, output=out), chkfile=path).run()
    assert "RHF" in out.getvalue()
    assert "total_energy" in out.getvalue()
    original = path.read_bytes()
    failed = scf.RHF(h2(), chkfile=path, max_cycle=1).run()
    assert not failed.converged
    assert path.read_bytes() == original
    assert mf.history["energy"].shape == (mf.cycles,)


def test_nested_recording_and_ad(tmp_path):
    fun = lambda x: jnp.sum(jnp.sin(x)**2)
    x = jnp.array([0.1, -0.2])
    direction = jnp.array([1., 2.])
    with io.record(tmp_path / "outer", save="none", verbose=0) as job:
        y, g = job.value_and_grad(fun, x, name="cost")
        np.testing.assert_allclose(g, jax.grad(fun)(x), atol=1e-10)
        with io.record(tmp_path / "inner", save="none", verbose=0) as sub:
            _, tangent = sub.jvp(fun, (x,), (direction,))
            _, (pullback,) = sub.vjp(fun, (x,), jnp.ones_like(y))
            np.testing.assert_allclose(tangent, jnp.vdot(pullback, direction), atol=1e-10)
        product = job.hvp(fun, x, direction)
        np.testing.assert_allclose(product, jax.hessian(fun)(x) @ direction, atol=1e-10)
        assert len(job.records) == len(sub.records) == 2
        assert job.records[0].fields["gradient_finite"]
        assert job.records[0].fields["adjoint_converged"] == "unknown"
    assert not (tmp_path / "outer" / "results.h5").exists()


def test_implicit_response_observation_never_reruns_solver(tmp_path):
    from gradscf.scf.autodiff import attach_scf_backward
    from gradscf.solvers import solve_linear

    def objective(x):
        return attach_scf_backward(x, solution=x / 0.75,
                                   fixed_point=lambda state, params: 0.25 * state + params).sum()

    x = jnp.array([1., 2.])
    with io.record(tmp_path, save="full", verbose=0) as job:
        value, grad = job.value_and_grad(objective, x)
        np.testing.assert_allclose(grad, jax.grad(objective)(x), atol=1e-10)
        np.testing.assert_allclose(grad, np.full(2, 1 / .75), atol=1e-10)
        assert value == pytest.approx(4.)
        assert job.records[-1].fields["adjoint_converged"] == "unknown"
        # A nested transform must not append a record per trace.
        jax.jit(lambda z: job.value_and_grad(objective, z))(x)
        assert len(job.records) == 1
        solved = solve_linear(.75 * jnp.eye(2), jnp.ones_like(x))
        assert job.adjoint(solved) is solved
        assert job.records[-1].fields["adjoint_converged"]
        assert job.records[-1].fields["residual_norm"] < 1e-10
        np.testing.assert_allclose(job.hessian(lambda z: z @ z, x), jnp.eye(2)*2)
    np.testing.assert_array_equal(io.load(tmp_path/"results.h5", key="derivative_0001").value_and_grad_0, grad)


def test_standalone_snapshot_staleness_and_atomic_failure(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    from gradscf.io import archive
    mf = scf.UHF(h2()).run()
    path = mf.save(tmp_path / "uhf.chk")
    assert "UHF" in mf.summary()
    np.testing.assert_allclose(io.load(path).density_matrix, mf.make_rdm1())
    previous = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(archive, "_put", lambda *a: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError, match="full"):
            mf.save(path)
    assert path.read_bytes() == previous
    mf.mo_coeff = -mf.mo_coeff
    with pytest.raises(RuntimeError, match="changed"):
        mf.save(path)
    assert path.read_bytes() == previous


def test_monitor_scf_live(tmp_path, capsys):
    with io.record(tmp_path, log_mode="live", verbose=4, save="none") as job:
        mf = scf.RHF(h2()).run()
    assert capsys.readouterr().out.count("SCF progress") == mf.cycles
    assert len(job.records) == 1
    assert mf.timings["wall_seconds"] > 0
    assert mf.last_record.fields["advance_evaluations"] == mf.cycles
    assert mf.diagnostics().converged
    assert len(mf.history["energy"]) == mf.cycles
    assert np.isnan(mf.history["energy_change"][0])
    assert len([1 for line in (tmp_path / "events.jsonl").read_text().splitlines()
                if json.loads(line)["event"] == "cycle"]) == mf.cycles


def test_full_archive_and_metadata_only_reads(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    from gradscf import mp

    def no_lazy_work(*args, **kwargs):
        pytest.fail("A calculation summary must not request a new response reference or density")

    calls = []
    build = scf.RHF._build_scf_result

    def counted(*args, **kwargs):
        calls.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(scf.RHF, "_build_scf_result", counted)
    monkeypatch.setattr(scf.RHF, "make_rdm1", no_lazy_work)
    monkeypatch.setattr(scf.RHF, "to_reference", no_lazy_work)
    with io.record(tmp_path, verbose=0, save="full", memory=True, checkpoint="restart") as job:
        mf = scf.RHF(h2()).run()
        calculation = mp.MP2(mf).run()
        assert len(calls) == 1
    assert job.records[1].parent_id == job.records[0].key
    path = tmp_path / "results.h5"
    assert not io.load(path, arrays=()).arrays
    full = io.load(path, key=job.records[0].key)
    np.testing.assert_allclose(full.fock_matrix, mf.scf_result.fock_matrix)
    restart = io.load(tmp_path / "checkpoints/scf_0001.chk")
    assert "fock_matrix" not in restart.arrays
    assert io.load(path).correlation_energy == pytest.approx(calculation.e_corr)
    assert "t2" in io.load(path).arrays
    assert not (tmp_path / "checkpoints/mp_0001.chk").exists() or "t2" not in io.load(
        tmp_path / "checkpoints/mp_0001.chk").arrays


def test_no_runtime_files_under_jax_transform(tmp_path):
    from gradscf.io._hooks import recorded

    class Probe:
        @recorded("scf")
        def kernel(self, x):
            return x * x

    with io.record(tmp_path, verbose=0, save="none") as job:
        run = Probe().kernel
        assert jax.jit(run)(2.) == 4
        assert jax.grad(run)(2.) == 4
        assert not job.records
    assert (tmp_path / "events.jsonl").read_bytes() == b""


def test_complex_gradient_and_nonfinite_propagation(tmp_path):
    pytest.importorskip("h5py")
    with io.record(tmp_path, verbose=0, save="full") as job:
        _, grad = job.value_and_grad(lambda x: jnp.real(jnp.vdot(x, x)), jnp.array([1.+2.j]))
        _, invalid = job.value_and_grad(jnp.sqrt, -1.)
    assert not job.records[-1].fields["gradient_finite"] and np.isnan(invalid)
    restored = io.load(tmp_path / "results.h5", key=job.records[0].key)
    assert restored.value_and_grad_0.dtype == grad.dtype
    np.testing.assert_array_equal(restored.value_and_grad_0, grad)
    event = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])
    assert event["fields"]["gradient_norm"] is None


def test_ofdft_reports_component_energies(tmp_path):
    from gradscf import ofdft

    with io.record(tmp_path, save="restart", verbose=0):
        calculation = ofdft.OFDFT(h2(), xc=None, tolerance=1e-8).run()
    saved = io.load(tmp_path / "results.h5")
    assert saved.converged
    np.testing.assert_allclose(saved.energy, calculation.e_tot)
    np.testing.assert_allclose(saved.kinetic_energy, calculation.result.components.kinetic)
    np.testing.assert_array_equal(saved.coefficients, calculation.result.coefficients)


def test_buffered_cycles_flush_at_method_boundary(tmp_path, monkeypatch):
    from gradscf.io import logger

    def unexpected(*args):
        pytest.fail("Quiet recording should not format human-readable output")

    monkeypatch.setattr(logger, "cycle_line", unexpected)
    monkeypatch.setattr(logger, "summary", unexpected)
    with io.record(tmp_path, verbose=0, save="none") as job:
        mf = scf.RHF(h2()).run()
        rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert [r["event"] for r in rows] == ["cycle"] * mf.cycles + ["result"]
        assert rows[-1]["key"] == job.records[-1].key
