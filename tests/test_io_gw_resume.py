"""Exact eager GW continuation starts with the next outer map evaluation."""
import jax
import numpy as np
import pytest

from gradscf import gto, gw, io, scf


pytest.importorskip("h5py")


def _reference(distance=.74, spin=False):
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {distance}", basis="sto-3g")
    return (scf.UHF if spin else scf.RHF)(mol, grids_level=0, conv_tol=1e-12).run()


@pytest.fixture(scope="module")
def h2():
    return _reference()


def _solver(reference, method="evgw0", *, cycles=60, damp=.15):
    cls = gw.UGW if isinstance(reference, scf.UHF) else gw.GW
    controls = {"beta": 80.} if method == "scgw" else {}
    return cls(reference, method=method, nw=40, conv_tol=1e-6,
               max_cycle=cycles, damp=damp, **controls)


@pytest.mark.parametrize("method", ["evgw0", "evgw", "qsgw", "scgw"])
def test_resume_splices_history_without_repeating_the_previous_map(h2, method, tmp_path, monkeypatch):
    from gradscf.gw import evgw, qsgw, scgw

    module, function = {"qsgw": (qsgw, "_static_self_energy"),
                        "scgw": (scgw, "_scgw_step")}.get(method, (evgw, "_run_g0w0_residual"))
    original = getattr(module, function)
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, function, counted)
    with io.record(None, save="none", verbose=0):
        full = _solver(h2, method).run()
    total = len(calls)
    calls.clear()
    path = tmp_path / "outer.h5"
    interrupted = _solver(h2, method, cycles=2)
    with pytest.raises(ArithmeticError, match="converge"):
        interrupted.run(progress_file=path, checkpoint_interval=2)
    assert len(calls) == 2
    before = path.read_bytes()
    with io.record(None, save="none", verbose=0) as job:
        continued = _solver(h2, method).run(resume=path)
    assert path.read_bytes() == before and len(calls) == total
    for key, values in full.iteration_history.items():
        np.testing.assert_array_equal(job.records[-1].history[key], values)
        np.testing.assert_array_equal(interrupted.iteration_history[key], values[:2])
    if method == "scgw":
        assert continued.result.n_iter == full.result.n_iter
        np.testing.assert_array_equal(continued.result.total_energy, full.result.total_energy)
        np.testing.assert_array_equal(continued.result.green_iw, full.result.green_iw)
    else:
        np.testing.assert_array_equal(continued.mo_energy, full.mo_energy)
        np.testing.assert_array_equal(continued.mo_coeff, full.mo_coeff)


def test_unrestricted_window_resume_and_budget(tmp_path):
    path = tmp_path / "spin.h5"
    reference = _reference(spin=True)
    with pytest.raises(ArithmeticError):
        _solver(reference, cycles=1).run([0], progress_file=path, checkpoint_interval=1)
    with pytest.raises(ValueError, match="max_cycle"):
        _solver(reference, cycles=1).run([0], resume=path)
    resumed = _solver(reference).run([0], resume=path)
    full = _solver(reference).run([0])
    np.testing.assert_array_equal(resumed.mo_energy, full.mo_energy)
    np.testing.assert_array_equal(resumed.mo_energy[:, 1], reference.mo_energy[:, 1])


def test_progress_rejects_different_model_and_tracing(h2, tmp_path):
    path = tmp_path / "progress.h5"
    with pytest.raises(ArithmeticError):
        _solver(h2, cycles=1).run(progress_file=path, checkpoint_interval=1)
    before = path.read_bytes()
    for calc, orbs in [(_solver(h2, "evgw"), None), (_solver(h2, damp=.1), None),
                       (_solver(h2), [0]), (_solver(_reference(.8)), None)]:
        with pytest.raises(ValueError):
            calc.run(orbs, resume=path)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        _solver(h2).run(progress_file=path, checkpoint_interval=0)
    with pytest.raises(ValueError, match="progress_file"):
        _solver(h2).run(resume=path, checkpoint_interval=2)
    with pytest.raises(ValueError, match="G0W0"):
        _solver(h2, "g0w0").run(progress_file=path)
    with pytest.raises((RuntimeError, ValueError), match="JAX|trac"):
        jax.jit(lambda: _solver(h2).kernel(resume=path))()
    assert path.read_bytes() == before


def test_resume_to_new_file_keeps_absolute_step_count(h2, tmp_path):
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    with pytest.raises(ArithmeticError):
        _solver(h2, cycles=1).run(progress_file=first)
    before = first.read_bytes()
    with pytest.raises(ArithmeticError):
        _solver(h2, cycles=2).run(resume=first, progress_file=second)
    assert first.read_bytes() == before
    with pytest.raises(ValueError, match="max_cycle"):
        _solver(h2, cycles=2).run(resume=second)
    resumed = _solver(h2).run(resume=second)
    with io.record(None, save="none", verbose=0):
        original = _solver(h2).run()
    np.testing.assert_array_equal(resumed.mo_energy, original.mo_energy)
    np.testing.assert_array_equal(resumed.iteration_history["residual_norm"],
                                  original.iteration_history["residual_norm"])


def test_progress_cannot_replace_a_completed_checkpoint(h2, tmp_path):
    path = tmp_path / "reference.chk"
    io.save(path, h2)
    before = path.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        _solver(h2, cycles=1).run(progress_file=path)
    assert path.read_bytes() == before


def test_gw_resume_cannot_alias_final_snapshot(h2, tmp_path):
    path = tmp_path / "state.progress"
    with pytest.raises(ArithmeticError):
        _solver(h2, cycles=1).run(progress_file=path)
    before = path.read_bytes()
    model = _solver(h2)
    model.chkfile = tmp_path / "alias" / ".." / path.name
    with pytest.raises(ValueError, match="separate"):
        model.run(resume=path)
    assert path.read_bytes() == before


def test_frozen_spectrum_stays_fixed_on_gw_resume(h2, tmp_path, monkeypatch):
    from gradscf.gw._progress import OuterProgress
    path = tmp_path / "state.progress"
    with pytest.raises(ArithmeticError):
        _solver(h2, cycles=1).run([0], progress_file=path)
    take = OuterProgress.take

    def changed(self, name, shape, dtype):
        data = take(self, name, shape, dtype)
        return data.at[1].add(.001) if name == "spectrum" else data

    monkeypatch.setattr(OuterProgress, "take", changed)
    with pytest.raises(ValueError, match="frozen"):
        _solver(h2).run([0], resume=path)
