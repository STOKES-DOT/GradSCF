"""CASSCF continuation retains the macrostate and the Davidson guard vector."""
import jax
import numpy as np
import pytest

from gradscf import gto, io, mc, scf

h5py = pytest.importorskip("h5py")


@pytest.fixture(scope="module")
def mf():
    return scf.RHF(gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", unit="Angstrom")).run()


def _model(mf, **kw):
    return mc.CASSCF(mf, 2, (1, 1), spin2=0, **kw)


def test_interrupted_davidson_resume_never_repeats_seed(mf, tmp_path, monkeypatch):
    from gradscf.io import progress
    from gradscf.mc import orbitals

    path = tmp_path / "mc.progress"
    with io.record(None, verbose=0, save="none"):
        full = _model(mf).run()
    assert full.converged and full.result.iterations > 2
    original = progress.write_progress

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(progress, "write_progress", interrupt)
        with pytest.raises(InterruptedError):
            _model(mf).run(progress_file=path, checkpoint_interval=2)
    before = path.read_bytes()
    with h5py.File(path) as file:
        assert file.attrs["step"] == 2
        guard = file["arrays/guard"][()]
        assert guard.shape == full.result.ci_coeff.shape
        assert np.isfinite(guard).all()

    evaluate = orbitals._solve_casci

    def guard_required(*args, **kwargs):
        assert kwargs.get("guard0") is not None, "The saved seed was solved again"
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(orbitals, "_solve_casci", guard_required)
    continued = _model(mf, max_cycle=80).run(resume=path)
    assert path.read_bytes() == before
    assert continued.converged and continued.result.iterations == full.result.iterations
    for key, expected in full.iteration_history.items():
        np.testing.assert_allclose(continued.iteration_history[key], expected, atol=1e-12, rtol=0)
    for key in ("total_energy", "mo_coeff", "ci_coeff", "orbital_gradient"):
        np.testing.assert_allclose(getattr(continued.result, key), getattr(full.result, key),
                                   atol=1e-12, rtol=0)
    with h5py.File(path, "r+") as file:
        file["arrays/guard_valid"][()] = True
        file["arrays/guard"][:] = file["arrays/ci_coeff"][:]
    with pytest.raises(ValueError, match="guard"):
        _model(mf).run(resume=path)


def test_dense_progress_budget_validation_and_corruption(mf, tmp_path):
    path = tmp_path / "dense.progress"
    partial = _model(mf, solver="dense", max_cycle=1).run(progress_file=path)
    assert not partial.converged
    for change in (dict(conv_tol=1e-8), dict(active=(2, 1)), dict(max_cycle=1)):
        with pytest.raises(ValueError):
            _model(mf, solver="dense", **change).run(resume=path)
    with pytest.raises(ValueError):
        _model(mf).run(resume=path)
    with pytest.raises(ValueError):
        _model(mf).run(restart=path, resume=path)
    with pytest.raises(ValueError):
        _model(mf).run(resume=path, ci0=partial.result.ci_coeff)
    resumed = _model(mf, solver="dense").run(resume=path, progress_file=path, checkpoint_interval=4)
    assert resumed.converged
    np.testing.assert_allclose(resumed.e_tot, -7.881045251314651, atol=2e-9, rtol=0)
    for name in ("ci_coeff", "mo_coeff", "rdm1", "rdm2", "history_ci_residual"):
        with h5py.File(path, "r+") as file:
            assert file.attrs["step"] > 1
            data = file["arrays/" + name]
            original = data[:]
            data[:] = -1. if name == "history_ci_residual" else 0.
        with pytest.raises(ValueError):
            _model(mf, solver="dense").run(resume=path)
        with h5py.File(path, "r+") as file:
            file["arrays/" + name][:] = original


def test_progress_role_and_eager_guards(mf, tmp_path):
    path = tmp_path / "accepted.chk"
    model = _model(mf)
    model.chkfile = path
    with pytest.raises(ValueError):
        model.run(progress_file=path)
    with pytest.raises(ValueError):
        _model(mf).run(checkpoint_interval=1)
    with pytest.raises(ValueError):
        mc.CASCI(mf, 2, (1, 1), spin2=0).run(progress_file=path)
    with pytest.raises(ValueError, match="eager"):
        jax.jit(lambda: _model(mf).run(progress_file=path).e_tot)()
    assert not path.exists()
