"""Recorded orbital steps and CASSCF warm starts use the same physical solver."""
from dataclasses import replace

import numpy as np
import pytest

from gradscf import gto, io, mc, scf


@pytest.fixture(scope="module")
def optimized():
    mf = scf.RHF(gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", unit="Angstrom")).run()
    with io.record(None, verbose=0, save="none"):
        model = _model(mf).run()
    assert model.converged
    return model


def _model(mf, **kw):
    return mc.CASSCF(mf, 2, (1, 1), spin2=0, solver="dense", **kw)


def test_macro_history_is_chronological_scalar_and_opt_in(optimized):
    result = optimized.result
    history = optimized.iteration_history
    count = int(result.iterations)
    assert count > 1 and all(v.shape == (count,) for v in history.values())
    assert history["accepted"].all()
    np.testing.assert_allclose(history["energy"][-1], optimized.e_tot, atol=1e-12, rtol=0)
    np.testing.assert_allclose(history["energy_change"][1:], np.diff(history["energy"]), atol=1e-12)
    np.testing.assert_allclose(history["ci_residual"][-1], result.ci_residual, atol=1e-12)
    np.testing.assert_allclose(history["gradient"][-1], np.max(abs(result.orbital_gradient)), atol=1e-12)
    plain = _model(optimized.mf).run()
    assert not plain.iteration_history and plain.result.iterations == result.iterations
    np.testing.assert_allclose(plain.e_tot, optimized.e_tot, atol=1e-12, rtol=0)


def test_restart_uses_both_optimized_orbitals_and_ci_phase(optimized, tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "casscf.h5"
    io.save(path, optimized)
    checkpoint = io.load(path)
    for column, values in optimized.iteration_history.items():
        np.testing.assert_array_equal(checkpoint.history[column], values)
    flipped = replace(checkpoint, arrays={**checkpoint.arrays, "ci_coeff": -checkpoint.ci_coeff})
    with io.record(None, verbose=0, save="none"):
        resumed = _model(optimized.mf).run(restart=flipped)
    assert resumed.converged and resumed.result.iterations == 0
    assert all(len(column) == 0 for column in resumed.iteration_history.values())
    np.testing.assert_allclose(resumed.result.ci_coeff, flipped.ci_coeff, atol=1e-9)
    np.testing.assert_allclose(resumed.e_tot, optimized.e_tot, atol=1e-10, rtol=0)
    resumed.run(restart=path)
    assert resumed.converged and not resumed.iteration_history


def test_restart_selected_archive_entry(optimized, tmp_path):
    pytest.importorskip("h5py")
    directory = tmp_path / "record"
    with io.record(directory, verbose=0, save="restart"):
        _model(optimized.mf).run()
        mc.CASCI(optimized.mf, 2, (1, 1), spin2=0, solver="dense").run()
    path = directory / "results.h5"
    resumed = _model(optimized.mf).run(restart=path, key="mc_0001")
    assert resumed.converged and resumed.result.iterations == 0
    np.testing.assert_allclose(resumed.e_tot, optimized.e_tot, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="CASSCF"):
        resumed.run(restart=path)


def test_incompatible_or_corrupt_restart_rejected_before_solve(optimized, tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    path = tmp_path / "casscf.h5"
    io.save(path, optimized)
    saved = io.load(path)
    obj = _model(optimized.mf)
    monkeypatch.setattr(obj, "_solve", lambda *args: pytest.fail("invalid checkpoint reached solve"))
    for field, bad in (("fingerprint", "wrong"), ("spin2", 2), ("converged", False),
                       ("nelecas", (2, 0)), ("ncas", 1), ("csf_count", 1)):
        with pytest.raises(ValueError):
            obj.run(restart=replace(saved, fields={**saved.fields, field: bad}))
    for name, bad in (("active", saved.active[::-1]), ("core", (1,)),
                      ("ci_coeff", saved.ci_coeff * 2), ("ci_coeff", saved.ci_coeff[:1]),
                      ("mo_coeff", saved.mo_coeff[:, :-1]), ("mo_coeff", saved.mo_coeff * 2),
                      ("mo_coeff", saved.mo_coeff + np.nan)):
        with pytest.raises(ValueError):
            obj.run(restart=replace(saved, arrays={**saved.arrays, name: bad}))
    with pytest.raises(ValueError):
        obj.run(restart=saved, ci0=saved.ci_coeff)
    with pytest.raises(ValueError):
        obj.run(restart=saved, key=saved.key)
    with pytest.raises(ValueError):
        obj.run(restart=path, key="absent")


def test_stale_casscf_cannot_export_changed_reference(optimized, monkeypatch, tmp_path):
    monkeypatch.setattr(optimized.mf, "mo_coeff", -optimized.mf.mo_coeff)
    with pytest.raises(RuntimeError, match="changed"):
        io.save(tmp_path / "stale.chk", optimized)
    assert not (tmp_path / "stale.chk").exists()
