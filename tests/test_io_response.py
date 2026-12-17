"""Molecular response records reuse solved roots, amplitudes and source links."""

import json

import numpy as np
import pytest

from gradscf import bse, gto, gw, io, scf, tdscf


pytest.importorskip("h5py")


def _h2():
    return scf.RHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g"),
                   grids_level=0, conv_tol=1e-12).run()


def _no_property(*args, **kwargs):
    pytest.fail("Recording must not compute transition properties")


def _snapshots(folder, job):
    rows = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    results = [row for row in rows if row["event"] == "result"]
    assert [row["key"] for row in results] == [r.key for r in job.records]
    snapshots = []
    for row, record in zip(results, job.records):
        assert not record.arrays
        archived = io.load(folder / "results.h5", key=record.key)
        assert archived.method == row["method"] == record.method
        assert archived.parent_id == row["parent_id"] == record.parent_id
        for key in ("excitation_energies", "qp_energy", "reference_weight"):
            if key in record.fields:
                np.testing.assert_array_equal(row["fields"][key], archived.fields[key])
        snapshots.append(archived)
    return snapshots


def test_tda_and_tddft_record_sibling_roots(tmp_path, monkeypatch):
    for method in (tdscf.TDA, tdscf.TDDFT):
        monkeypatch.setattr(method, "oscillator_strength", _no_property)
        monkeypatch.setattr(method, "transition_dipole", _no_property)
    with io.record(tmp_path, save="restart", verbose=0) as job:
        mf = _h2()
        tda = tdscf.TDA(mf, nstates=1).kernel()
        td = tdscf.TDDFT(mf, nstates=1).kernel()
    parent, single, full = _snapshots(tmp_path, job)
    assert (single.method, full.method) == ("TDA", "TDDFT")
    assert single.parent_id == full.parent_id == parent.key
    for snapshot, result in ((single, tda), (full, td)):
        assert np.all(snapshot.converged)
        np.testing.assert_array_equal(snapshot.excitation_energies, result.excitation_energies)
    np.testing.assert_array_equal(single.amplitudes, tda.amplitudes)
    np.testing.assert_array_equal(full.x_amplitudes, td.x_amplitudes)
    np.testing.assert_array_equal(full.y_amplitudes, td.y_amplitudes)


def test_gw_bse_records_coverage_and_screening(tmp_path, monkeypatch):
    monkeypatch.setattr(bse.BSE, "oscillator_strength", _no_property)
    monkeypatch.setattr(bse.BSE, "transition_dipole", _no_property)
    with io.record(tmp_path, save="restart", verbose=0) as job:
        mf = _h2()
        poles = gw.GW(mf, nw=24).run()
        roots = bse.BSE(poles, nroots=1).run()
    parent, charged, neutral = _snapshots(tmp_path, job)
    assert (charged.method, neutral.method) == ("GW", "BSE")
    assert charged.parent_id == parent.key and neutral.parent_id == charged.key
    np.testing.assert_array_equal(charged.qp_computed_mask, [True, True])
    np.testing.assert_array_equal(charged.qp_energy, poles.result.mo_energy)
    np.testing.assert_array_equal(charged.converged_mask, poles.result.converged_mask)
    np.testing.assert_array_equal(charged.qp_residual, poles.result.qp_residual)
    np.testing.assert_array_equal(charged.qp_weight, poles.result.qp_weight)
    assert "sigma_qp" not in charged.arrays
    assert neutral.screening_valid and np.all(neutral.converged)
    np.testing.assert_array_equal(neutral.excitation_energies, roots.e)
    np.testing.assert_array_equal(neutral.residual_norms, roots.result.residual_norms)
    np.testing.assert_array_equal(neutral.response_valid, roots.result.response_valid)
    np.testing.assert_array_equal(neutral.x_amplitudes, roots.result.x_amplitudes)


def test_rogw_xbse_records_reference_and_spin_sectors(tmp_path):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", unit="Bohr", basis="sto-3g", spin=1)
    with io.record(tmp_path, save="restart", verbose=0) as job:
        mf = scf.ROHF(mol, grids_level=0).run()
        poles = gw.rogw(mf, frequency="poles")
        roots = bse.xbse(poles)
    parent, charged, neutral = _snapshots(tmp_path, job)
    assert (charged.method, neutral.method) == ("RO-GW", "X-BSE")
    assert charged.parent_id == parent.key and neutral.parent_id == charged.key
    np.testing.assert_array_equal(charged.qp_energy, poles.qp_energy)
    assert charged.frequency == "poles" and charged.starting_point == "scalar"
    assert neutral.reference_valid and neutral.reference_root == roots.reference_root
    np.testing.assert_array_equal(neutral.reference_weight, roots.reference_weight)
    assert set(roots.sectors) == {1, 3}
    for spin2, sector in roots.sectors.items():
        prefix = f"spin2_{spin2}_"
        np.testing.assert_array_equal(neutral.fields[prefix + "energies"], sector.e)
        np.testing.assert_array_equal(neutral.fields[prefix + "converged"], sector.roots.converged)
        np.testing.assert_array_equal(neutral.arrays[prefix + "vectors"], sector.roots.vectors)
