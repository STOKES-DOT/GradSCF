"""Post-HF result snapshots use only existing fields and explicit energy differences."""

import numpy as np
import pytest

from gradscf import cc, ci, fci, gto, io, mc, mp, scf


@pytest.fixture(scope="module")
def hf():
    return scf.RHF(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g"), grids_level=0).run()


def test_mp_correction_order_and_spin_are_not_counted_twice(tmp_path, hf):
    pytest.importorskip("h5py")
    with io.record(tmp_path, verbose=4, save="summary") as job:
        calculation = mp.MP3(hf).run()
    record, = job.records
    assert record.method == "MP3"
    fields = record.fields
    np.testing.assert_allclose(fields["corrections"], [calculation.e2, calculation.e3])
    np.testing.assert_allclose(fields["e2_same_spin"] + fields["e2_opposite_spin"], calculation.e2)
    np.testing.assert_allclose(fields["correlation_energy"], calculation.e_corr)
    np.testing.assert_allclose(fields["reference_energy"] + fields["correlation_energy"],
                               calculation.e_tot)
    assert "correlation_energy" in (tmp_path / "calculation.log").read_text()
    snapshot = io.load(tmp_path / "results.h5")
    np.testing.assert_allclose(snapshot.fields["total_energy"], calculation.e_tot)
    assert "t2" not in snapshot.arrays


def test_ci_multiroot_and_cis_d_report_different_energy_kinds(tmp_path, hf):
    with io.record(tmp_path, verbose=4, save="none") as job:
        ci_roots = ci.CISD(hf, solver="dense", nroots=2).run()
        excited = ci.CIS_D(hf, solver="dense").run()
    roots, corrected = job.records
    assert (roots.method, corrected.method) == ("CISD", "CIS(D)")
    np.testing.assert_allclose(roots.fields["total_energy"], ci_roots.e_tot)
    np.testing.assert_allclose(roots.fields["correlation_energy"], ci_roots.e_corr)
    fields = corrected.fields
    assert "correlation_energy" not in fields
    np.testing.assert_allclose(fields["cis_energies"], excited.e_cis)
    np.testing.assert_allclose(fields["cis_d_correction"], excited.correction)
    np.testing.assert_allclose(fields["excitation_energies"], excited.e)


def test_cc_triples_leave_ground_state_intact(tmp_path):
    mf = scf.RHF(gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g"), grids_level=0).run()
    with io.record(tmp_path, verbose=4, save="none") as job:
        model = cc.CCSD(mf).run()
        energy = model.e_tot
        correction = model.ccsd_t()
    ground, triples = job.records
    assert (ground.method, triples.method) == ("CCSD", "CCSD(T)")
    assert abs(float(correction)) > 1e-12
    np.testing.assert_allclose(model.e_tot, energy)
    np.testing.assert_allclose(ground.fields["total_energy"], energy)
    np.testing.assert_allclose(triples.fields["triples_correction"], correction)
    np.testing.assert_allclose(triples.fields["total_energy"], energy + correction)
    np.testing.assert_allclose(triples.fields["correlation_energy"], model.e_corr + correction)


def test_fci_and_casci_retain_hf_reference_and_csf_state(tmp_path, hf):
    pytest.importorskip("h5py")
    with io.record(tmp_path, verbose=4, save="restart") as job:
        full = fci.FCI(hf, solver="dense").run()
        active = mc.CASCI(hf, 2, (1, 1), spin2=0, solver="dense").run()
    assert [rec.method for rec in job.records] == ["FCI", "CASCI"]
    for rec in job.records:
        np.testing.assert_allclose(rec.fields["reference_energy"], hf.e_tot)
        np.testing.assert_allclose(rec.fields["correlation_energy"], full.e_tot - hf.e_tot)
        np.testing.assert_allclose(rec.fields["total_energy"], full.e_tot)
    restored = io.load(tmp_path / "results.h5")
    np.testing.assert_allclose(restored.arrays["ci_coeff"], active.result.ci_coeff)
    np.testing.assert_allclose(restored.arrays["mo_coeff"], active.result.mo_coeff)


def test_ump2_separate_spin_blocks_roundtrip(tmp_path):
    pytest.importorskip("h5py")
    h = np.diag([-1., -.3, .4])
    g = np.zeros((3,) * 4)
    reference = ci.UnrestrictedReference((h, h), (g, g, g), (2, 1))
    with io.record(tmp_path, save="full"):
        model = mp.MP2(reference).run()
    snapshot = io.load(tmp_path / "results.h5")
    assert snapshot.method == "UMP2" and "e3" not in snapshot.fields
    for key, block in zip(("t2_aa", "t2_ab", "t2_bb"), model.t2, strict=True):
        np.testing.assert_array_equal(snapshot.arrays[key], block)
