"""Detailed wall time is opt-in and observes existing host boundaries only."""
import numpy as np
import pytest

from gradscf import gto, scf, cc, io


@pytest.mark.parametrize("jk", ["full", "direct", "df"])
def test_detailed_scf_and_posthf_timings(tmp_path, jk):
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")

    def calc():
        mf = scf.RHF(mol, jk_backend=jk)
        if jk == "df":
            mf.density_fit("weigend")
        return mf.run()

    with io.record(tmp_path/"basic", verbose=0) as basic:
        reference = calc()
    assert set(reference.timings) == {"wall_seconds"}
    with io.record(tmp_path/"detail", verbose=0, profile="detailed") as detailed:
        mf = calc()
        if jk == "full":
            model = cc.CCSD(mf).run()
    assert mf.cycles == reference.cycles
    np.testing.assert_allclose(mf.e_tot, reference.e_tot, atol=1e-12, rtol=0)
    assert mf.timings["stage_basis_plan_seconds"] >= 0.
    assert mf.timings["stage_one_electron_seconds"] >= 0.
    assert ("stage_two_electron_seconds" in mf.timings) == (jk != "direct")
    assert not any("grid" in k for k in mf.timings)
    for entry in detailed.records:
        stages = [value for name, value in entry.fields.items() if name.startswith("stage_")]
        assert entry.timing_kind == "synchronized_host_stages"
        assert all(value >= 0 for value in stages)
        assert sum(stages) == pytest.approx(entry.wall_seconds, abs=1e-9)
    if jk == "full":
        assert model.converged
        assert detailed.records[1].stage_cc_solve_seconds > 0.
        assert detailed.records[1].stage_reference_and_ao2mo_seconds > 0.
    assert basic.records[0].method == detailed.records[0].method


def test_profile_off_and_bad_profile(tmp_path):
    with pytest.raises(ValueError, match="profile"):
        io.record(tmp_path, profile="unknown")
    with io.record(tmp_path, profile="off", verbose=0):
        mf = scf.RHF(gto.M(atom="He 0 0 0", basis="sto-3g")).run()
    assert not mf.timings
