"""Optical properties are separate observations of existing molecular roots."""
import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, io, mc, scf, tdscf
from gradscf.tools import spectra


@pytest.fixture(scope="module")
def hf():
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", unit="Angstrom")
    return scf.RHF(mol, grids_level=0, conv_tol=1e-12).run()


@pytest.mark.parametrize("driver", [tdscf.TDA, tdscf.TDDFT])
def test_td_properties_link_to_requested_roots_only(hf, driver, tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    td = driver(hf, nstates=1)
    calls = []
    dipoles = spectra.transition_dipoles

    def counted(*args, **kwargs):
        calls.append(1)
        return dipoles(*args, **kwargs)

    monkeypatch.setattr(spectra, "transition_dipoles", counted)
    with io.record(tmp_path, verbose=0, checkpoint="restart") as job:
        td.kernel()
        assert not calls and len(job.records) == 1
        strength = td.oscillator_strength()
        # The internal dipole calculation produces no standalone dipole record.
        assert len(calls) == 1 and len(job.records) == 2
        dipole = td.transition_dipoles()
        assert len(calls) == 2 and len(job.records) == 3
        assert job.property(td, "transition_dipole", dipole, unit="e a0") is dipole
        roots, first, second = job.records
        assert first.parent_id == second.parent_id == roots.key
        assert first.unit == "dimensionless" and first.name == "oscillator_strength"
        assert second.unit == "e a0" and second.name == "transition_dipole"
        np.testing.assert_array_equal(first.value, strength)
        np.testing.assert_array_equal(second.value, dipole)
        td.kernel()
        td.oscillator_strength()
        assert job.records[-1].parent_id == job.records[-2].key != roots.key
    for item in (first, second):
        snapshot = io.load(tmp_path / "results.h5", key=item.key)
        np.testing.assert_array_equal(snapshot.value, item.value)
        assert snapshot.parent_id == roots.key
    assert not list((tmp_path / "checkpoints").glob("property_*.chk"))
    assert io.load(tmp_path / "results.h5").key == job.records[-2].key
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert sum(row["event"] == "result" for row in rows) == 5


def test_bse_optical_data_and_stale_source(hf):
    poles = gw.GW(hf, nw=24).run()
    roots = bse.BSE(poles, nroots=1)
    with io.record(None, verbose=0) as job:
        roots.kernel()
        dipoles = roots.transition_dipole()
        strengths = roots.oscillator_strength()
        primary, mu, osc = job.records
        assert mu.parent_id == osc.parent_id == primary.key
        np.testing.assert_array_equal(mu.value, dipoles)
        np.testing.assert_array_equal(osc.value, strengths)
        np.testing.assert_allclose(osc.value, 2/3 * roots.e * np.sum(mu.value**2, axis=1), atol=1e-12)
        roots.nroots += 1
        with pytest.raises(RuntimeError, match="changed"):
            roots.oscillator_strength()
        assert len(job.records) == 3


def test_explicit_property_keeps_values_and_skips_transforms(hf):
    values = np.arange(3, dtype=float)
    with io.record(None, verbose=0) as job:
        assert job.property(hf, "example", values, unit="a0") is values
        values[0] = 99.
        np.testing.assert_array_equal(job.records[-1].value, [0., 1., 2.])
        assert job.records[-1].parent_id is None

        def loss(q):
            return job.property(hf, "example", q * q, unit="a0")

        assert jax.jit(jax.grad(loss))(2.) == 4.
        assert len(job.records) == 1
        with pytest.raises(TypeError):
            job.property(hf, "unused", lambda: pytest.fail("must not evaluate"), unit="a0")


def test_manual_spin_observable_is_linked_without_reevaluating(hf):
    with io.record(None, verbose=0) as job:
        model = mc.CASCI(hf, 2, (1, 1), spin2=0, solver="dense").run()
        spin, _ = model.spin_square()
        job.property(model, "spin_square", spin, unit="hbar^2")
    roots, observed = job.records
    assert observed.parent_id == roots.key
    assert observed.unit == "hbar^2" and observed.value == 0.


def test_oscillator_strength_response_skips_records_under_jvp_and_vjp(hf):
    reference = hf.to_reference()
    response = tdscf.TDA(reference, nstates=1)
    result = response.kernel()
    strength = response.oscillator_strength()[0]

    def intensity(scale):
        td = tdscf.TDA(reference, nstates=1)
        td._set_result(replace(result, amplitudes=result.amplitudes * scale))
        return td.oscillator_strength()[0]

    with io.record(None, verbose=0) as job:
        forward = jax.jvp(intensity, (1.,), (1.,))[1]
        reverse = jax.jit(jax.grad(intensity))(1.)
        assert not job.records
    assert strength > 0.
    np.testing.assert_allclose([forward, reverse], 2 * strength, atol=1e-12, rtol=0)


def test_td_property_returns_original_array_and_does_not_reread_lazy_reference(hf, monkeypatch):
    td = tdscf.TDA(hf, nstates=1)
    td.kernel()
    value = jnp.array([[1., 2., 3.]])
    seen = []
    source = td.molecule

    def molecule(self):
        seen.append(1)
        return source

    monkeypatch.setattr(tdscf.TDA, "molecule", property(molecule))
    monkeypatch.setattr(spectra, "transition_dipoles", lambda *a, **kw: value)
    with io.record(None, verbose=0) as job:
        assert td.transition_dipole() is value
        assert len(seen) == 1 and len(job.records) == 1
        np.testing.assert_array_equal(jax.jit(td.transition_dipole)(), value)
        assert len(job.records) == 1
