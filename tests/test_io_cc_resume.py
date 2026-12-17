"""True DIIS continuation, distinct from a converged amplitude warm start."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import cc, gto, io, scf


@pytest.fixture(scope="module")
def hf():
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")
    return scf.RHF(mol, grids_level=0).run()


@pytest.mark.parametrize("interval, interruption", [(1, 1), (2, 4)])
def test_resume_interrupted_ccsd_after_completed_cycle(tmp_path, hf, monkeypatch, interval, interruption):
    pytest.importorskip("h5py")
    path = tmp_path / "cc.progress"
    options = dict(diis_space=3, diis_start_cycle=2, damping=.15)
    with io.record(None, save="none", verbose=0):
        continuous = cc.CCSD(hf, **options).run()
    assert continuous.result.iterations > interruption

    from gradscf.io import progress
    write = progress.write_progress
    steps = []

    def interrupt(filename, **kwargs):
        write(filename, **kwargs)
        steps.append(kwargs["step"])
        if kwargs["step"] == interruption:
            raise InterruptedError("simulated interruption after atomic write")

    with monkeypatch.context() as patch:
        patch.setattr(progress, "write_progress", interrupt)
        with pytest.raises(InterruptedError):
            cc.CCSD(hf, **options).run(progress_file=path, checkpoint_interval=interval)
    assert steps == list(range(interval, interruption + 1, interval))
    saved = path.read_bytes()
    resumed = cc.CCSD(hf, **options).run(resume=path)
    assert path.read_bytes() == saved
    assert resumed.converged and resumed.result.iterations == continuous.result.iterations
    np.testing.assert_allclose(resumed.e_tot, continuous.e_tot, atol=1e-12, rtol=0)
    for key, values in continuous.iteration_history.items():
        np.testing.assert_allclose(resumed.iteration_history[key], values, atol=1e-12, rtol=0)
    if interruption > options["diis_space"]:
        extended = cc.CCSD(hf, **options).run(resume=path, progress_file=path, checkpoint_interval=2)
        assert path.read_bytes() != saved
        assert extended.result.iterations == resumed.result.iterations
        np.testing.assert_allclose(extended.e_tot, resumed.e_tot, atol=1e-12, rtol=0)


def test_resume_requires_matching_physical_and_iteration_state(tmp_path, hf, monkeypatch):
    pytest.importorskip("h5py")
    path = tmp_path / "cc.progress"
    partial = cc.CCSD(hf, max_cycle=2).run(progress_file=path, checkpoint_interval=2)
    assert not partial.converged
    assert cc.CCSD(hf).run(resume=path).converged
    for changes in (dict(diis_space=4), dict(damping=.1), dict(level_shift=.2),
                    dict(residual_tol=1e-7), dict(frozen=1), dict(max_cycle=1)):
        with pytest.raises(ValueError):
            cc.CCSD(hf, **changes).run(resume=path)
    with pytest.raises(ValueError):
        cc.CCD(hf).run(resume=path)
    with pytest.raises(ValueError):
        cc.CCSD(hf).kernel(t1=partial.t1, resume=path)
    with pytest.raises(ValueError):
        cc.CCSD(hf).run(restart=path, resume=path)
    with pytest.raises(ValueError):
        cc.CCSD(hf).run(progress_file=path, checkpoint_interval=0)
    with pytest.raises(ValueError):
        cc.CCSD(hf).run(checkpoint_interval=2)
    from gradscf.io import progress
    read = progress.read_progress

    def corrupted(*args, **kwargs):
        state = read(*args, **kwargs)
        return replace(state, arrays={**state.arrays,
                                      "diis_vectors": state.arrays["diis_vectors"].astype(np.float32)})

    monkeypatch.setattr(progress, "read_progress", corrupted)
    with pytest.raises(ValueError, match="precision"):
        cc.CCSD(hf).run(resume=path)


def test_resume_preserves_unrestricted_diis_and_validates_hamiltonian(tmp_path):
    pytest.importorskip("h5py")
    h = np.diag([-1., -.3, .4])
    v = np.array([[0., 0., .2], [0., 0., .1], [.2, .1, 0.]])
    g = np.einsum("pq,rs->pqrs", v, v)
    ref = cc.UnrestrictedReference((h, h), (g, g, g), (2, 1))
    path = tmp_path / "ucc.progress"
    partial = cc.UCCSD(ref, max_cycle=2).run(progress_file=path, checkpoint_interval=2)
    assert not partial.converged
    resumed = cc.UCCSD(ref).run(resume=path)
    with io.record(None, save="none", verbose=0):
        continuous = cc.UCCSD(ref).run()
    assert resumed.converged and continuous.result.iterations == resumed.result.iterations
    np.testing.assert_allclose(resumed.iteration_history["energy"],
                               continuous.iteration_history["energy"], atol=1e-12, rtol=0)
    for block, other in zip((*resumed.t1, *resumed.t2), (*continuous.t1, *continuous.t2)):
        np.testing.assert_allclose(block, other, atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        cc.UCCSD(replace(ref, h1=(h + .01, h))).run(resume=path)


def test_progress_io_rejects_tracing_and_protects_completed_checkpoint(tmp_path, hf):
    model = cc.CCSD(hf)
    model.chkfile = tmp_path / "complete.chk"
    with pytest.raises(ValueError):
        model.run(progress_file=model.chkfile)
    path = tmp_path / "cc.progress"
    with pytest.raises(ValueError, match="eager"):
        jax.jit(lambda x: model.run(progress_file=path).e_tot + x)(jnp.array(0.))
    assert not path.exists() and not model.chkfile.exists()


def test_cc_rejects_negative_residual_or_change(tmp_path, hf, monkeypatch):
    from gradscf.io import progress
    path = tmp_path / "cc.progress"
    cc.CCSD(hf, max_cycle=2).run(progress_file=path)
    read = progress.read_progress

    def corrupted(*args, **kwargs):
        state = read(*args, **kwargs)
        state.arrays["history"][-1, 1:] = [-.1, -.3]
        return state

    monkeypatch.setattr(progress, "read_progress", corrupted)
    with pytest.raises(ValueError, match="negative"):
        cc.CCSD(hf).run(resume=path)


def test_cc_rejects_changed_transformed_interaction(tmp_path, hf, monkeypatch):
    path = tmp_path / "cc.progress"
    cc.CCSD(hf, max_cycle=2).run(progress_file=path)
    old = cc.CCSD._restricted_integrals

    def modified(*args, **kwargs):
        ints = old(*args, **kwargs)
        return ints._replace(vvvv=ints.vvvv + 0.01)

    monkeypatch.setattr(cc.CCSD, "_restricted_integrals", modified)
    with pytest.raises(ValueError, match="identity"):
        cc.CCSD(hf).run(resume=path)
