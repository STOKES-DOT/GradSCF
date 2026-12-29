"""Restricted density warm starts retained at actual SCF cycle boundaries."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dft, gto, io, scf
from gradscf.io import progress


h5py = pytest.importorskip("h5py")


def _mol():
    return gto.M(atom="He 0 0 0; H 0 0 .8", charge=1, basis="3-21g")


def test_density_progress_is_a_guarded_warm_start(tmp_path, monkeypatch, capsys):
    path, accepted = tmp_path / "state.progress", tmp_path / "accepted.h5"
    written = []
    real = progress.write_progress

    def record(*args, **kwargs):
        result = real(*args, **kwargs)
        written.append(kwargs["step"])
        return result

    monkeypatch.setattr(progress, "write_progress", record)
    with io.record(None, verbose=4, log_mode="live", save="none"):
        partial = scf.RHF(_mol(), max_cycle=3, chkfile=accepted).run(
            progress_file=path, checkpoint_interval=1)
    assert not partial.converged and not accepted.exists()
    assert written == [1, 2, 3]
    assert capsys.readouterr().out.count("SCF progress") == 3
    with h5py.File(path) as saved:
        np.testing.assert_allclose(saved["arrays/density_matrix"], partial.make_rdm1(), atol=1.e-12)
        assert not saved["fields"].get("converged")
    with pytest.raises(ValueError, match="schema"):
        io.load(path)
    baseline = scf.RHF(_mol(), init_guess=partial.make_rdm1()).run()
    resumed = scf.RHF(_mol(), chkfile=accepted).run(
        resume=path, progress_file=path, checkpoint_interval=2)
    assert resumed.converged and baseline.cycles == resumed.cycles
    last = 3 + resumed.cycles
    assert written[3:] == [*range(4, last, 2), last]
    np.testing.assert_allclose(io.load(accepted).total_energy, baseline.e_tot, atol=1.e-11, rtol=0.)
    assert resumed.to_reference().nocc == 1


def test_direct_cam_density_and_progress_preserve_cycle_count(tmp_path):
    from gradscf.dft.xc import load_jax_xc, MissingJAXXCError

    try:
        load_jax_xc()
    except MissingJAXXCError:
        pytest.skip("CAM-B3LYP requires jax_xc")
    options = dict(xc="cam-b3lyp", grids_level=0, grid_block_size=256,
                   jk_backend="direct", direct_scf_tol=1.e-12, max_cycle=3)
    with io.record(None, verbose=0, save="none"):
        plain = dft.RKS(_mol(), **options).run()
        observed = dft.RKS(_mol(), **options).run(
            progress_file=tmp_path / "cam.progress", checkpoint_interval=2)
    assert plain.cycles == observed.cycles
    for attr in ("advance_evaluations", "fresh_evaluations"):
        assert getattr(plain.scf_result, attr) == getattr(observed.scf_result, attr)
    np.testing.assert_allclose(plain.e_tot, observed.e_tot, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(plain.make_rdm1(), observed.make_rdm1(), atol=1.e-12, rtol=0.)


def test_progress_writer_is_absent_from_implicit_response(tmp_path):
    from gradscf_tools.molecular_response import MolecularEnergy

    mf = scf.RHF(_mol(), conv_tol=1.e-13, conv_tol_grad=1.e-10, conv_tol_density=1.e-11)
    mf.run(progress_file=tmp_path / "rhf.progress", checkpoint_interval=1)
    model = MolecularEnergy(mf, forward="reference")
    x = model.coordinates
    v = jnp.zeros_like(x).at[1, 2].set(1.)
    assert "io_callback" not in str(jax.make_jaxpr(jax.grad(model))(x))
    tangent = jax.jvp(model, (x,), (v,))[1]
    assert abs(float(tangent)) > 1.e-5
    np.testing.assert_allclose(tangent, jax.grad(model)(x)[1, 2], atol=1.e-10, rtol=0.)


def test_density_progress_rejects_wrong_source_and_tracing(tmp_path):
    path = tmp_path / "state.progress"
    mol = _mol()
    mf = scf.RHF(mol, max_cycle=1)
    with pytest.raises(ValueError, match="checkpoint_interval"):
        mf.run(progress_file=path, checkpoint_interval=0)
    with pytest.raises(ValueError, match="separate"):
        scf.RHF(mol, chkfile=path).run(progress_file=path)
    with pytest.raises(ValueError, match="eager"):
        jax.jit(lambda: mf.run(progress_file=path).e_tot)()
    assert not path.exists()
    mf.kernel(progress_file=path)
    with pytest.raises(ValueError, match="identity"):
        scf.RHF(replace(mol, cart=True)).run(resume=path)
    with pytest.raises(ValueError, match="identity"):
        dft.RKS(mol, xc="pbe").run(resume=path)
    with pytest.raises(ValueError, match="identity"):
        scf.RHF(mol, jk_backend="direct").run(resume=path)
    with pytest.raises(ValueError, match="existing"):
        mf.run(progress_file=path)
    with h5py.File(path, "r+") as state:
        state["arrays/density_matrix"][0, 0] = np.nan
    with pytest.raises(ValueError, match="density"):
        mf.run(resume=path)
