"""In-progress solver states must never replace accepted electronic results."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import io
from gradscf.io import archive, progress


def test_progress_roundtrip_isolated_and_atomic(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    path = tmp_path / "solver.progress"
    data = jnp.arange(48.).reshape(2, 24)
    monkeypatch.setattr(archive, "_TRANSFER_BYTES", 32)
    identity = progress.fingerprint({"x": data, "b": 4})
    assert identity == progress.fingerprint({"b": 4, "x": np.asarray(data)})
    assert identity != progress.fingerprint({"x": data.at[0, 0].set(-1), "b": 4})
    args = dict(method="test", identity=identity)
    progress.write_progress(path, **args, step=2, arrays={"x": data}, fields={"head": 2})
    state = progress.read_progress(path, **args)
    np.testing.assert_array_equal(data, state.x)
    assert state.step == state.head == 2
    with pytest.raises(ValueError):
        io.load(path)
    with pytest.raises(ValueError):
        progress.read_progress(path, method="other", identity=identity)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        progress.write_progress(path, method="test", identity="different", step=3, arrays={})
    with pytest.raises(ValueError):
        progress.write_progress(path, **args, step=1, arrays={})
    with pytest.raises(ValueError):
        progress.write_progress(path, **args, step=4, arrays={"bad/name": data})
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="eager"):
        jax.jit(lambda: progress.read_progress(path, **args).x)()


def test_progress_cannot_replace_unrelated_file_or_accepted_state(tmp_path):
    pytest.importorskip("h5py")
    for target in ("text", "accepted"):
        path = tmp_path / target
        if target == "text":
            path.write_text("untouched")
        else:
            archive.write_snapshot(path, io.Snapshot("scf_0001", "RHF", {"converged": True}))
        before = path.read_bytes()
        with pytest.raises(ValueError):
            progress.write_progress(path, method="RHF", identity="foo", step=4, arrays={})
        assert path.read_bytes() == before
