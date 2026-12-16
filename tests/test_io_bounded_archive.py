"""Archive transfers stay bounded even when a single leading row is large."""
import jax
import numpy as np
import pytest

from gradscf.io import archive


pytest.importorskip("h5py")


class _Observed:
    def __init__(self, array):
        self.array = array
        self.shape, self.dtype, self.nbytes = array.shape, array.dtype, array.nbytes
        self.transfers = []

    def __array__(self, *args, **kwargs):
        pytest.fail("The writer requested the entire source instead of a slice")

    def __getitem__(self, index):
        part = self.array[index]
        self.transfers.append(part.nbytes)
        return part


@pytest.mark.parametrize("shape", [(41,), (2, 37), (2, 13, 3), (2, 4, 3, 17)])
def test_archive_slices_wide_rows(monkeypatch, tmp_path, shape):
    limit = 64
    monkeypatch.setattr(archive, "_TRANSFER_BYTES", limit)
    data = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    source = _Observed(data)
    path = tmp_path / "state.h5"
    archive.write_snapshot(path, archive.Snapshot("cc", "CCSD", {}, {"t2": source}))
    assert max(source.transfers) <= limit
    assert sum(source.transfers) == data.nbytes
    np.testing.assert_array_equal(archive.load(path).t2, data)


@pytest.mark.parametrize("container", [list, tuple])
def test_archive_writes_spin_blocks_without_stacking(monkeypatch, tmp_path, container):
    limit = 64
    monkeypatch.setattr(archive, "_TRANSFER_BYTES", limit)
    data = np.arange(2 * 17 * 17, dtype=np.float64).reshape(2, 17, 17)
    blocks = container(_Observed(block) for block in data)
    path = tmp_path / "uhf.h5"
    archive.write_snapshot(path, archive.Snapshot("uhf", "UHF", {}, {"density_matrix": blocks}))
    for source in blocks:
        assert max(source.transfers) <= limit
        assert sum(source.transfers) == source.nbytes
    np.testing.assert_array_equal(archive.load(path).density_matrix, data)


def test_archive_jax_cpu_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(archive, "_TRANSFER_BYTES", 80)
    data = np.arange(2 * 3 * 23).reshape(2, 3, 23) * (1.0 + 2.0j)
    x = jax.device_put(data, jax.devices("cpu")[0])
    path = tmp_path / "arrays.h5"
    snapshot = archive.Snapshot("gw", "GW", {"method": "scgw"}, {"green": x, "spin": (x[0], x[1])})
    archive.write_snapshot(path, snapshot)
    loaded = archive.load(path)
    assert loaded.green.dtype == loaded.spin.dtype == data.dtype
    np.testing.assert_array_equal(loaded.green, data)
    np.testing.assert_array_equal(loaded.spin, data)
