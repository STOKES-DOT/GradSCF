"""Versioned host snapshots. Only data arrays and scalar metadata cross this boundary."""
from dataclasses import dataclass, field
from contextlib import contextmanager
from math import prod
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


_TRANSFER_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class Snapshot:
    key: str
    method: str
    fields: dict
    arrays: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    parent_id: str | None = None

    def __getattr__(self, name):
        for source in (self.fields, self.arrays):
            if name in source:
                return source[name]
        raise AttributeError(name)

    @property
    def energy(self):
        return self.total_energy

    def variables(self):
        return {**self.fields, **self.arrays}

    def summary(self):
        from .logger import summary
        return summary(self.method, self.fields)


def _open(path, mode):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("HDF5 output requires h5py. Install gradscf[io].") from exc
    return h5py.File(path, mode)


def _blocks(value, itemsize):
    """Keep trailing dimensions whole while they fit, then split one axis."""
    if not value.shape or not prod(value.shape):
        yield (), np.asarray(value)
        return
    axis = len(value.shape) - 1
    width = max(1, _TRANSFER_BYTES // itemsize)
    while axis and value.shape[axis] <= width:
        width //= value.shape[axis]
        axis -= 1
    for leading in np.ndindex(value.shape[:axis]):
        for start in range(0, value.shape[axis], width):
            index = leading + (slice(start, start + width),)
            yield index, np.asarray(value[index])


def _write_blocks(dataset, value, prefix=()):
    for index, block in _blocks(value, max(value.dtype.itemsize, dataset.dtype.itemsize)):
        dataset[prefix + index] = block


def _put(group, name, value):
    if value is None:
        return
    if "/" in name or name in ("", ".", ".."):
        raise ValueError(f"Invalid dataset name {name!r}")
    if isinstance(value, str):
        group[name] = value
        return
    # Spin channels retain their leading axis without stacking device arrays.
    if isinstance(value, (list, tuple)) and value:
        shape = getattr(value[0], "shape", None)
        if shape and all(getattr(v, "shape", None) == shape for v in value):
            dtype = np.result_type(*(v.dtype for v in value))
            if len(value) * prod(shape) * dtype.itemsize > _TRANSFER_BYTES:
                dataset = group.create_dataset(name, (len(value), *shape), dtype=dtype, chunks=True)
                for channel, block in enumerate(value):
                    _write_blocks(dataset, block, (channel,))
                return
    if getattr(value, "nbytes", 0) > _TRANSFER_BYTES and value.shape:
        dataset = group.create_dataset(name, value.shape, dtype=value.dtype, chunks=True)
        _write_blocks(dataset, value)
    else:
        group[name] = np.asarray(value)


def _append(handle, snapshot, *, primary=True):
    handle.attrs["gradscf_schema"] = 1
    root = handle.require_group("methods")
    group = root.create_group(snapshot.key)
    group.attrs["method"] = snapshot.method
    if snapshot.parent_id is not None:
        group.attrs["parent_id"] = snapshot.parent_id
    for name in ("fields", "arrays", "history"):
        target = group.create_group(name)
        for key, value in getattr(snapshot, name).items():
            _put(target, key, value)
    group.attrs["complete"] = True
    if primary or "last" not in handle.attrs:
        handle.attrs["last"] = snapshot.key


@contextmanager
def atomic_file(path):
    """Replace a standalone file only after all data has been written and closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "checkpoint"
        with _open(tmp, "x") as handle:
            yield handle
        os.replace(tmp, path)


def write_snapshot(path, snapshot):
    if Path(path).exists():
        with _open(path, "r") as old:
            if "gradscf_progress" in old.attrs:
                raise ValueError("Keep accepted snapshots separate from solver progress files")
    with atomic_file(path) as handle:
        _append(handle, snapshot)
    return Path(path)


def _read(group, names=None):
    data = {}
    for name in group if names is None else names:
        value = group[name][()]
        data[name] = value.decode() if isinstance(value, bytes) else value
    return data


def load(path, key=None, *, arrays=None):
    """Read the last or named record. Pass arrays=() for metadata and history only."""
    with _open(path, "r") as handle:
        if handle.attrs.get("gradscf_schema") != 1:
            raise ValueError("Unsupported GradSCF archive schema")
        if key is None:
            key = handle.attrs["last"]
        group = handle["methods"][key]
        if not group.attrs.get("complete"):
            raise ValueError("Incomplete calculation record")

        return Snapshot(key, group.attrs["method"], _read(group["fields"]), _read(group["arrays"], arrays),
                        _read(group["history"]), group.attrs.get("parent_id"))
