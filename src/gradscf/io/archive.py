"""Versioned host snapshots. Only data arrays and scalar metadata cross this boundary."""
from dataclasses import dataclass, field
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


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


def _put(group, name, value):
    if value is None:
        return
    if "/" in name or name in ("", ".", ".."):
        raise ValueError(f"Invalid dataset name {name!r}")
    if isinstance(value, str):
        group[name] = value
        return
    # Bound temporary device-to-host copies even for opted-in large amplitudes.
    size = getattr(value, "nbytes", 0)
    if size > 16 * 1024**2 and value.ndim:
        dataset = group.create_dataset(name, value.shape, dtype=value.dtype, chunks=True)
        block = max(1, (16 * 1024**2 * len(value)) // size)
        for start in range(0, len(value), block):
            dataset[start:start + block] = np.asarray(value[start:start + block])
    else:
        group[name] = np.asarray(value)


def _append(handle, snapshot):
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
    handle.attrs["last"] = snapshot.key


def write_snapshot(path, snapshot):
    """Replace a standalone file only after all data has been written and closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "checkpoint"
        with _open(tmp, "x") as handle:
            _append(handle, snapshot)
        os.replace(tmp, path)
    return path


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

        def read(section, names=None):
            source = group[section]
            data = {}
            for name in source if names is None else names:
                value = source[name][()]
                data[name] = value.decode() if isinstance(value, bytes) else value
            return data

        return Snapshot(key, group.attrs["method"], read("fields"), read("arrays", arrays),
                        read("history"), group.attrs.get("parent_id"))
