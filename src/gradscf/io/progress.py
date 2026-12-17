"""Single-writer, host-only solver continuation. Separate from accepted snapshots."""
from dataclasses import fields, is_dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path

import jax
import numpy as np

from . import archive
from ._hooks import tracing


def checked_interval(owner, reference, resume, progress_file, interval):
    """Validate the common host-side options before launching any solver work."""
    if tracing():
        raise ValueError("Progress and resume require eager execution outside JAX transforms")
    if interval is not None and (progress_file is None or not isinstance(interval, Integral)
                                 or isinstance(interval, bool) or interval < 1):
        raise ValueError("checkpoint_interval requires a progress_file and a positive integer")
    paths = {Path(p).resolve() for p in (resume, progress_file) if p is not None}
    for obj in (owner, reference):
        checkpoint = getattr(obj, "chkfile", None)
        if checkpoint is not None and Path(checkpoint).resolve() in paths:
            raise ValueError("Keep progress files separate from converged checkpoints")
    return int(interval or 5)


def _canonical(value):
    if is_dataclass(value):
        return {f.name: _canonical(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical(x) for x in value]
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        digest = hashlib.sha256()
        for _, block in archive._blocks(value, value.dtype.itemsize):
            digest.update(np.ascontiguousarray(block))
        return [str(value.dtype), value.shape, digest.hexdigest()]
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    return value


def fingerprint(*values):
    """Stable digest with bounded host transfers, independent of dictionary order."""
    payload = json.dumps(_canonical(values), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _validate(handle, method, identity):
    attrs = handle.attrs
    if attrs.get("gradscf_progress") != 1 or not attrs.get("complete"):
        raise ValueError("Expected an intact GradSCF progress file, separate from result checkpoints")
    if attrs.get("method") != method or attrs.get("identity") != identity:
        raise ValueError("Progress method or identity mismatch")
    step = attrs.get("step")
    if not isinstance(step, Integral) or step < 1:
        raise ValueError("Invalid progress step")
    return int(step)


def write_progress(path, *, method, identity, step, arrays, fields=None):
    """Atomically retain the latest solver boundary, never a partial write."""
    if tracing():
        raise ValueError("Saving progress requires eager execution")
    if (not isinstance(step, Integral) or isinstance(step, bool) or step < 1
            or not method or not identity or "step" in (fields or {})):
        raise ValueError("Invalid progress step or identity")
    path = Path(path)
    if path.exists():
        try:
            with archive._open(path, "r") as old:
                if _validate(old, method, identity) > step:
                    raise ValueError("Refusing to replace newer progress with an earlier step")
        except OSError as exc:
            raise ValueError("Existing path is not a GradSCF progress file") from exc
    with archive.atomic_file(path) as handle:
        handle.attrs.update(gradscf_progress=1, method=method, identity=identity, step=step)
        meta = handle.create_group("fields")
        for name, value in (fields or {}).items():
            if not isinstance(value, str) and (np.ndim(value) or not np.isfinite(value)):
                raise ValueError(f"Invalid progress field {name}")
            archive._put(meta, name, value)
        group = handle.create_group("arrays")
        for name, value in arrays.items():
            if not name or "/" in name or name in (".", ".."):
                raise ValueError("Invalid progress dataset name")
            if not hasattr(value, "shape"):
                value = np.asarray(value)
            dataset = group.create_dataset(name, value.shape, dtype=value.dtype,
                                           fletcher32=True if value.shape and value.size else None)
            for index, block in archive._blocks(value, value.dtype.itemsize):
                if not np.isfinite(block).all():
                    raise ValueError(f"Non-finite progress data in {name}")
                dataset[index] = block
        handle.attrs["complete"] = True
    return path


def read_progress(path, *, method, identity):
    """Validate identity before materializing arrays for the solver."""
    if tracing():
        raise ValueError("Reading progress requires eager execution")
    with archive._open(path, "r") as handle:
        step = _validate(handle, method, identity)
        fields = archive._read(handle["fields"])
        fields["step"] = step
        return archive.Snapshot("progress", method, fields, archive._read(handle["arrays"]))
