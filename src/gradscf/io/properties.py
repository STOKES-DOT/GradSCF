"""Eager observations of properties already evaluated by a caller."""
from functools import wraps

import numpy as np

from ._hooks import _current, _running, tracing


def record_property(job, source, name, value, *, unit):
    """Record a small numeric observable and return the original value.

    Pass an evaluated value, outside JAX transforms. No method, lazy attribute
    or derivative on the source is evaluated to produce the record.
    """
    if tracing():
        return value
    if _current.get() is not job:
        raise RuntimeError("Use job.property inside its io.record context")
    if not all(isinstance(text, str) and text.strip() for text in (name, unit)):
        raise ValueError("A property requires a name and a physical unit")
    observed = np.array(value, copy=True)
    if observed.dtype.kind not in "biufc":
        raise TypeError("Expected an evaluated numeric property")
    parent = job._source_key(source)
    method = f"{type(source).__name__}.{name}"
    # A caller can explicitly submit the value just recorded by a facade.
    if parent is not None and job.records:
        last = job.records[-1]
        if (last.parent_id == parent and last.method == method and last.fields.get("unit") == unit
                and np.array_equal(last.value, observed, equal_nan=True)):
            return value
    job._record("property", method, dict(name=name, unit=unit, value=observed), {}, parent=parent)
    return value


def recorded_property(unit):
    """Observe a requested facade property once, outside solver execution."""
    def decorate(fn):
        @wraps(fn)
        def call(self):
            value = fn(self)
            job = _current.get()
            if job is not None and not _running.get() and self.converged is not False:
                record_property(job, self, fn.__name__, value, unit=unit)
            return value
        return call
    return decorate
