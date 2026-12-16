"""Eager method boundaries. Keep all file handles outside traced numerical code."""
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

from ..tools.jax_runtime import tracing

_current = ContextVar("gradscf_record", default=None)
_running = ContextVar("gradscf_running", default=())


def recording(obj):
    return id(obj) in _running.get()


def cycle_observer(obj):
    job = _current.get()
    if job is not None and recording(obj):
        return job.preview
    return None


def _settings(obj):
    # Only follow stored references. Some facade properties prepare response data.
    level = output = None
    for _ in range(5):
        attrs = getattr(obj, "__dict__", {})
        if level is None:
            level = attrs.get("verbose")
        if output is None:
            output = attrs.get("output")
        obj = next((attrs[k] for k in ("mol", "mf", "_scf", "ground", "source", "system")
                    if attrs.get(k) is not None), None)
        if obj is None:
            break
    return (level if level is not None else (4 if output is not None else 0)), output


def _session(obj):
    job = _current.get()
    if job is not None:
        return job
    verbose, output = _settings(obj)
    if not (verbose or output is not None or getattr(obj, "chkfile", None)):
        return None
    from .context import Recording
    return Recording(None, verbose=verbose, output=output, save="none", timings=False)


def recorded(family):
    """Decorate only the public method that actually performs the calculation."""
    def decorate(fn):
        first = fn.__code__.co_varnames[0]

        @wraps(fn)
        def call(*args, **kwargs):
            self = args[0] if args else kwargs.get(first)
            job = _session(self)
            if job is None or id(self) in _running.get() or tracing():
                return fn(*args, **kwargs)
            token = _running.set((*_running.get(), id(self)))
            try:
                start = perf_counter()
                try:
                    value = fn(*args, **kwargs)
                except Exception as exc:
                    job.failure(family, exc)
                    raise
                job.capture(family, self, value, start)
                return value
            finally:
                _running.reset(token)

        call.io_family = family
        return call
    return decorate


def training_event(trainer, record):
    job = _session(trainer)
    if job is not None and not tracing():
        job.training(record, final=trainer.steps == trainer._end_step)
