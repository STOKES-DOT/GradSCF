"""Eager method boundaries. Keep all file handles outside traced numerical code."""
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

from ..tools.jax_runtime import tracing

_current = ContextVar("gradscf_record", default=None)
_running = ContextVar("gradscf_running", default=())
_stages = ContextVar("gradscf_stages", default=None)


def end_stage(name, *values):
    """Split an eager profile at an existing numerical boundary."""
    stages = _stages.get()
    if stages is None or tracing():
        return
    import jax
    jax.block_until_ready(values)
    stages[name] = perf_counter()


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
            if family not in ("cc_lambda", "cc_triples", "rogw", "xbse"):
                job._parents.pop(id(self), None)
            token = _running.set((*_running.get(), id(self)))
            stages = {} if job.profile == "detailed" else None
            scope = _stages.set(stages)
            try:
                start = perf_counter()
                try:
                    value = fn(*args, **kwargs)
                except Exception as exc:
                    job.failure(family, exc, obj=self)
                    raise
                job.capture(family, self, value, start, stages)
                return value
            finally:
                _stages.reset(scope)
                _running.reset(token)

        call.io_family = family
        return call
    return decorate


def training_event(trainer, record):
    job = _session(trainer)
    if job is not None and not tracing():
        job.training(record, final=trainer.steps == trainer._end_step)


def training_step(step, state, data, gradient_step):
    """Observe only the existing differentiated update, never the final evaluation."""
    job = _current.get()
    if job is None or job.ad_verbose < 5:
        return step(state, data)
    with job._observe_adjoint() as adjoints:
        output = step(state, data)
    for solve in adjoints:
        job._record("adjoint", solve["solver"],
                    dict(solve, source="Trainer", gradient_step=gradient_step,
                         attempted_step=gradient_step + 1), {})
    return output
