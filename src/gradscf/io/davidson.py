"""Buffer scalar events from the existing ordered Davidson workload callbacks."""
from collections import Counter, defaultdict
from contextlib import contextmanager, suppress

import jax
import numpy as np

from ._hooks import _current, tracing


class _Workload:
    def __init__(self):
        self.solvers = set()
        self.actions = Counter()
        self.resumed = 0
        self.columns = self.effective_columns = self.restart_reuses = 0
        self.seconds = 0.
        self.history = defaultdict(list)

    def add(self, event):
        self.solvers.add(event["solver"])
        kind, purpose = event["event"], event["purpose"]
        if kind == "apply_end":
            self.actions[purpose] += 1
            self.columns += event["columns"]
            self.effective_columns += event["effective_columns"]
            self.seconds += event["elapsed_seconds"]
        elif kind == "resume":
            self.resumed += 1
        elif kind == "reuse" and purpose == "restart":
            self.restart_reuses += 1
        elif kind == "iteration":
            self.history["solve"].append(self.actions["initial"] + self.resumed)
            for key in ("iteration", "subspace_dim", "subspace_capacity", "requested_roots",
                        "active_roots", "converged_roots", "locked_roots", "total_elapsed_seconds"):
                self.history[key].append(event[key])
            self.history["max_residual"].append(np.max(event["residual_norms"], initial=0.))

    def flush(self, job, name):
        history = {key: np.asarray(values) for key, values in self.history.items()}
        fields = dict(solves=self.actions["initial"] + self.resumed, resumed_solves=self.resumed,
                      iterations=len(history.get("iteration", ())),
                      applications=sum(self.actions.values()), columns=self.columns,
                      effective_columns=self.effective_columns, restart_reuses=self.restart_reuses,
                      action_seconds=self.seconds, timing_kind="ordered_host_callbacks")
        if self.solvers:
            fields["solver"] = ", ".join(sorted(self.solvers))
        fields.update({f"{purpose}_applications": n for purpose, n in self.actions.items()})
        job._record("davidson", name, fields, {}, history)


@contextmanager
def davidson(job, name="Davidson"):
    """Pass the yielded callable as workload_callback to one or more solves.

    Enter outside JAX transformations. Only events delivered at runtime within
    this scope are included. The counters can include guard roots and multiple
    inner CI solves. Ordered host intervals include callback overhead. A compiled
    call retaining this observer will stop recording once the scope closes.
    """
    if _current.get() is not job or tracing():
        raise RuntimeError("Enter job.davidson inside io.record and outside JAX transformations")
    buffer = _Workload()

    # Only this cell is retained by a JIT executable. It never references the job.
    def observe(event):
        if buffer is not None:
            buffer.add(event)

    try:
        try:
            yield observe
        except BaseException:
            # An asynchronous callback failure must not hide the solver exception.
            with suppress(Exception):
                jax.effects_barrier()
            raise
        jax.effects_barrier()
        buffer.flush(job, name)
    except Exception as exc:
        job.failure(name, exc)
        raise
    finally:
        buffer = None
