"""Host-only scalar monitors for the eager molecular GW facades."""
import numpy as np

from gradscf.io._hooks import recording


def progress_options(owner, resume, progress_file, interval):
    if resume is None and progress_file is None and interval is None:
        return None
    from ..io.progress import checked_interval
    interval = checked_interval(owner, owner._scf, resume, progress_file, interval)
    if owner.method == "g0w0":
        raise ValueError("G0W0 has no outer iteration to resume or checkpoint")
    return resume, progress_file, int(interval)


def run_driver(owner, driver, *, progress=None, **kwargs):
    if progress is None and (owner.method == "g0w0" or not recording(owner)):
        return driver(**kwargs)

    columns = {}
    if progress is not None:
        from ._progress import OuterProgress
        kwargs["_progress"] = OuterProgress(owner, kwargs, columns, *progress)

    def observe(**metrics):
        for name, value in metrics.items():
            columns.setdefault(name, []).append(float(value))

    try:
        return driver(_on_iteration=observe, **kwargs)
    finally:
        owner.iteration_history = {name: np.asarray(values) for name, values in columns.items()}
