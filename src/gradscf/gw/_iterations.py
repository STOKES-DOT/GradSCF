"""Host-only scalar monitors for the eager molecular GW facades."""
import numpy as np

from gradscf.io._hooks import recording


def evgw_options(owner, initial_guess):
    """Keep both spin facades on the same evGW controls and warm-start path."""
    if owner.method not in {"evgw", "evgw0"}:
        if initial_guess is not None or owner.ev_solver != "standard" or owner.broadening != "cd":
            raise ValueError("initial_guess, ev_solver and spectral broadening require evGW or evGW0")
        return {}
    options = dict(max_iter=owner.max_cycle, tol=owner.conv_tol, damping=owner.damp,
                   update_w=owner.method == "evgw")
    if initial_guess is not None:
        options["initial_guess"] = initial_guess
    if owner.broadening != "cd":
        options["broadening"] = owner.broadening
    if owner.ev_solver != "standard":
        options["ev_solver"] = owner.ev_solver
    return options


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
