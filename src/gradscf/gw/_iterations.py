"""Host-only scalar monitors for the eager molecular GW facades."""
import numpy as np

from gradscf.io._hooks import recording


def diis_history(frequency, ev_solver, diis_space):
    """Default to DIIS only for standard analytic pole iterations."""
    if diis_space is not None:
        return diis_space
    return 8 if frequency == "poles" and ev_solver == "standard" else 0


def evgw_options(owner, initial_guess, on_cd_step=None):
    """Keep both spin facades on the same evGW controls and warm-start path."""
    if owner.diis_space and owner.method != "qsgw" and owner.frequency != "poles":
        raise ValueError("GW facade diis_space requires qsGW or frequency='poles'")
    if on_cd_step is not None and owner.ev_solver != "adaptive":
        raise ValueError("on_cd_step requires ev_solver='adaptive'")
    if owner.method not in {"evgw", "evgw0"}:
        if initial_guess is not None or owner.ev_solver != "standard" or owner.broadening != "cd":
            raise ValueError("initial_guess, ev_solver and spectral broadening require evGW or evGW0")
        return {}
    options = dict(max_iter=owner.max_cycle, tol=owner.conv_tol, damping=owner.damp,
                   update_w=owner.method == "evgw")
    if owner.frequency == "poles":
        if on_cd_step is not None or owner.drpa_rank is not None:
            raise ValueError("frequency='poles' excludes on_cd_step and drpa_rank")
        options.update(frequency="poles", diis_space=owner.diis_space)
    if initial_guess is not None:
        options["initial_guess"] = initial_guess
    if on_cd_step is not None:
        options["on_cd_step"] = on_cd_step
    if owner.broadening != "cd":
        options["broadening"] = owner.broadening
    if owner.ev_solver != "standard":
        options["ev_solver"] = owner.ev_solver
    return options


def progress_options(owner, resume, progress_file, interval):
    if resume is None and progress_file is None and interval is None:
        return None
    if owner.frequency == "poles":
        raise ValueError("Pole iterations cannot resume or checkpoint an outer iteration")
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
