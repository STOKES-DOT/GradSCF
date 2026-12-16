"""Host-only scalar monitors for the eager molecular GW facades."""
import numpy as np

from gradscf.io._hooks import recording


def run_driver(owner, driver, **kwargs):
    if owner.method == "g0w0" or not recording(owner):
        return driver(**kwargs)

    columns = {}

    def observe(**metrics):
        for name, value in metrics.items():
            columns.setdefault(name, []).append(float(value))

    try:
        return driver(_on_iteration=observe, **kwargs)
    finally:
        owner.iteration_history = {name: np.asarray(values) for name, values in columns.items()}
