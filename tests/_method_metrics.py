"""Small synchronized outputs for cross-process method comparisons."""
import json
import os

import jax
import numpy as np


def emit(label, value):
    """Record an observable after execution, retaining its actual device."""
    ready = jax.block_until_ready(value)
    jax.effects_barrier()
    a = np.asarray(ready)
    assert a.size > 0 and np.isfinite(a).all(), label
    if np.iscomplexobj(a):
        assert np.max(np.abs(a.imag)) < 1.e-7, label
        a = a.real
    print("METHOD", json.dumps(dict(mode=os.environ.get("GRADSCF_MATRIX_MODE", "cpu"),
          name=label, value=a.tolist(), device=str(getattr(ready, "device", "host")))),
          flush=True)
    return ready
