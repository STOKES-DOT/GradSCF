"""Host-only continuation of molecular GW outer iterations.

Save the *next* state, after damping or mixing. The initial reference still
defines the mean-field subtraction, fixed W0 and sparse-IR frame.
"""
import jax
import numpy as np

from .._memory import array_device
from ..io.archive import _blocks
from ..io.progress import fingerprint, read_progress, write_progress
from ..io.scf import fingerprint as scf_fingerprint
from .outer_response import require_occupation_gap


def _identity(owner, inputs):
    mf = owner._scf
    if not hasattr(mf, "_spec") or not hasattr(mf, "mol"):
        raise ValueError("GW continuation requires a molecular SCF facade")
    # The live source signature contains Python object ids and the old cycle
    # budget. Hash the actual numerical inputs instead, including both spins.
    settings = {k: v for k, v in inputs.items() if k not in ("max_iter", "reserved_bytes")}
    if "direct_basis" in settings:
        settings["direct_basis"] = jax.tree.leaves(settings["direct_basis"])
    if "_preparation" in settings:
        prepared = settings.pop("_preparation")
        settings.update(vertices=prepared["vertices"], delta_v=prepared["delta_v"])
    return fingerprint(scf_fingerprint(mf, mf._spec()), mf.mo_occ, owner.auxbasis,
                       getattr(mf, "auxbasis", None), settings)


class OuterProgress:
    """Own only scalar history and the not-yet-consumed restart arrays."""

    def __init__(self, owner, inputs, columns, resume, path, interval):
        self.method = f"{type(owner).__name__}.{owner.method}"
        self.identity = _identity(owner, inputs)
        self.device = array_device(*jax.tree.leaves(inputs["mo_energy"]))
        self.columns = columns
        self.path, self.interval = path, interval
        self.max_cycle, self.nocc = int(owner.max_cycle), inputs["nocc"]
        self.step = 0
        if resume is None:
            return

        saved = read_progress(resume, method=self.method, identity=self.identity)
        self.step = int(saved.fields["step"])
        if not 0 < self.step < self.max_cycle:
            raise ValueError("GW max_cycle must exceed the completed progress step")
        self.state = dict(saved.arrays)
        names = ["residual_norm"]
        if owner.method == "qsgw":
            names += ["energy_change", "density_change"]
        elif owner.method == "scgw":
            names += ["chemical_potential", "particle_number_error"]
        for name in names:
            column = self.state.pop("history_" + name, None)
            if np.shape(column) != (self.step,) or not np.isfinite(column).all():
                raise ValueError(f"Invalid GW progress history for {name}")
            if name in ("residual_norm", "energy_change", "density_change") and np.any(column < 0):
                raise ValueError(f"Invalid negative GW history for {name}")
            columns[name] = column.tolist()

    def take(self, name, shape, dtype):
        value = self.state.pop(name, None)
        if (value is None or value.shape != shape or value.dtype != dtype
                or any(not np.isfinite(block).all() for _, block in _blocks(value, value.dtype.itemsize))):
            raise ValueError(f"Incompatible or nonfinite GW progress state for {name}")
        return jax.device_put(value, self.device)

    def save(self, **state):
        step = len(self.columns["residual_norm"])
        if self.path is None or (step % self.interval and step < self.max_cycle):
            return
        if "spectrum" in state:
            # Never replace an earlier usable restart with a closed/inverted gap.
            require_occupation_gap(state["spectrum"], self.nocc, self.method)
        history = {"history_" + name: np.asarray(column) for name, column in self.columns.items()}
        write_progress(self.path, method=self.method, identity=self.identity, step=step,
                       arrays={**state, **history})
