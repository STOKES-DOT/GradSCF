"""Host-only checkpoint boundaries for the packed nonlinear CC iteration."""
from dataclasses import asdict, dataclass
from numbers import Integral

import jax
import numpy as np

from ..io.progress import checked_interval, fingerprint
from ..solvers.nonlinear.iterate import NonlinearResult, NonlinearState


def continuation(model, resume, progress_file, interval):
    interval = checked_interval(model, model.mf, resume, progress_file, interval)
    return _Continuation(model, resume, progress_file, interval)


def _identity(model, initial, capacity, ints):
    # max_cycle is an absolute stopping limit. Extending it is safe only if the
    # independently planned ring capacity and every numerical setting agree.
    settings = asdict(model._config())
    settings.pop("max_cycle")
    source = model.reference
    frame = None
    if hasattr(source, "ao_kwargs"):
        mf = model.mf
        # DIIS stores residuals for this Hamiltonian. Equal HF orbitals alone
        # do not imply equal transformed interaction blocks or direct providers.
        frame = (tuple(source.ao_kwargs), jax.tree.leaves(ints), mf.jk_backend,
                 mf.auxbasis, mf.direct_scf_tol, mf.integral_storage)
    return fingerprint("cc-diis-v1", model.restart_fingerprint(), frame, settings, capacity,
                       initial.size, str(initial.dtype), initial.device.platform,
                       type(ints.vvvv).__name__, jax.config.jax_default_matmul_precision)


def _restore(snapshot, initial, config):
    step = snapshot.fields["step"]
    capacity, n = config.diis_space, initial.size
    head, count = snapshot.fields.get("head"), snapshot.fields.get("count")
    if (not all(isinstance(i, Integral) for i in (step, head, count)) or not 1 <= step <= config.maxiter
            or snapshot.fields.get("diis_space") != capacity
            or head != step % capacity or count != min(step, capacity)):
        raise ValueError("Invalid CC progress step or DIIS ring metadata")

    def array(name, shape):
        value = snapshot.arrays.get(name)
        if value is None or value.shape != shape or value.dtype != initial.dtype:
            raise ValueError(f"Invalid CC progress shape or precision for {name}")
        # Validate contiguous, host-resident HDF5 arrays in bounded slices.
        flat = value.reshape(-1)
        if not all(np.isfinite(flat[i:i + 2**20]).all() for i in range(0, flat.size, 2**20)):
            raise ValueError(f"Non-finite CC progress array {name}")
        return value

    x = array("amplitudes", (n,))
    vectors = array("diis_vectors", (capacity, n))
    errors = array("diis_errors", (capacity, n))
    if np.any(vectors[count:]) or np.any(errors[count:]):
        raise ValueError("Unused DIIS slots must be zero")
    # The history holds the exact post-DIIS convergence monitors. Recovering
    # them avoids a redundant residual evaluation at the restart boundary.
    rows = array("history", (step, 3))
    if np.any(rows[:, 1:] < 0):
        raise ValueError("CC absolute energy changes and residual norms cannot be negative")
    energy, change, residual = rows[-1]
    rows = np.pad(rows, ((0, config.maxiter - step), (0, 0)))
    state = NonlinearState(x, energy, residual, change, np.int32(step), vectors, errors,
                           np.int32(head), np.int32(count), rows)
    return jax.device_put(state, initial.device), int(step)


@dataclass(frozen=True)
class _Continuation:
    model: object
    resume: object
    destination: object
    interval: int

    def __call__(self, advance, ints, initial, diagonal, valid, *, config, **kwargs):
        from ..io import progress
        if not initial.size or not bool(valid):
            raise ValueError("CC continuation requires a nonempty valid amplitude space")
        method = ("U" if isinstance(self.model.reference.nocc, tuple) else "") + self.model.method.upper()
        identity = _identity(self.model, initial, config.diis_space, ints)
        state, step = None, 0
        if self.resume is not None:
            snapshot = progress.read_progress(self.resume, method=method, identity=identity)
            state, step = _restore(snapshot, initial, config)
            del snapshot
        while True:
            stop = config.maxiter
            if self.destination is not None:
                stop = min(stop, (step // self.interval + 1) * self.interval)
            state, converged = advance(ints, initial, diagonal, valid, config=config,
                                       _carry=state, _stop=np.int32(stop), **kwargs)
            cycle, head, count, monitors, done = jax.device_get((
                state.iteration, state.head, state.count, state[1:4], converged))
            cycle = int(cycle)
            if not np.isfinite(monitors).all():
                raise ValueError("Non-finite CC iteration cannot replace a progress checkpoint")
            if self.destination is not None and cycle > step:
                progress.write_progress(
                    self.destination, method=method, identity=identity, step=cycle,
                    arrays=dict(amplitudes=state.x, diis_vectors=state.vectors,
                                diis_errors=state.errors, history=np.asarray(state.history)[:cycle]),
                    fields=dict(head=int(head), count=int(count),
                                diis_space=config.diis_space),
                )
            if done or cycle >= config.maxiter or cycle < stop:
                result = NonlinearResult(state.x, state.iteration, state.residual_norm,
                                         state.energy_change, converged)
                return result, state.history
            step = cycle
