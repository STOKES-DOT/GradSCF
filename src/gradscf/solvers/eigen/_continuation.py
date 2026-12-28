"""Host-side progress for the real, untargeted symmetric Davidson search."""

from dataclasses import asdict, dataclass
from functools import partial
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from ...io import archive, progress


_METHOD = "Davidson"


def davidson_progress(matrix, op, cfg, structure, batch_size, initial_vectors,
                      operator_id, resume, progress_file, interval):
    interval = progress.checked_interval(None, None, resume, progress_file, interval)
    if resume is None and progress_file is None:
        raise ValueError("operator_id requires resume or progress_file")
    if cfg.method != "davidson" or cfg.value_min is not None:
        raise ValueError("Progress requires symmetric Davidson without value_min")
    if resume is not None and initial_vectors is not None:
        raise ValueError("Cannot replace initial_vectors when resuming Davidson")
    if initial_vectors is not None and not bool(jnp.all(jnp.isfinite(initial_vectors))):
        raise ValueError("Davidson progress requires finite initial vectors")
    if matrix is None and (not isinstance(operator_id, str) or not operator_id.strip()):
        raise ValueError("A matrix-free Davidson checkpoint requires a stable operator_id")
    if not bool(structure) or op.diagonal is None or not bool(jnp.all(jnp.isfinite(op.diagonal))):
        raise ValueError("Davidson progress requires a symmetric operator with a finite diagonal")
    # The absolute iteration ceiling can be extended. The planned subspace
    # capacity, batching and numerical controls must remain the same.
    # Search export only slices the final state. Omit it from the fingerprint
    # so checkpoints written before the export option remain readable.
    controls = asdict(cfg)
    controls["maxiter"] = 1
    controls.pop("recycle_size")
    identity = progress.fingerprint(
        "symmetric-davidson-v1", matrix, operator_id, op.diagonal, op.shape,
        str(jnp.dtype(op.dtype)), jnp.asarray(op.diagonal).device.platform,
        bool(jax.config.jax_enable_x64), controls, batch_size)
    return _DavidsonProgress(resume, progress_file, interval, identity)


def _restore(snapshot, dim, width, roots, dtype, index_dtype, limit, device):
    fields = snapshot.fields
    count, iteration = fields["basis_dim"], fields["step"]
    if not isinstance(count, Integral) or not roots <= count <= width or iteration > limit:
        raise ValueError("Invalid Davidson progress dimension or iteration limit")

    def checked(key, shape, expected=dtype):
        data = snapshot.arrays.get(key)
        if (data is None or data.shape != shape or data.dtype != expected
                or not all(np.isfinite(block).all() for _, block in archive._blocks(data, data.dtype.itemsize))):
            raise ValueError(f"Invalid Davidson progress array {key}")
        return data

    mask = checked("active_mask", (width,), np.bool_)
    if not np.array_equal(mask, np.arange(width) < count):
        raise ValueError("Invalid Davidson active mask")
    residual = fields["best_residual"]
    if (not np.isfinite(residual) or residual < 0
            or not all(isinstance(fields[k], (bool, np.bool_)) for k in ("converged", "done"))
            or (fields["converged"] and not fields["done"])):
        raise ValueError("Invalid Davidson convergence state")
    # Restoring the images and projection avoids applying A to the saved basis.
    state = (
        checked("basis", (dim, width)), checked("abasis", (dim, width)),
        checked("heff", (width, width)), mask, np.asarray(count, index_dtype),
        checked("best_theta", (roots,)), checked("best_vectors", (dim, roots)),
        np.asarray(residual, dtype), np.bool_(fields["converged"]), np.bool_(fields["done"]),
    )
    return jax.device_put(state, device), iteration


@dataclass(frozen=True)
class _DavidsonProgress:
    resume: object
    destination: object
    interval: int
    identity: str

    def run(self, step, initialize, dim, width, roots, dtype, index_dtype, limit, device, workload):
        if self.resume is None:
            state, iteration = initialize(), 0
        else:
            snapshot = progress.read_progress(self.resume, method=_METHOD, identity=self.identity)
            state, iteration = _restore(snapshot, dim, width, roots, dtype, index_dtype, limit, device)
            del snapshot
            if workload is not None:
                # No new operator application is needed for the restored basis.
                workload.record("resume", "basis", iteration=iteration, columns=0,
                                effective_columns=0, subspace_dim=state[4],
                                residual_norms=jnp.full((roots,), jnp.inf, dtype=dtype))

        @partial(jax.jit, donate_argnums=(0,))
        def advance(current, index, stop):
            # Stop counting at the last real Ritz step, including early convergence.
            def condition(carry):
                return (carry[0] < stop) & ~carry[1][-1]

            def body(carry):
                i, values = carry
                return i + 1, step(i, values)

            return jax.lax.while_loop(condition, body, (index, current))

        while iteration < limit and not bool(state[-1]):
            stop = limit if self.destination is None else min(
                limit, (iteration // self.interval + 1) * self.interval)
            index, state = advance(state, np.asarray(iteration, index_dtype), np.asarray(stop, index_dtype))
            iteration = int(index)
            if self.destination is not None:
                basis, abasis, heff, mask, count, theta, vectors, residual, converged, done = state
                progress.write_progress(
                    self.destination, method=_METHOD, identity=self.identity, step=iteration,
                    arrays=dict(basis=basis, abasis=abasis, heff=heff, active_mask=mask,
                                best_theta=theta, best_vectors=vectors),
                    fields=dict(basis_dim=int(count), best_residual=float(residual),
                                converged=bool(converged), done=bool(done)),
                )
        return state
