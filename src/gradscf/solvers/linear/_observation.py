"""Optional scalar observations of executed linear adjoints.

The numerical solve always makes its own acceptance decision. This observer
neither controls convergence nor runs an additional operator application.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from uuid import uuid4

import jax


_active = ContextVar("gradscf_adjoint_observer", default=None)


class AdjointObserver:
    """One trace identity per recording. Cached code holds no writer or data arrays."""

    def __init__(self):
        self.identity = uuid4().hex
        self._rows = None

    @contextmanager
    def collect(self):
        from jax.experimental.xla_metadata import set_xla_metadata

        if self._rows is not None:
            raise RuntimeError("Overlapping adjoint observations on one recording")
        rows = self._rows = []
        token = _active.set(self)
        try:
            # A warm jitted function needs a separate trace for diagnostic effects.
            # Reuse that trace within this run without capturing its file handles.
            with set_xla_metadata(gradscf_adjoint=self.identity):
                yield rows
        finally:
            _active.reset(token)
            try:
                jax.effects_barrier()
            finally:
                self._rows = None

    def _receive(self, norm, valid, attempts, *, method, size, nrhs, rtol, atol):
        if self._rows is None:
            return
        row = dict(phase="adjoint", solver=method, size=size, nrhs=nrhs,
                   rtol=rtol, atol=atol, residual_norm=float(norm),
                   adjoint_converged=bool(valid))
        if attempts is not None:
            count, norms = attempts
            count = int(count)
            row.update(gmres_attempts=count, gmres_retries=max(0, count - 1),
                       attempt_residuals=norms.tolist()[:count])
        self._rows.append(row)

    def record(self, config, method, value, norm, valid, attempts=None):
        receive = partial(self._receive, method=method.upper(), size=value.shape[0],
                          nrhs=value.shape[1] if value.ndim == 2 else 1,
                          rtol=config.rtol, atol=config.atol)
        jax.debug.callback(receive, *jax.tree.map(jax.lax.stop_gradient, (norm, valid, attempts)),
                           ordered=True)


def adjoint_observer():
    return _active.get()
