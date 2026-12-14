"""Fixed, host-resident RI factors for tiled SCF and MP2 contractions."""
from dataclasses import InitVar, dataclass, field
from weakref import ref

import jax
import numpy as np


def host_ri_rows(nao, auxiliary, available):
    """Limit FP64 raw panels after charging the metric and final packed table."""
    from .density_fitting import _shell_widths

    q, pairs = auxiliary.nao, nao*(nao+1)//2
    # Metric factorization precedes the stream (up to five square arrays).
    # The stream needs the metric with a possible BLAS copy, one output
    # including all possible modes, and a raw panel plus temporary storage.
    rows = (available//8 - 2*q*q - q*pairs)//(2*pairs)
    if available < 8*5*q*q or rows < max(_shell_widths(auxiliary)):
        raise ValueError("CPU RI preparation exceeds the host max_memory budget")
    return min(q, rows)


def _check_finite(table):
    # Sixteen Boolean rows fit into two raw FP64 rows even with a one-row tile.
    if not all(np.isfinite(table[i:i+16]).all() for i in range(0, len(table), 16)):
        raise ValueError("Host RI requires finite factors")


def _whiten_blocks(metric, blocks, pairs):
    """Reuse the final packed table as the RHS for a single full metric solve."""
    from scipy.linalg.blas import dgemm, dtrsm

    rank, q = metric.matrix.shape
    out = np.empty((rank, pairs), dtype=np.float64)
    first = 0
    for raw in blocks:
        last = first + len(raw)
        raw = np.asarray(raw)
        if not np.isfinite(raw).all():
            raise ValueError("Three-center integrals must be finite.")
        if metric.method == "cholesky":
            out[first:last] = raw
        else:
            # The retained eigenvectors are rectangular. Accumulate each
            # projected tile into the same buffer, including the reduced rank.
            out = dgemm(1., raw.T, metric.matrix[:, first:last].T,
                        beta=float(first > 0), c=out.T, overwrite_c=True).T
        first = last
        del raw
    if first != q:
        raise ValueError("Incomplete auxiliary RI block stream")
    if metric.method == "cholesky":
        # B.T L.T = three.T keeps AO pairs contiguous for host read() and H2D.
        out = dtrsm(1., metric.matrix, out.T, side=1, lower=1, trans_a=1, overwrite_b=True).T
    _check_finite(out)
    return out


def _owner(reference):
    owner = reference()
    if owner is None:
        raise RuntimeError("Host RI factors must stay alive until SCF and its derivatives finish")
    return owner


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class HostRIFactors:
    """Own a fixed lower-triangular factor table for the lifetime of a solve.

    No host table is a dynamic JIT operand or a compiled constant. The pytree
    metadata and CPU callback refer to this owner weakly so a cached executable
    cannot keep a discarded molecule's factors alive. Callers must retain the
    owner until all asynchronous operations that use it have completed.
    """

    packed: np.ndarray = field(repr=False)
    nao: int
    _owned: InitVar[bool] = False

    def __post_init__(self, _owned):
        values = self.packed
        if isinstance(values, jax.core.Tracer):
            raise NotImplementedError("Host RI requires fixed factors. Use device factors for parameter AD.")
        if isinstance(values, jax.Array):
            if values.device.platform != "cpu":
                raise ValueError("Prepare host RI factors on CPU")
            table = np.asarray(values)
        else:
            table = np.array(values, copy=not _owned, order="C")
        if (table.ndim != 2 or self.nao < 1 or not len(table)
                or table.shape[1] != self.nao*(self.nao+1)//2 or table.dtype.kind != "f"):
            raise ValueError("Host RI requires nonempty real packed factors matching nao")
        if not _owned:
            _check_finite(table)
        table.setflags(write=False)
        object.__setattr__(self, "packed", table)

    @property
    def shape(self):
        return self.packed.shape

    @property
    def dtype(self):
        return self.packed.dtype

    @property
    def nbytes(self):
        return self.packed.nbytes

    ndim = 2

    def tree_flatten(self):
        return (), ref(self)

    @classmethod
    def tree_unflatten(cls, reference, children):
        return _owner(reference)

    def read(self, start, width):
        """Transfer just one auxiliary panel to the calling JAX device."""
        reference = ref(self)

        def panel(offset):
            first = int(offset)
            return _owner(reference).packed[first:first+width]

        shape = jax.ShapeDtypeStruct((width, self.shape[1]), self.dtype)
        return jax.pure_callback(panel, shape, start, vmap_method="sequential")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Host RI factors require tiled reads. Use packed device factors for array export.")

    def get_jk(self, density, *, with_k=True):
        from .jk import build_j_from_df, build_jk_from_df

        if with_k:
            return build_jk_from_df(self, density)
        return build_j_from_df(self, density), None


def as_df_factors(factors):
    """Leave explicitly host-resident factors outside the device array graph."""
    return factors if isinstance(factors, HostRIFactors) else jax.numpy.asarray(factors)
