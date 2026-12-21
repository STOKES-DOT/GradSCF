"""Static molecular GW working-array plans using the common decimal-MB budget."""
from dataclasses import dataclass

import jax
import numpy as np

from .._memory import (DEFAULT_MAX_MEMORY_MB, array_device, array_storage_bytes,
                      validate_memory_mb, validate_reserved_bytes, workspace_bytes)
from ..scf._pytree import pytree_dataclass
from ._retarded import RetardedBatch


@pytree_dataclass(static_fields=("max_memory", "resident_bytes", "working_bytes",
                                 "frequency_batch", "rhs_batch", "projected_residue",
                                 "screening_config", "retarded_config", "imaginary_working_bytes",
                                 "shared_own_poles", "ri_panel_size", "shift_panel_size",
                                 "spectral_width", "spectral_frame", "allow_spectral_ri"))
@dataclass(frozen=True)
class GWExecutionPlan:
    max_memory: float
    resident_bytes: int
    working_bytes: int
    frequency_batch: int
    rhs_batch: int
    projected_residue: bool = True
    screening_config: object = None
    retarded_config: object = None
    imaginary_working_bytes: int | None = None
    shared_own_poles: bool = False
    ri_panel_size: int = 0
    shift_panel_size: int = 0
    spectral_width: bool = False
    spectral_frame: bool = False
    allow_spectral_ri: bool = True

    @property
    def retarded_batch_size(self):
        return self.retarded_config.size if isinstance(self.retarded_config, RetardedBatch) else 0

    @property
    def real_axis_config(self):
        if self.retarded_batch_size:
            return None
        return self.screening_config if self.retarded_config is None else self.retarded_config


def _ri_layout(q, transitions, pairs, available, *, nrhs=1, nmo=0, spins=1):
    """Compare the work for a shared RI panel and separate dense solves.

    Count multiply-adds in the two transition contractions and in one
    auxiliary preconditioner action. Estimate 40 steps per column with
    a 64-step floor per transfer to allow for reductions and panel setup.
    This conservative crossover keeps small direct solves on LU. It does
    not change the physical residual test or the iteration limit.
    """
    t = transitions
    if not q or not t or not pairs:
        return 0, 0
    dense = q*q*(t + q/3)
    iterative = max(64, 40*nrhs)*q*(2*t + q)
    if dense <= iterative + dense/max(1, pairs//4):
        return 0, 0
    from ._ri_panel import ri_workspace

    # During off-diagonal contractions either ordered vertex can be a full
    # q x nmo panel. The own-pole solve retains a separate zero-frequency RHS.
    width = min(256//nrhs, pairs//spins, nmo or pairs)
    while width >= 2:
        cost = spins*(ri_workspace(q, t, width, nrhs) + 32*width*q*nmo)
        cost += 96*pairs
        # One ordered qsGW panel can otherwise retain most of the MO
        # tensor in the transpose of each implicit Fock matvec.
        if cost <= available and 8*width*q*nmo <= 128 << 20:
            return width, cost
        width //= 2
    return 0, 0


def _plan_retarded_batch(config, available, pairs, per_solve, *, extra=0):
    # Frequencies, contour weights, active flags, sort keys, permutations
    # and scratch. The contracted output is linear in the number of rows.
    fixed = extra + 96*pairs
    if not pairs:
        return RetardedBatch(1), extra
    width = min(int(config.size), pairs, (available-fixed)//max(per_solve, 1))
    if width < 1:
        raise ValueError("One retarded frequency and its index workspace exceed the memory budget")
    return RetardedBatch(width), fixed+width*per_solve


def _plan_matrix_free(config, q, transitions, dtype, maximum, resident, device, *, nrhs=1):
    from ..solvers import LinearSolverConfig
    from ..solvers.memory import plan_linear
    from .screened import RetardedConfig, _JACOBI_ROWS

    if not isinstance(config, LinearSolverConfig) or config.method != "gmres":
        raise ValueError("Screening configuration must be a shared GMRES LinearSolverConfig")
    # Weighted transition vectors, RHS copies and actual residual checks.
    action_bytes = 8*(q+transitions)*nrhs*dtype.itemsize
    if isinstance(config, RetardedConfig) and config.jacobi:
        # Pair squares, real/imaginary reductions and the complex scaling.
        action_bytes += (8*min(q, _JACOBI_ROWS)*transitions + 4*q)*dtype.itemsize
    return plan_linear(2*q, dtype, config, maximum, resident_bytes=resident,
                       operator_min_bytes=action_bytes, nrhs=nrhs, device=device)


def factor_promotion_bytes(factors, dtype):
    """Reserve a possible whole-factor cast retained by J/legacy contractions."""
    dtype = np.dtype(dtype)
    return factors.size*dtype.itemsize if np.dtype(factors.dtype) != dtype else 0


def plan_gw(factors, coefficients, *, nocc, n_targets, n_g, screening_shape, nw,
            max_memory=DEFAULT_MAX_MEMORY_MB, reserved_bytes=0, screening_config=None,
            naux=None, retarded_config=None, spin_channels=1):
    """Reserve selected vertices, screening data and complex dense solve work.

    Caller-owned F/h/D/energies belong in reserved_bytes. Factor preparation
    and nonlinear response have different lifetimes; this plan covers the
    selected molecular forward kernels, not arbitrary outer AD/model state or
    compiler/allocator residency. Mandatory outputs are never truncated.
    Pass naux with factors=None for a source that supplies MO vertices directly.
    """
    maximum = validate_memory_mb(max_memory)
    reserved = validate_reserved_bytes(reserved_bytes)
    vertices_only = nw is None
    nocc, n_targets, n_g, nw = (
        validate_reserved_bytes(x, name=name) for x, name in
        ((nocc, "nocc"), (n_targets, "n_targets"), (n_g, "n_g"), (0 if vertices_only else nw, "nw")))
    no, nv = (validate_reserved_bytes(x, name="screening dimension") for x in screening_shape)
    if factors is None:
        q = validate_reserved_bytes(naux, name="streamed auxiliary rank")
        dtype = np.dtype(coefficients.dtype)
        promoted = 0
    else:
        q = factors.shape[0]
        dtype = np.dtype(np.result_type(factors.dtype, coefficients.dtype))
        promoted = factor_promotion_bytes(factors, dtype)
    item = dtype.itemsize
    pairs = n_targets*n_g
    # Two independent Qpm vertices, OV factors, target exchange blocks, and
    # fixed-frequency projected W (including its zero-frequency subtraction).
    selected = q*(2*pairs+no*nv+2*n_targets*nocc)
    resident = reserved+array_storage_bytes(factors, coefficients)+promoted+item*selected
    if vertices_only:
        # Analytic evGW checks the eigensystem and projection budget in
        # _adaptive._inputs. CD would otherwise reserve all remaining memory.
        workspace_bytes(maximum, resident_bytes=resident, device=array_device(factors, coefficients))
        return GWExecutionPlan(maximum, resident, 0, 1, 1)
    resident += item*2*(nw+1)*pairs
    device = array_device(factors, coefficients)
    available = workspace_bytes(maximum, resident_bytes=resident, device=device)
    transitions = no*nv
    dense_elements = 8*q*q+4*q*transitions
    complex_item = 2*item
    # Keep the legacy conservative coupled reservation unless a separate
    # real-axis solver is selected. Then the virtual dielectric is real.
    direct_real_iw = (retarded_config is not None and screening_config is None
                      and not np.issubdtype(dtype, np.complexfloating))
    iw_item = item if direct_real_iw else complex_item
    iw_minimum = dense_elements*iw_item
    iw_per_rhs = 4*q*iw_item
    if screening_config is not None:
        screening_config, iw_minimum = _plan_matrix_free(
            screening_config, q, transitions, dtype, maximum, resident, device)
        iw_per_rhs += 4*transitions*complex_item
    if not pairs:
        iw_minimum = iw_per_rhs = 0
    if iw_minimum+iw_per_rhs > available:
        raise ValueError("GW minimum screening workspace exceeds the memory budget")
    rhs = min(max(1, pairs), max(1, (available-iw_minimum)//max(1, iw_per_rhs)))
    per_frequency = iw_minimum+rhs*iw_per_rhs
    frequencies = (1 if screening_config is not None
                   else min(max(1, nw), max(1, available//max(1, per_frequency))))
    imaginary_working = per_frequency*frequencies

    real_working = dense_elements*complex_item if pairs else 0
    if isinstance(retarded_config, RetardedBatch):
        retarded_config, real_working = _plan_retarded_batch(
            retarded_config, available, pairs, complex_item*(dense_elements+16*q))
    elif retarded_config is not None:
        retarded_config, real_working = _plan_matrix_free(
            retarded_config, q, transitions, dtype, maximum, resident, device, nrhs=int(bool(pairs)))
    elif screening_config is not None:
        real_working = iw_minimum+iw_per_rhs
    # Preserve the small all-at-once GPU path when it already fits.
    dense_residue = pairs*dense_elements*complex_item
    projected = (retarded_config is not None or screening_config is not None
                 or getattr(device, "platform", "cpu") == "cpu" or dense_residue > available)
    ri_width = 0
    if (projected and screening_config is None and dtype == np.float64
            and (retarded_config is None or isinstance(retarded_config, RetardedBatch))):
        ri_width, ri_bytes = _ri_layout(q, transitions, pairs, available, spins=spin_channels)
        # A graphical anchor may need the remaining space, so also budget
        # for the original real-axis batch when the panel cannot coexist.
        real_working = max(real_working, ri_bytes)
    working = max(imaginary_working, real_working if projected else dense_residue)
    # At an on-shell update the diagonal probes share W^R(0). Budget
    # the extra RHS panel and (for matrix-free action) transition products.
    panel = 8 * n_targets * complex_item * (
        q + (transitions if screening_config or retarded_config else 0))
    share = projected and n_targets == n_g and n_g > 1 and real_working + panel <= available
    if share:
        working = max(working, real_working + panel)
    return GWExecutionPlan(maximum, resident, working, frequencies, rhs, projected,
                           screening_config, retarded_config, imaginary_working, share, ri_width)


def plan_qsgw(factors, occupied_virtual, *, nw, max_memory=DEFAULT_MAX_MEMORY_MB,
              reserved_bytes=0, screening_config=None, retarded_config=None, dtype=None):
    """Stream exact endpoint products into an MO matrix, retaining no W cube.

    The caller reserves AO/frame arrays; factors and the OV response remain
    live here. Imaginary RHS columns are tiled; the shared retarded own-pole
    solve retains a complete Q-by-MO block, including its complex workspace.
    """
    maximum = validate_memory_mb(max_memory)
    reserved = validate_reserved_bytes(reserved_bytes)
    nw = validate_reserved_bytes(nw, name="nw")
    q, n, _ = factors.shape
    if factors.shape != (q, n, n) or occupied_virtual.ndim != 3 or occupied_virtual.shape[0] != q:
        raise ValueError("qsGW requires full MO factors and matching OV response factors")
    no, nv = occupied_virtual.shape[1:]
    dtype = np.dtype(np.result_type(factors.dtype, occupied_virtual.dtype,
                                    factors.dtype if dtype is None else dtype))
    item = dtype.itemsize
    resident = reserved + array_storage_bytes(factors, occupied_virtual) + item*(8*n*n+4*n+2*nw)
    device = array_device(factors, occupied_virtual)
    available = workspace_bytes(maximum, resident_bytes=resident, device=device)
    complex_item = 2*item
    transitions = no*nv
    dense_elements = 8*q*q+4*q*transitions
    # Independent non-own vertices and the shared full Q-by-MO own-pole RHS,
    # screened RHS, solution, and real/complex solve/update copies coexist.
    extra = 4*q*n*item+2*(4*q+4*n)*complex_item+4*q*n*complex_item
    direct_real_iw = (retarded_config is not None and screening_config is None
                      and not np.issubdtype(dtype, np.complexfloating))
    iw_item = item if direct_real_iw else complex_item
    iw_per_rhs = (4*q+4*n)*iw_item
    iw_minimum = dense_elements*iw_item
    if screening_config is not None:
        iw_per_rhs += 4*transitions*complex_item
        screening_config, iw_minimum = _plan_matrix_free(
            screening_config, q, transitions, dtype, maximum, resident+extra+iw_per_rhs,
            device, nrhs=n)
    iw_minimum += extra
    if iw_minimum+iw_per_rhs > available:
        raise ValueError("qsGW minimum screening workspace exceeds the memory budget")
    rhs = min(max(1, n), max(1, (available-iw_minimum)//max(1, iw_per_rhs)))
    imaginary_working = iw_minimum+rhs*iw_per_rhs

    if isinstance(retarded_config, RetardedBatch):
        retarded_config, real_working = _plan_retarded_batch(
            RetardedBatch(min(n, retarded_config.size)), available, n*n,
            complex_item*(dense_elements+16*q+2*q*n+4*n), extra=extra)
    elif retarded_config is not None:
        retarded_config, real_workspace = _plan_matrix_free(
            retarded_config, q, transitions, dtype, maximum, resident+extra, device, nrhs=n)
        real_working = real_workspace+extra
    elif screening_config is None:
        real_working = dense_elements*complex_item+extra
    else:
        real_working = imaginary_working
    ri_width = 0
    if (screening_config is None and dtype == np.float64
            and (retarded_config is None or isinstance(retarded_config, RetardedBatch))):
        ri_width, ri_bytes = _ri_layout(q, transitions, n*n, available-extra-8*q*q,
                                        nrhs=2, nmo=n)
        if ri_width:
            real_working = extra+8*q*q+ri_bytes
    return GWExecutionPlan(maximum, resident, max(imaginary_working, real_working), 1, rhs,
                           True, screening_config, retarded_config, imaginary_working,
                           ri_panel_size=ri_width)


def full_gw_working_bytes(naux, nmo, nw, *, transitions=None, screening_size=0, itemsize=8):
    """Conservative known forward arrays for the retained full/reference route."""
    pairs = nmo*nmo
    storage = itemsize*(2*naux*pairs+2*(nw+1)*pairs)
    if transitions is not None:
        storage += itemsize*(16*transitions**2+2*(nw+3)*transitions*pairs+3*naux*transitions)
    else:
        batched = nw*naux*naux*16*2 <= (1 << 31)
        storage += 16*(8*naux*naux+2*naux*screening_size)*(nw if batched else 1)
    return storage


def cpu_resolvent_inputs(arrays, default_device, *, allow_traced=False):
    """Never select the host eigensolver for GPU or unplaced operands."""
    if default_device is not None and getattr(default_device, "platform", default_device) != "cpu":
        return False
    for value in jax.tree.leaves(arrays):
        # An outer jit target cannot be inferred from captured constants.
        # Require a CPU context or a process restricted to the CPU backend.
        if isinstance(value, jax.core.Tracer):
            if not allow_traced or (default_device is None and jax.config.jax_platforms != "cpu"):
                return False
            continue
        # NumPy inputs can be moved by the caller's default JAX placement.
        # Require actual array devices, including C/B/F/h/D as well as e.
        if not isinstance(value, jax.Array):
            return False
        devices = value.devices()
        if not devices or any(device.platform != "cpu" for device in devices):
            return False
    return True


def spin_resolvent_fits(plan, nmo, naux, transitions):
    """Reserve both projected spin frames in addition to the CD workspace."""
    if not (0 < transitions <= 768 and transitions*nmo*nmo <= 4_000_000):
        return False
    # Complex128 eigensolver work and basis transforms, joint transition
    # vertices, plus left/right pair panels, shifts, solutions and slopes.
    elements = 16*transitions**2 + 6*naux*transitions + 2*10*transitions*nmo*nmo
    available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes)
    return 16*elements + plan.working_bytes <= available
