"""Molecular CD residues with one real dRPA frame for many complex shifts."""
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import array_device, workspace_bytes
from ._graphical import grid_options, grid_workspace
from ._low_rank import drpa_eigh
from ._qp_anchor import anchor_workspace


class ShiftedCD(NamedTuple):
    values: jax.Array
    vectors: jax.Array
    matrix: jax.Array
    diagonal: jax.Array


def _charge_vertices(channels):
    gaps, panels = [], []
    for energy, ov, spin in channels:
        no = ov.shape[1]
        i, a = energy if isinstance(energy, tuple) else (energy[:no], energy[no:])
        gaps.append((a[None, :]-i[:, None]).reshape(-1))
        panels.append(ov.reshape(ov.shape[0], -1)*jnp.sqrt(2*spin))
    return jnp.concatenate(gaps), jnp.concatenate(panels, axis=1)


def spin_graphical_frame(channels):
    """One stopped real anchor basis beside the complex CPU resolvent."""
    from ..solvers.linear.shifted import ShiftedFactorization

    gap, b = _charge_vertices(channels)
    t = b*jnp.sqrt(gap)
    matrix = jax.lax.stop_gradient(jnp.diag(gap**2)+t.T@t)
    return ShiftedFactorization(matrix, *drpa_eigh(matrix))


def prepare_shifts(shared, stacked, scan):
    """Share an exact transition operator across QP targets and Newton steps.

    With d = gap - i eta, T = B sqrt(2 s d) and z = w + i eta, apply
    -T (diag(d²) + T.T T - z² I)^-1 T.T. The four-center driver supplies
    B.T B and ordered pair vertices directly. Only the preconditioner uses
    the real dRPA eigensystem. Keep both ordered vertices live for AD.
    """
    plan = shared["execution_plan"]
    transition = shared.get("transition")
    # For UGW the dielectric frame is common, but the two orbital frames
    # have independent RHS vertices. Avoid concatenating the spin panels.
    rows = stacked if isinstance(stacked, tuple) else (stacked,)
    if transition is None:
        left_key, right_key = "b_pm", "b_mp"
        n = sum(ov.shape[1]*ov.shape[2] for _, ov, _ in shared["channels"])
    else:
        left_key, right_key = "c_left", "c_right"
        n = transition["gap"].size
    left = rows[0][left_key]
    p, q, g = left.shape
    # Limit dense transition storage. A very small auxiliary basis
    # already makes direct dielectric solves cheaper than this transform.
    if not (n and p and g) or n > 1024 or n > 4*q:
        return shared, stacked
    if len(rows) == 1 and not plan.retarded_batch_size and n < 8:
        return shared, stacked
    _, points, keep = grid_options(scan)
    available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes,
                                device=array_device(left))
    # Include the real frame, the complex operator, projected vertices,
    # residuals, a single-column LU repair and transient basis transforms.
    required = 16*(10*n*n + 3*q*n + len(rows)*(2*p*n*g + 12*n*min(256, p*g)))
    search = anchor_workspace(n, q, g) + grid_workspace(points, n*g, p, keep)
    # Independent spin roots can overlap. Allocate only a per-spin share
    # of the remaining grid workspace to each local panel planner.
    per_spin = (available-required)//len(rows)
    if max(search, plan.working_bytes) > per_spin:
        return shared, stacked
    if transition is None:
        gap, b = _charge_vertices(shared["channels"])
        v = b.T @ b
    else:
        gap, v = transition["gap"], 4*transition["matrix"]
    def operator(d):
        t = jnp.sqrt(d)
        return jnp.diag(d**2)+t[:, None]*v*t
    values, vectors = drpa_eigh(jax.lax.stop_gradient(operator(gap)))
    d = gap-1j*shared["eta"]
    matrix = operator(d)
    # Diagonal in the real frame includes the actual finite width.
    diagonal = jnp.sum(vectors*(jax.lax.stop_gradient(matrix) @ vectors), axis=0)
    state = ShiftedCD(values, vectors, matrix, diagonal)
    def vertex(x):
        return jnp.sqrt(d)[None, :, None] * (b.T @ x if transition is None else 2*x)
    charged = replace(plan, resident_bytes=plan.resident_bytes+available-per_spin)
    transformed = tuple(dict(row, shift_left=vertex(row[left_key]),
                             shift_right=vertex(row[right_key])) for row in rows)
    return (dict(shared, shifted=state, execution_plan=charged),
            transformed if isinstance(stacked, tuple) else transformed[0])


def _refine(operator, rhs, vectors, denominator, *, rtol, atol, steps):
    """Apply a common diagonal preconditioner to a panel of shifted systems."""
    def update(r):
        return vectors @ ((vectors.T @ r)/denominator)
    bound = atol+rtol*jnp.linalg.norm(rhs, axis=0)
    def evaluate(x):
        r = rhs-operator(x)
        ok = jnp.isfinite(bound) & (jnp.linalg.norm(r, axis=0) <= bound)
        return x, r, ok
    def advance(state):
        k, x, residual, ok = state
        x = jnp.where(ok, x, x+update(residual))
        return k+1, *evaluate(x)
    _, x, _, ok = jax.lax.while_loop(
        lambda s: (s[0] < steps) & ~jnp.all(s[3]), advance,
        (0, *evaluate(update(rhs))))
    return x, ok


def shifted_action(state, frequencies, rhs, eta, *, rtol=1.e-12, atol=1.e-14):
    """Solve all shifted equations together, checking the physical residual.

    Each unconverged column is repaired separately. The transpose uses
    ordinary transpose (JAX complex convention), including nonsymmetric
    perturbations of the underlying interaction.
    """
    shifts = (frequencies+1j*eta)**2
    rhs = jnp.asarray(rhs, dtype=state.matrix.dtype)
    def apply(x):
        return state.matrix @ x-shifts*x
    def solve(transpose):
        def numerical(operator, b):
            denominator = state.diagonal[:, None]-shifts
            x, ok = _refine(operator, b, state.vectors, denominator, rtol=rtol, atol=atol, steps=10)
            failed = jnp.nonzero(~ok, size=shifts.size)[0]
            matrix = state.matrix.T if transpose else state.matrix
            def repair(k, current):
                j = failed[k]
                a = matrix-shifts[j]*jnp.eye(matrix.shape[0], dtype=matrix.dtype)
                y = jnp.linalg.solve(a, b[:, j])
                error = jnp.linalg.norm(a @ y-b[:, j])
                valid = jnp.isfinite(error) & (error <= atol + rtol*jnp.linalg.norm(b[:, j]))
                return current.at[:, j].set(jnp.where(valid, y, jnp.nan))
            return jax.lax.fori_loop(0, (~ok).sum(), repair, x)
        return numerical
    solution = jax.lax.custom_linear_solve(apply, rhs[..., 0].T, solve=solve(False),
                                           transpose_solve=solve(True))
    return -solution.T[..., None]
