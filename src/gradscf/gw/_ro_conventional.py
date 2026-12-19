"""Small-system, common-orbital four-center RO-GW and static screening."""
import jax
import jax.numpy as jnp

from .._memory import array_device, array_storage_bytes, workspace_bytes
from ..ao2mo import transform_eri_block
from ..ao2mo.reference import physical_integrals_valid, validate_integrals
from ..solvers import LinearSolverConfig, solve_linear
from ._spin_conventional import transition_coefficients, transition_gaps
from .outer_response import require_valid


def common_eri(coefficients, source, max_memory, *, reserved_bytes=0):
    """Transform the bare interaction once into the ordered common frame."""
    if "df_factors" in source:
        raise ValueError("Conventional RO-GW requires a four-center SCF source")
    return transform_eri_block((coefficients,)*4, **source, max_memory=max_memory,
                               reserved_bytes=reserved_bytes)


def checked_eri(hcore, eri, nocc, max_memory):
    """Budget dense pair and transition storage before projecting roundoff."""
    hcore, eri = validate_integrals(hcore, eri)
    n = len(hcore)
    t = sum(no*(n-no) for no in nocc)
    available = workspace_bytes(max_memory, device=array_device(eri, hcore),
                                resident_bytes=array_storage_bytes(eri, hcore))
    # Symmetry projections, W, transition columns, Cholesky and checked solve.
    if (5*n**4 + 10*t*n*n + 8*t*t + 16*n*n)*eri.dtype.itemsize > available:
        raise ValueError("Four-center RO-GW screening exceeds max_memory. Use an auxiliary basis.")
    valid = physical_integrals_valid(hcore, eri)
    if isinstance(valid, jax.core.Tracer):
        require_valid(valid, jnp.max(jnp.abs(eri)), "RO-GW four-center ERI symmetry")
    elif not bool(valid):
        raise ValueError("RO-GW requires finite permutation-symmetric four-center integrals")
    for axes in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
        eri = .5*(eri+eri.transpose(axes))
    return eri


def static_interaction(result, eri, nocc):
    """W = V - V T [diag(gaps/2) + Tᵀ V T]⁻¹ Tᵀ V in the common MO frame.

    Each spin channel contributes independently. The transition coefficients
    are the spin pole rotations, and W0 retains the original screening spectrum.
    """
    n = len(eri)
    gaps = transition_gaps(result.screening_energy, nocc)
    if not gaps.size:
        return eri, jnp.array(True)
    ov = transition_coefficients(result.mo_coeff, nocc)
    t = jnp.concatenate([jnp.einsum("pi,qa->pqia", o, v).reshape(n*n, -1)
                         for o, v in ov], axis=1)
    v = eri.reshape(n*n, n*n)
    rhs = t.T @ v
    matrix = rhs @ t + jnp.diag(.5*gaps)
    matrix = .5*(matrix+matrix.T)
    config = LinearSolverConfig(method="direct", rtol=1.e-11, atol=1.e-13, max_dense=gaps.size)
    solved = solve_linear(matrix, rhs, config=config, cholesky=jnp.linalg.cholesky(matrix))
    w = v-rhs.T @ solved.solution
    return (.5*(w+w.T)).reshape(eri.shape), solved.converged & jnp.all(gaps > 1.e-10)
