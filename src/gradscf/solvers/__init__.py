"""Shared matrix-free numerical solvers; no electronic-structure dependencies."""

from .operators import LinearOperator
from .types import (
    DavidsonSpace,
    EigenResponseConfig,
    EigenSolverConfig,
    LinearSolverConfig,
    EigenResult,
    LinearResult,
)
from .eigen import solve_hermitian
from .linear import solve_linear, solve_complex, solve_tensor_sum
from .types import TensorSumResult, RPAResult
from .eigen.stable_rpa import solve_stable_rpa
from .eigen.structured_rpa import solve_rpa
from .eigen.smo_gd import SMOGDResult, solve_smo_gd

from .types import NonHermitianSolverConfig, NonHermitianResult, NonHermitianSubspaceResult
from .eigen.nonhermitian import solve_nonhermitian
from .scf import SCFConfig, SCFState, SCFResult, solve_scf

__all__ = [
    "DavidsonSpace",
    "EigenResponseConfig",
    "LinearOperator",
    "EigenSolverConfig",
    "LinearSolverConfig",
    "EigenResult",
    "LinearResult",
    "solve_hermitian",
    "solve_linear",
    "solve_complex",
    "solve_tensor_sum",
    "TensorSumResult",
    "solve_stable_rpa",
    "solve_rpa",
    "RPAResult",
    "solve_smo_gd",
    "SMOGDResult",
    "NonHermitianSolverConfig",
    "NonHermitianResult",
    "NonHermitianSubspaceResult",
    "solve_nonhermitian",
    "SCFConfig",
    "SCFState",
    "SCFResult",
    "solve_scf",
]
