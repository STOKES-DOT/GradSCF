"""Host-built intermediate-representation transforms for molecular scGW.

The sampler fixes beta, the spectral bandwidth, and the IR cutoff outside
the differentiable calculation. JAX receives only nodes and linear maps.
The closed-shell real, symmetric vertices give a real even boson response.
"""

from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from ..scf._pytree import pytree_dataclass


@pytree_dataclass(
    static_fields=("beta", "nw", "wmax", "eps", "auxiliary_block", "orbital_block")
)
@dataclass(frozen=True)
class SparseIRGrid:
    """Sparse nodes and fit/evaluation matrices with the sample axis leading.

    The fermion nodes contain both frequency signs in ascending order.
    The boson nodes contain zero and positive frequencies; its transforms
    use only the IR basis functions even under tau -> beta - tau.
    """

    beta: float
    nw: int
    wmax: float
    eps: float
    auxiliary_block: int
    orbital_block: int
    fermion: jax.Array
    boson: jax.Array
    tau_f: jax.Array
    tau_b: jax.Array
    eval_f_iw: jax.Array
    fit_f_iw: jax.Array
    eval_f_tau: jax.Array
    fit_f_tau: jax.Array
    eval_f_tau_b: jax.Array
    eval_f_beta_minus_tau_b: jax.Array
    eval_f_beta: jax.Array
    fermion_parity: jax.Array
    fit_b_tau: jax.Array
    eval_b_iw: jax.Array
    fit_b_iw: jax.Array
    eval_b_tau_f: jax.Array
    eval_b_zero: jax.Array


def _checked_fit(matrix, weights=None):
    if weights is None:
        fit = np.linalg.pinv(matrix)
    else:
        fit = np.linalg.pinv(matrix * weights[:, None]) * weights
    residual = fit @ matrix - np.eye(matrix.shape[1])
    if not np.all(np.isfinite(fit)) or np.linalg.norm(residual, ord=np.inf) > 1e-8:
        raise ValueError(
            "Sparse-IR sampling has insufficient rank or conditioning; relax the IR cutoff "
            "or adjust the spectral bandwidth"
        )
    return fit


def build_sparse_ir_grid(
    *, beta: float, wmax: float, eps: float = 1e-12,
    auxiliary_block: int = 32, orbital_block: int = 32,
) -> SparseIRGrid:
    """Build fixed IR transforms for inverse temperature and bandwidth in Ha units.

    The sparse-ir dependency is needed for grid construction only. Reuse the grid
    across differentiation and convergence comparisons with a fixed discretization.
    The IR singular-value cutoff controls basis truncation; converging an energy
    can require a separate bandwidth and cutoff check.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Sparse-IR scGW grid construction requires JAX float64")
    beta, wmax, eps = float(beta), float(wmax), float(eps)
    if not (np.isfinite(beta) and beta > 0):
        raise ValueError("beta must be positive and finite")
    if not (np.isfinite(wmax) and wmax > 0 and np.isfinite(beta * wmax)):
        raise ValueError("wmax and beta * wmax must be positive and finite")
    if not (np.isfinite(eps) and 0 < eps < 1):
        raise ValueError("eps must be finite and between zero and one")
    for name, value in (("auxiliary_block", auxiliary_block), ("orbital_block", orbital_block)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    try:
        from sparse_ir import LogisticKernel, compute_sve, finite_temp_bases
    except ImportError as exc:
        raise ImportError(
            "Sparse-IR scGW grid construction requires sparse-ir>=1.1.7,<2."
        ) from exc

    # Use the full host SVD and share it between the two statistics.
    kernel = LogisticKernel(beta * wmax)
    expansion = compute_sve(kernel, eps, svd_strat="default")
    fermionic_basis, bosonic_basis = finite_temp_bases(beta, wmax, eps, sve_result=expansion)
    tau_f = fermionic_basis.default_tau_sampling_points()
    tau_b = np.sort(bosonic_basis.default_tau_sampling_points())
    if not np.allclose(tau_b + tau_b[::-1], beta, atol=32 * np.finfo(float).eps * beta, rtol=0):
        raise RuntimeError("Sparse-IR bosonic time nodes must pair about beta/2")
    nf = np.sort(fermionic_basis.default_matsubara_sampling_points())
    nb = np.unique(np.r_[0, bosonic_basis.default_matsubara_sampling_points(positive_only=True)])
    nw = nf.size // 2
    if not (nw and nf.size == 2 * nw and np.all(nf[nw:] > 0)
            and np.array_equal(nf[:nw], -nf[nw:][::-1])):
        raise RuntimeError("Sparse-IR fermionic nodes must occur in signed pairs")

    f_iw = fermionic_basis.uhat(nf).T
    f_tau = fermionic_basis.u(tau_f).T
    f_tau_b = fermionic_basis.u(tau_b).T
    f_parity = fermionic_basis.u.symm
    even = bosonic_basis.u.symm == 1
    b_iw = bosonic_basis.uhat(nb)[even].real.T
    b_tau = bosonic_basis.u(tau_b)[even].T
    # Match the least-squares metric of the full signed boson grid while
    # storing only the independent nonnegative values.
    b_weights = np.where(nb == 0, 1.0, np.sqrt(2.0))
    b_iw_fit = _checked_fit(b_iw, weights=b_weights)
    matrices = dict(
        fermion=nf * (np.pi / beta),
        boson=nb * (np.pi / beta),
        tau_f=tau_f,
        tau_b=tau_b,
        eval_f_iw=f_iw,
        fit_f_iw=_checked_fit(f_iw),
        eval_f_tau=f_tau,
        fit_f_tau=_checked_fit(f_tau),
        eval_f_tau_b=f_tau_b,
        eval_f_beta_minus_tau_b=f_tau_b * f_parity,
        eval_f_beta=fermionic_basis.u(beta),
        fermion_parity=f_parity,
        fit_b_tau=_checked_fit(b_tau),
        eval_b_iw=b_iw,
        fit_b_iw=b_iw_fit,
        eval_b_tau_f=bosonic_basis.u(tau_f)[even].T,
        eval_b_zero=bosonic_basis.u(0.0)[even],
    )
    return SparseIRGrid(
        beta=beta, nw=nw, wmax=wmax, eps=eps,
        auxiliary_block=int(auxiliary_block), orbital_block=int(orbital_block),
        **{name: jnp.asarray(matrix) for name, matrix in matrices.items()},
    )


__all__ = ["SparseIRGrid", "build_sparse_ir_grid"]
