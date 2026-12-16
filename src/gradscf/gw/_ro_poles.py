"""Dense zero-broadening G0W0 oracle for small common-orbital references.

The largest central spectral weight selects a QP branch. Both spin channels
screen together. The matrix square roots keep the calculation in the original
transition frame so derivatives do not depend on a basis for degenerate RPA
modes. This branch solves a different frequency model from finite-eta CD.
"""

import jax
import jax.numpy as jnp

from .._memory import array_device, array_storage_bytes, resolve_memory_mb, workspace_bytes
from ..solvers.diagnostics import require_converged_derivative
from ..solvers.nonlinear import attach_root
from ..solvers.eigen.spectral import inverse_sqrt
from .g0w0 import _mo_factors
from .outer_response import require_occupation_gap, require_real
from .types import GWResult


def _rpa(energies, factors, nocc):
    """Return R = sqrt(D² + 2 T.T T) and T R^(-1/2), T = B_ov sqrt(D)."""
    gaps = jnp.concatenate([(e[no:] - e[:no, None]).ravel()
                            for e, no in zip(energies, nocc)])
    ov = jnp.concatenate([b[:, :no, no:].reshape(b.shape[0], -1)
                          for b, no in zip(factors, nocc)], axis=1)
    t = ov * jnp.sqrt(gaps)
    matrix = jnp.diag(gaps**2) + 2 * t.T @ t
    root = matrix @ inverse_sqrt(matrix, 0.)
    root = (root + root.T) * .5
    return root, t @ inverse_sqrt(root, 0.)


def _channel(energy, no, static, factors, root, vertices, omega):
    nmo, modes = energy.size, root.shape[0]
    coupling = jnp.einsum("Qpm,Ql->pml", factors, vertices)
    sign = jnp.where(jnp.arange(nmo) < no, -1., 1.)
    eye = jnp.eye(modes, dtype=energy.dtype)
    blocks = energy[:, None, None] * eye + sign[:, None, None] * root
    # Each bath block is unitarily equivalent to diag(e_m +/- Omega).
    bath = jax.scipy.linalg.block_diag(*blocks)
    poles = energy[:, None] + sign[:, None] * omega

    def dominant(args):
        baseline, g = args
        a = jnp.block([[baseline[None, None], g.reshape(1, -1)],
                       [g.reshape(-1, 1), bath]])
        values, vectors = jnp.linalg.eigh(jax.lax.stop_gradient(a))
        weights = vectors[0]**2
        k = jnp.argmax(weights)
        # Rank degenerate competitors by their full central projector weight,
        # as in gw.branches.pole_seeds. Only an isolated winner is admissible.
        groups = jnp.cumsum(jnp.r_[0, jnp.diff(values) > 1e-10])
        totals = jnp.zeros_like(weights).at[groups].add(weights)
        valid = weights[k] - jnp.max(totals.at[groups[k]].set(0.)) > 1e-8
        valid &= jnp.count_nonzero(groups == groups[k]) == 1
        valid &= jnp.min(abs(poles - values[k])) > 1e-10
        return values[k], weights[k], valid

    # Keep branch selection entirely outside the derivative. Attach the
    # converged diagonal Dyson equations together, including higher response.
    seed, weight, valid = jax.lax.map(dominant, (static, coupling))

    def evaluate(qp):
        shifted = qp[:, None, None, None] * eye - blocks
        x = jnp.linalg.solve(shifted, coupling[..., None])[..., 0]
        sigma = jnp.sum(coupling * x, axis=(1, 2))
        z = 1 / (1 + jnp.sum(x**2, axis=(1, 2)))
        return sigma, z

    def residual(qp):
        return qp - static - evaluate(qp)[0]

    # Fixed G0 and W0 make d(residual)/d(qp) diagonal, with entries 1/Z.
    qp = attach_root(residual, seed, tangent_solve=lambda op, rhs: rhs / op(jnp.ones_like(rhs)))
    sigma, z = evaluate(qp)
    error = qp - static - sigma
    valid &= (abs(error) < 1e-9) & (abs(z - weight) < 1e-8)
    return require_converged_derivative(qp, valid), sigma, z, error, valid


def g0w0_poles(*, mo_energy, mo_coeff, nocc, df_factors, static, max_memory=None):
    """Evaluate all real diagonal G0W0 roots with fixed integer spin occupations.

    Input energies and fixed HF baselines are in Hartree. ``mo_coeff`` rotates
    from the common spatial frame into each spin pole frame. The dense solver
    stores one arrowhead matrix at a time and targets small reference tests.
    """
    energy, coeff, factors, static = map(jnp.asarray, (mo_energy, mo_coeff, df_factors, static))
    require_real(energy, coeff, factors, static)
    nmo = energy.shape[-1]
    modes = sum(no * (nmo - no) for no in nocc)
    dimension = 1 + modes * nmo
    if not modes or dimension > 1024:
        raise ValueError(f"RO-GW pole oracle requires arrowhead dimension 2..1024, got {dimension}")
    dtype = jnp.result_type(energy, coeff, factors, static)
    if dtype != jnp.float64:
        raise ValueError("RO-GW pole oracle requires real float64 inputs")
    # Forward working arrays only. The outer AD tape and compiler are separate.
    available = workspace_bytes(resolve_memory_mb(max_memory),
                                resident_bytes=array_storage_bytes(energy, coeff, factors, static),
                                device=array_device(factors, coeff))
    if (10 * dimension**2 + 6 * factors.size + 4 * nmo**2 * modes) * dtype.itemsize > available:
        raise ValueError("RO-GW pole oracle exceeds the memory budget")
    require_occupation_gap(energy, nocc, "RO-GW poles")
    b = jax.vmap(lambda u: _mo_factors(factors, u))(coeff)
    root, vertices = _rpa(energy, b, nocc)
    omega = jnp.linalg.eigvalsh(jax.lax.stop_gradient(root))
    channels = [_channel(e, no, base, f, root, vertices, omega)
                for e, no, base, f in zip(energy, nocc, static, b)]
    qp, sigma, weight, residual, valid = jax.tree.map(lambda *x: jnp.stack(x), *channels)
    return GWResult(mo_energy=qp, mo_coeff=coeff, screening_energy=energy,
                    converged=jnp.all(valid), converged_mask=valid,
                    qp_computed_mask=jnp.ones_like(valid), qp_branch_valid=valid,
                    sigma_qp=sigma.astype(jnp.complex128), qp_weight=weight, qp_residual=residual,
                    method="g0w0_poles")
