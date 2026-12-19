"""Experimental real, static, spin-adapted X-BSE/TDA on high-spin RO references.

The scalar GW increment and selective screening are model assumptions. This
module does not implement a dynamical functional derivative of the GW self-energy.
See XBSE.md for conventions, validation and the reference-root prescription.
"""
from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from gradscf.io._hooks import recorded
from .._memory import DEFAULT_MAX_MEMORY_MB
from ..gw.ro import ROGWResult, real_symmetric
from ..ao2mo.reference import physical_integrals_valid, validate_integrals
from ..scf._pytree import pytree_dataclass
from ..solvers import EigenResult, EigenSolverConfig, solve_hermitian
from ..solvers.diagnostics import require_converged_derivative
from ._spin_tensor import spin_tensor_basis
from ._tensor_action import tensor_operator


@pytree_dataclass(static_fields=("ncore", "nopen", "kernel"))
@dataclass(frozen=True)
class XBSEModel:
    """Common-frame neutral Hamiltonian with RI vertices or four-center ERIs."""

    f0: jax.Array
    fz: jax.Array
    h_screened: jax.Array
    reference_energy: jax.Array
    factors: jax.Array | None
    screened_factors: jax.Array | None
    ncore: int
    nopen: int
    kernel: str
    mo_eri: jax.Array | None = None
    screened_eri: jax.Array | None = None

    def interaction(self, p, q, r, s):
        """Selected U[pq,rs] in chemists' notation, with broadcastable indices."""
        if self.kernel == "selective":
            def cv(i, j):
                return ((jnp.minimum(i, j) < self.ncore)
                        & (jnp.maximum(i, j) >= self.ncore + self.nopen))
            use_bare = cv(p, q) | cv(r, s)
        if self.mo_eri is not None:
            w = self.screened_eri[p, q, r, s]
            return jnp.where(use_bare, self.mo_eri[p, q, r, s], w) if self.kernel == "selective" else w
        b = self.factors.transpose(1, 2, 0)
        right = self.screened_factors.transpose(1, 2, 0)[r, s]
        if self.kernel == "selective":
            right = jnp.where(use_bare[..., None], b[r, s], right)
        return jnp.sum(b[p, q] * right, axis=-1)

    @property
    def h_eff(self):
        """Eq. (16) in the full orbital frame, including the selective counterterm."""
        if self.kernel == "screened" or self.ncore == 0:
            return self.h_screened
        p = jnp.arange(len(self.f0))
        core, virt = p < self.ncore, p >= self.ncore + self.nopen
        density = core.astype(self.f0.dtype) + (~virt).astype(self.f0.dtype)
        # Delta J has a CV output pair. Delta K can only contract a closed
        # orbital, whose occupation 2 cancels the 1/2 in the counterterm.
        if self.mo_eri is None:
            b = self.factors
            diff = b - self.screened_factors
            dj = jnp.einsum("Ppq,Pi,i->pq", b, jnp.diagonal(diff, axis1=1, axis2=2), density)
            dk = jnp.einsum("Ppi,Pqi->pq", b[:, :, :self.ncore], diff[:, :, :self.ncore])
        else:
            diff = self.mo_eri-self.screened_eri
            dj = jnp.einsum("pqii,i->pq", diff, density)
            dk = jnp.einsum("piqi->pq", diff[:, :self.ncore, :, :self.ncore])
        cv = core[:, None] & virt[None, :]
        return self.h_screened - (cv | cv.T) * dj + (virt[:, None] | virt[None, :]) * dk


class XSector(NamedTuple):
    e: jax.Array
    roots: EigenResult


class XBSEResult(NamedTuple):
    """Energies in Ha. The reference sector includes the zero root."""

    sectors: dict[int, XSector]
    reference_root: jax.Array
    reference_shift: jax.Array
    reference_weight: jax.Array
    missing_weight: jax.Array
    reference_valid: jax.Array

    def relative_energies(self, spin2, root=0):
        """Return all sectors in Ha relative to one computed state.

        The origin is a doubled spin and a zero-based index within its
        sector. Retain the zero and all lower states, including their signs.
        """
        if (isinstance(spin2, bool) or not isinstance(spin2, Integral)
                or spin2 not in self.sectors):
            raise ValueError("Choose a computed spin2 sector")
        sector = self.sectors[spin2]
        if (isinstance(root, bool) or not isinstance(root, Integral)
                or not 0 <= root < len(sector.e)):
            raise ValueError("Choose a computed root in the origin sector")
        origin = sector.e[root]
        return {s: states.e - origin for s, states in self.sectors.items()}


def build_xbse_model(f0, factors=None, screened=None, *, ncore, nopen, kernel="selective",
                     mo_eri=None, screened_eri=None):
    """Construct Eqs. (13)–(17) from the *response* F⁰, B[Q,p,q] and ε⁻¹(0).

    MO order is C/O/V. The fully screened control replaces all direct terms
    by W. For an HF limit use the HF scalar Fock and identity screening.
    A conventional input supplies mo_eri and screened_eri in chemists' order.
    """
    return _assemble(f0, factors, screened, ncore, nopen, kernel, exact_one=False,
                     mo_eri=mo_eri, screened_eri=screened_eri)


def one_electron_model(hcore, factors, screened, *, kernel="selective"):
    """Exact neutral N=1 control in the supplied orthonormal O/V frame.

    The first orbital is singly occupied. B and ε⁻¹(0) define the normal
    ordering and spin Focks. No charged Dyson roots enter this constraint.
    """
    return _assemble(hcore, factors, screened, 0, 1, kernel, exact_one=True)


def _assemble(matrix, factors, screened, ncore, nopen, kernel, *, exact_one,
              mo_eri=None, screened_eri=None):
    matrix = jnp.asarray(matrix)
    if matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a square one-body matrix")
    matrix = real_symmetric(matrix)
    n = len(matrix)
    if (any(not isinstance(k, Integral) or isinstance(k, bool) for k in (ncore, nopen))
            or min(ncore, nopen) < 0 or ncore + nopen > n or ncore + nopen == 0):
        raise ValueError("Invalid RO occupations")
    orbitals = jnp.arange(n)
    closed = orbitals < ncore
    virtual = orbitals >= ncore + nopen
    if kernel not in ("selective", "screened"):
        raise ValueError("kernel must be 'selective' or 'screened'")
    density = closed.astype(matrix.dtype) + (~virtual).astype(matrix.dtype)
    if mo_eri is not None or screened_eri is not None:
        if factors is not None or screened is not None or mo_eri is None or screened_eri is None:
            raise ValueError("Supply either RI data or both bare and screened four-center ERIs")
        _, mo_eri = validate_integrals(matrix, mo_eri)
        _, screened_eri = validate_integrals(matrix, screened_eri)
        dtype = jnp.result_type(matrix, mo_eri, screened_eri)
        matrix, mo_eri, screened_eri = (x.astype(dtype) for x in (matrix, mo_eri, screened_eri))
        valid = physical_integrals_valid(matrix, mo_eri) & physical_integrals_valid(matrix, screened_eri)
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError("Expected permutation-symmetric X-BSE integrals")
        screened_eri = jnp.where(valid, screened_eri, jnp.nan)
        b = wb = None
        j = jnp.einsum("pqii,i->pq", screened_eri, density)
        def exchange(start, stop):
            return jnp.einsum("piqi->pq", screened_eri[:, start:stop, :, start:stop])
    else:
        if factors is None or screened is None:
            raise ValueError("Expected both RI factors and inverse dielectric")
        b, metric = map(jnp.asarray, (factors, screened))
        if b.ndim != 3 or not b.size or b.shape[1:] != (n, n) or metric.shape != (len(b), len(b)):
            raise ValueError("Incompatible RI factors and inverse dielectric")
        b, metric = map(real_symmetric, (b, metric))
        dtype = jnp.result_type(matrix, b, metric)
        matrix, b, metric = (x.astype(dtype) for x in (matrix, b, metric))
        wb = jnp.einsum("PQ,Qij->Pij", metric, b)
        j = jnp.einsum("Ppq,Pi,i->pq", b, jnp.diagonal(wb, axis1=1, axis2=2), density)
        def exchange(start, stop):
            return jnp.einsum("Qpi,Qqi->pq", b[:, :, start:stop], wb[:, :, start:stop])

    ko = exchange(ncore, ncore + nopen)
    fz = -0.5 * ko
    if exact_one:
        # The two-body operator annihilates every N=1 determinant. Build
        # F⁰ from h so the neutral action has no cancellation through W.
        h = matrix
        f0 = h + j + fz
        eref = h[0, 0]
    else:
        f0 = matrix
        h = f0 - j + exchange(0, ncore) - fz
        # 1/2 sum_sigma tr[D_sigma (h + F_sigma)] in the highest-weight reference.
        eref = (density @ jnp.diag(h + f0) + jnp.diag(fz)[ncore:ncore + nopen].sum()) * 0.5
    return XBSEModel(f0, fz, h, eref, b, wb, ncore, nopen, kernel, mo_eri, screened_eri)


def build_xbse_operator(model, spin2, *, ms2=None, max_memory=DEFAULT_MAX_MEMORY_MB):
    """Return the matrix-free operator and the sparse basis for doubled S_t and M_t."""
    basis = spin_tensor_basis(len(model.f0), model.ncore, model.nopen, spin2, ms2)
    return tensor_operator(model, basis, max_memory=max_memory), basis


def _reference(roots, index):
    weights = jax.lax.stop_gradient(roots.vectors[index] ** 2)
    choice = jnp.argmax(weights)
    missing = jnp.maximum(0., 1. - jnp.sum(weights))
    runner_up = jnp.max(jnp.where(jnp.arange(len(weights)) == choice, 0., weights))
    # A partial solve must rule out a larger overlap in the omitted subspace.
    margin = 64 * jnp.finfo(weights.dtype).eps
    valid = (jnp.all(roots.converged)
             & (weights[choice] > jnp.maximum(missing, runner_up) + margin))
    if not isinstance(valid, jax.core.Tracer) and not bool(valid):
        raise ArithmeticError("Unresolved X-BSE reference root. Check overlaps or increase nroots.")
    shift = jnp.where(valid, roots.values[choice], jnp.nan)
    return choice, shift, weights[choice], missing, valid


def _tensor_guesses(diagonal, count, reference_index):
    """Keep the reference CSF and low-gap CSFs intact in the initial subspace."""
    size = len(diagonal)
    width = min(size, count + 1)  # include the solver's boundary root
    if reference_index is not None:
        diagonal = diagonal.at[reference_index].set(-jnp.inf)
    indices = jnp.argsort(diagonal)[:width]
    low = jax.nn.one_hot(indices, size, dtype=diagonal.dtype).T
    # A second block provides overlap with symmetry sectors absent in the seeds.
    extra = min(size - width, width)
    if not extra:
        return low
    probes = jax.random.normal(jax.random.PRNGKey(0), (size, extra), dtype=diagonal.dtype)
    return jnp.concatenate((low, probes), axis=1)


@recorded("xbse")
def xbse(source, *, kernel=None, one_electron="qp", solver="dense", nroots=None, tol=1e-9,
         maxiter=100, block_size=8, max_memory=DEFAULT_MAX_MEMORY_MB):
    """Solve the allowed total-spin sectors of a ROGWResult or XBSEModel.

    The dict key is twice the target spin. nroots caps the lowest roots of
    each sector, including the reference. Negative relative energies survive.
    Isolated energies are differentiable on a fixed reference-root branch.
    For a one-electron RO-GW source, one_electron="exact" opts into the
    bare neutral Hamiltonian. The default retains the original QP model.
    """
    if one_electron not in ("qp", "exact"):
        raise ValueError("one_electron must be 'qp' or 'exact'")
    if isinstance(source, ROGWResult):
        kernel = "selective" if kernel is None else kernel
        if one_electron == "exact":
            if (source.ncore, source.nopen) != (0, 1) or source.hcore is None:
                raise ValueError("The exact neutral limit requires one electron and hcore")
        exact = one_electron == "exact"
        model = _assemble(source.hcore if exact else source.response_f0,
                          source.factors, source.screened, source.ncore, source.nopen,
                          kernel, exact_one=exact, mo_eri=source.mo_eri,
                          screened_eri=source.screened_eri)
    elif isinstance(source, XBSEModel) and kernel is None:
        if one_electron != "qp":
            raise ValueError("The neutral Hamiltonian of an XBSEModel is already fixed")
        model = source
    else:
        raise TypeError("Supply an RO-GW result or an XBSEModel with its kernel already fixed")
    if nroots is not None and (type(nroots) is not int or nroots < 1):
        raise ValueError("nroots must be a positive integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    results = {}
    for spin2 in (model.nopen, model.nopen - 2, model.nopen + 2):
        if spin2 < 0:
            continue
        basis = spin_tensor_basis(len(model.f0), model.ncore, model.nopen, spin2)
        if not basis.size:
            continue
        if spin2 == model.nopen:
            reference_index = basis.reference_index
        op = tensor_operator(model, basis, max_memory=max_memory)
        count = basis.size if nroots is None else min(basis.size, nroots)
        config = EigenSolverConfig(method=solver, nroots=count, atol=tol, maxiter=maxiter)
        guesses = (_tensor_guesses(op.diagonal, count, basis.reference_index)
                   if solver == "davidson" else None)
        results[spin2] = solve_hermitian(op, config=config, initial_vectors=guesses,
                                         _batch_size=block_size)
    index, shift, weight, missing, valid = _reference(results[model.nopen], reference_index)
    sectors = {}
    for spin2, roots in results.items():
        energies = jnp.where(roots.converged, roots.values - shift, jnp.nan)
        sectors[spin2] = XSector(require_converged_derivative(energies, valid), roots)
    return XBSEResult(sectors, index, shift, weight, missing, valid)
