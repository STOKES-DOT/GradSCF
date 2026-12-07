"""Offline local inversions sharing one bounded numerical kernel.

The target may be a correlated non-idempotent AO 1-RDM. The regularizer acts
on the observable, metric-whitened AO potential.
"""
from dataclasses import dataclass, replace
from math import isfinite

import jax
import jax.numpy as jnp
import numpy as np

from gradscf._memory import tree_storage_bytes, workspace_bytes
from gradscf.solvers import EigenSolverConfig, solve_hermitian
from gradscf.solvers.eigen.spectral import inverse_sqrt, occupied_projector
from gradscf.solvers.nonlinear import minimize_eager
from .orbital import OrbitalReference
from .response import density_norm2
from .types import _check


@dataclass(frozen=True)
class LocalInverseResult:
    target: object
    reference: object
    density: object
    fock: object
    potential_coefficients: object
    constant: object
    objective: float
    gradient_norm: float
    moment_error: float
    raw_moment_error: float
    density_error: float
    relative_density_error: float
    density_metric: str
    gap: float | None
    projection_rank: int
    iterations: int
    converged: bool
    valid: bool
    optimizer_method: str
    optimizer_evaluations: int
    refinement_evaluations: int

    spectral_converged: bool
    eigen_residual_max: float
    preprojection_symmetry_error: float
    method: str = 'wu_yang'
    temperature: float | None = None
    chemical_potential: tuple[float | None, ...] | None = None
    spin_density_error: tuple[float, ...] | None = None

    @property
    def objective_units(self):
        return 'Hartree' if self.method == 'wu_yang' else 'dimensionless'


def _observable_basis(potential, x, rank_tolerance, resident):
    """Cache the observable local potential directions in an orthogonal frame."""
    n, p = x.shape[0], potential.nparam
    config = EigenSolverConfig(method='dense', nroots=p)
    if p > config.max_dense:
        raise ValueError('Local potential-space rank analysis exceeds the bounded dense solver')
    scalar = replace(potential, layout='rks')
    panels = jax.jit(lambda: jax.lax.map(scalar.matrix, jnp.eye(p, dtype=x.dtype)))()
    white = x@panels@x
    white = .5*(white+white.swapaxes(-1,-2))
    centers = jnp.trace(white, axis1=-2, axis2=-1)/n
    centered = white-centers[:, None, None]*jnp.eye(n)
    scales = jnp.linalg.norm(centered.reshape(p, -1), axis=1)
    visible = scales > rank_tolerance*jnp.linalg.norm(white.reshape(p, -1), axis=1)
    scales = jnp.where(visible, scales, 1.)
    normalized = jnp.where(visible[:, None, None], centered/scales[:, None, None], 0.)
    gram = jnp.einsum('pij,qij->pq', normalized, normalized)
    factor = solve_hermitian(gram, config=config, max_memory=potential.max_memory,
                             reserved_bytes=resident+tree_storage_bytes(panels, centered))
    values, vectors = factor.raw_values[:p], factor.raw_vectors[:, :p]
    active = np.asarray(values > rank_tolerance*jnp.maximum(jnp.max(values), 1.))
    if not active.any():
        raise ValueError('The potential basis contains no observable direction after gauge reduction')
    transform = vectors[:, active]/(scales[:, None]*jnp.sqrt(values[active])[None, :])
    observed = jnp.einsum('pr,pij->rij', transform, centered)
    return centers, centered, transform, observed


def invert(target, potential, base_fock, *, initial=None, regularization=1e-8,
           tolerance=1e-5, gradient_tolerance=1e-8, maxiter=300,
           rank_tolerance=1e-10, gap_tolerance=1e-7, density_metric='absolute_l2',
           objective_kind='wu_yang', temperature=None, weight_exponents=(0.,)):
    """Prepare a fixed orbital reference; do not differentiate through inversion.

    tolerance bounds normalized potential moments and the explicitly selected
    density norm: absolute_l2 (default, bohr^-3/2) or relative_l2 (dimensionless).
    Both raw density norms remain reported. maxiter/gradient_tolerance control
    host optimization. A failed inverse returns diagnostics with reference=None.
    A bounded dense AO potential cache is prepared once, avoiding a grid pass on
    every optimizer evaluation; the provider's memory budget includes it.

    base_fock must be kinetic plus a fixed LOCAL operator; a frozen HF Fock
    retains nonlocal exchange and is not this local KS problem.

    Wu-Yang minimizes minus its potential functional. density_match minimizes
    half the relative squared grid-density error. The iUKS entry point uses
    finite-temperature states and a continuation of density weights.
    Each objective adds the declared
    quadratic observable-operator regularizer. A fixed target kinetic-energy offset is
    omitted; objective is therefore NOT the reference kinetic energy T_s.
    """
    if any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(
            (target, potential, base_fock, initial, regularization, temperature))):
        raise NotImplementedError('Local inversion is offline; inverse-map AD/JIT is unsupported')
    if objective_kind not in ('wu_yang', 'density_match', 'iuks'):
        raise ValueError('Choose a declared local inverse objective')
    thermal = objective_kind == 'iuks'
    if thermal:
        if target.layout != 'uks':
            raise ValueError('iUKS requires a collinear UKS target')
        if temperature is None or not isfinite(temperature) or temperature <= 0:
            raise ValueError('iUKS temperature (kBT in Hartree) must be finite and positive')
    elif temperature is not None:
        raise ValueError('temperature is only supported by the iUKS entry point')
    if density_metric not in ('absolute_l2', 'relative_l2'):
        raise ValueError('density_metric must be absolute_l2 or relative_l2')
    if target.layout not in ('rks', 'uks'):
        raise NotImplementedError('Wu-Yang currently supports real RKS/UKS; spinor inverse GKS is separate')
    if potential.layout != target.layout or potential.overlap.shape != target.overlap.shape:
        raise ValueError('Target and potential AO/spin layouts differ')
    _check(jnp.allclose(target.overlap, potential.overlap, atol=1e-12, rtol=1e-12),
           'Target and potential overlap matrices differ')
    if not isfinite(regularization) or regularization < 0 or any(
            not isfinite(v) or v <= 0 for v in (tolerance, gradient_tolerance, gap_tolerance)):
        raise ValueError('Supply finite nonnegative regularization and positive tolerances')
    if not 0 < rank_tolerance < 1:
        raise ValueError('rank_tolerance must lie between0 and1')
    s, base = target.overlap, jnp.asarray(base_fock)
    if base.shape != target.density.shape or jnp.iscomplexobj(base):
        raise ValueError('base_fock must be real and match the target density shape')
    symmetry_tolerance = 1e-12+128*jnp.finfo(base.dtype).eps*jnp.maximum(1., jnp.linalg.norm(base))
    _check(jnp.all(jnp.isfinite(base)) & (jnp.max(jnp.abs(base-base.swapaxes(-1, -2))) <= symmetry_tolerance),
           'base_fock must be finite and symmetric')
    _check(jnp.min(jnp.linalg.eigvalsh(s)) > 1e-12, 'Overlap must be positive definite without clipping')
    n, p = s.shape[0], potential.nparam
    counts = (target.nelec//2,) if target.layout == 'rks' else target.nelec
    if sum(counts) <= 0 or any(number > n for number in counts):
        raise ValueError('Local inversion requires a positive electron count within the orbital space')
    active = np.flatnonzero((np.asarray(counts) > 0) & (np.asarray(counts) < n))
    nspin, nactive = len(counts), len(active)
    degeneracy = 2 if target.layout == 'rks' else 1
    resident = tree_storage_bytes(target, potential, base)
    workspace_bytes(potential.max_memory, resident_bytes=resident+
                    (16*n*n+(8*p*n*n+12*p*p if nactive else 0))*s.dtype.itemsize)
    x = inverse_sqrt(s, 1e-12)
    root = s@x
    centers = jnp.zeros(p, dtype=s.dtype)
    transform = jnp.zeros((p, 0), dtype=s.dtype)
    observed = jnp.zeros((0, n, n), dtype=s.dtype)
    if nactive:
        centers, centered, transform, observed = _observable_basis(
            potential, x, rank_tolerance, resident)
    rank = observed.shape[0]
    point = jnp.zeros(nactive*rank, dtype=s.dtype)
    if initial is not None:
        supplied = jnp.asarray(initial)
        if (supplied.size != nspin*p or jnp.iscomplexobj(supplied)
                or not bool(jnp.all(jnp.isfinite(supplied)))):
            raise ValueError('Initial coefficients must be real, finite and match the potential shape')
        if nactive:
            point = jnp.einsum('sp,pij,rij->sr', supplied.reshape(nspin, p)[active],
                               centered, observed).reshape(-1)
    if nactive:
        del centered
    qtarget = root@(target.density if target.layout == 'uks' else target.density[None])@root
    bbase = x@(base if target.layout == 'uks' else base[None])@x
    bbase = .5*(bbase+bbase.swapaxes(-1,-2))

    density_loss = None
    if objective_kind != 'wu_yang':
        from .density_matching import grid_density_loss
        density_loss, diagnostics = grid_density_loss(potential.grid, x, qtarget, rank=nactive*rank,
            max_memory=potential.max_memory,
            resident_bytes=resident+tree_storage_bytes(centers, transform, observed),
            weight_exponents=weight_exponents)
    if thermal:
        from gradscf.pbc.occupations import fermi_density, fermi_occupations
        spin_counts = jnp.asarray(counts)
        kweight = jnp.ones(1, dtype=s.dtype)
        identity = jnp.eye(n, dtype=s.dtype)[None]

    def objective(vector, stage):
        angles = vector.reshape(nactive, rank)
        focks = bbase.at[active].add(jnp.einsum('sr,rij->sij', angles, observed))
        if thermal:
            states, _ = fermi_density(focks[:, None], identity, spin_counts, temperature, kweight)
            states = states[:, 0]
        else:
            states = jnp.stack([degeneracy*occupied_projector(focks[c], count)
                                for c, count in enumerate(counts)])
        physical = (density_loss(states, stage) if density_loss is not None else
                    -jnp.sum(focks*(states-qtarget).swapaxes(-1, -2)))
        return physical+.5*regularization*jnp.sum(angles**2)

    last_stage = len(weight_exponents)-1
    iterations = evaluations = refinements = 0
    optimizer_method = 'none'
    if nactive:
        value_grad = jax.jit(jax.value_and_grad(objective))
        # The Fermi matrix has a first-order response at repeated eigenvalues.
        # Only the isolated-projector paths use higher AD for refinement.
        hessian = (jax.jit(jax.hessian(lambda v: objective(v, 0)))
                   if not thermal and nactive*rank <= 256 else None)
        for stage in range(last_stage+1):
            optimized = minimize_eager(lambda v: value_grad(v, stage), point, maxiter=maxiter,
                                       gradient_tolerance=gradient_tolerance, hessian=hessian,
                                       gradient_only=thermal)
            point = jnp.asarray(optimized.x)
            iterations += int(optimized.nit)
            evaluations += int(optimized.nfev)
            refinements += int(optimized.get('refinement_evaluations', 0))
        optimizer_method = optimized.method
        value, gradient = value_grad(point, last_stage)
        gradnorm = float(jnp.max(jnp.abs(gradient)))
    else:
        value, gradnorm = objective(point, last_stage), 0.
    coefficients = jnp.zeros((nspin, p), dtype=s.dtype).at[active].set(
        point.reshape(nactive, rank)@transform.T)
    constants = -coefficients@centers
    coefficients = coefficients[0] if target.layout == 'rks' else coefficients
    constants = constants[0] if target.layout == 'rks' else constants
    fock = base+potential.matrix(coefficients, constant=constants) if nactive else base
    raw_blocks = fock if target.layout == 'uks' else fock[None]
    normal_blocks = x@raw_blocks@x
    symmetry_error = float(jnp.max(jnp.linalg.norm(
        normal_blocks-normal_blocks.swapaxes(-1,-2), axis=(-2,-1))))
    # These are analytically Hermitian local operators. Remove assembly and
    # frame-transform roundoff before the shared solver's strict structure audit.
    fock = .5*(fock+fock.swapaxes(-1,-2))
    normal_blocks = .5*(normal_blocks+normal_blocks.swapaxes(-1,-2))
    spectral = [solve_hermitian(f,
        config=EigenSolverConfig(method='dense', nroots=n), max_memory=potential.max_memory,
        reserved_bytes=resident+tree_storage_bytes(centers, transform, observed)) for f in normal_blocks]
    orbitals = jnp.stack([x@r.raw_vectors[:, :n] for r in spectral])
    energies = jnp.stack([r.raw_values[:n] for r in spectral])
    chemical_potential = None
    if thermal:
        occupation = fermi_occupations(energies[:, None], spin_counts, temperature, kweight)
        occupations = occupation.occupations[:, 0]
        if not bool(occupation.converged):
            raise RuntimeError('iUKS failed to certify the final spin occupation equations')
        chemical_potential = tuple(float(mu) if isfinite(mu) else None
                                   for mu in occupation.chemical_potential)
    else:
        occupations = jnp.stack([degeneracy*(jnp.arange(n) < number) for number in counts])
    gap = min((float(energies[c, counts[c]]-energies[c, counts[c]-1]) for c in active),
              default=None)
    if target.layout == 'rks':
        orbitals, energies, occupations = orbitals[0], energies[0], occupations[0]
    candidate = OrbitalReference(target, orbitals, occupations, energies, method=objective_kind)
    difference = candidate.density-target.density
    moments = potential.moments(difference).reshape(nspin, p)
    raw_moment_error = float(jnp.max(jnp.abs(moments)))
    # Report the residual in the same unit-operator-norm coordinates as the
    # optimizer; raw moments alone change under a harmless PBS rescaling.
    moment_error = float(jnp.linalg.norm(moments@transform))
    spin_density_error = None
    if density_loss is not None:
        candidate_blocks = candidate.density if target.layout == 'uks' else candidate.density[None]
        spin_squared, target_squared = diagnostics(root@candidate_blocks@root)
        density_error = float(jnp.sqrt(jnp.sum(spin_squared)))
        reference_norm = float(jnp.sqrt(target_squared))
        spin_density_error = tuple(map(float, jnp.sqrt(spin_squared)))
    else:
        density_error = float(jnp.sqrt(density_norm2(candidate, jnp.zeros_like(difference), potential.grid)[1]))
        reference_norm = float(jnp.sqrt(density_norm2(candidate, -candidate.density, potential.grid)[0]))
    if not isfinite(reference_norm) or reference_norm <= 0:
        raise ValueError('Target grid density must have a finite nonzero L2 norm')
    relative_error = density_error/reference_norm
    accepted_density = relative_error if density_metric == 'relative_l2' else density_error
    converged = bool(gradnorm <= gradient_tolerance and isfinite(value))
    moment_resolved = moment_error <= tolerance if objective_kind == 'wu_yang' else True
    spectral_converged = all(bool(jnp.all(r.converged)) for r in spectral)
    residual_max = max(float(jnp.max(r.residual_norms)) for r in spectral)
    gap_resolved = thermal or gap is None or gap > gap_tolerance
    valid = bool(converged and gap_resolved and moment_resolved
                 and accepted_density <= tolerance and spectral_converged)
    return LocalInverseResult(
        target=target, reference=candidate if valid else None, density=candidate.density,
        fock=fock, potential_coefficients=coefficients, constant=constants,
        objective=float(value), gradient_norm=gradnorm, moment_error=moment_error,
        raw_moment_error=raw_moment_error, density_error=density_error,
        relative_density_error=relative_error, density_metric=density_metric,
        gap=gap, projection_rank=rank, iterations=iterations, converged=converged,
        valid=valid, optimizer_method=optimizer_method, optimizer_evaluations=evaluations,
        refinement_evaluations=refinements,
        spectral_converged=spectral_converged, eigen_residual_max=residual_max,
        preprojection_symmetry_error=symmetry_error, method=objective_kind,
        temperature=temperature, chemical_potential=chemical_potential,
        spin_density_error=spin_density_error)
