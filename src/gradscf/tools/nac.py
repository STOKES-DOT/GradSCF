"""Real, lab-frame derivative couplings from moving matrix-free operators.

State 0 is the reference. Excitations are 1-based, with unit positive metric
norm. CIS gives wavefunction couplings, TDA a singles model, and full RPA
a response-mode connection (not a quadratic-response electronic NAC).
"""
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..solvers import EigenSolverConfig, LinearSolverConfig, solve_hermitian, solve_rpa
from ..solvers.operators import as_operator
from ..solvers.eigen.structured_rpa import _attach_response, _metric as rpa_metric, _response_batch_limit
from ..solvers.eigen.response import attach_spectral_response


__all__ = ["Operators", "OrbitalBasis", "Problem", "Spectrum", "Coupling", "Couplings", "Subspace",
           "prepare", "solve", "orbital_transport", "coupling", "couplings",
           "directional", "subspace", "ProjectorResponse", "projector_jvp"]


@dataclass(frozen=True)
class Operators:
    """Live A/B actions in (i,a) order. Optional h applies H, not eta H.

    transport(columns) returns columns in the anchor frame and the reference
    overlaps, through first order. None denotes a fixed excitation basis.
    """
    a: object
    b: object = None
    transport: Callable | None = None
    valid: object = True
    h: object = None
    # Optional live reference data, available from moving molecular adapters.
    reference_energy: object = None
    orbitals: object = None
    # Numerical continuation only. The overlap is <MO(previous)|MO(current)>.
    seed: object = None
    previous_overlap: object = None

    def apply(self, z):
        if self.b is None:
            return as_operator(self.a).apply(z)
        if self.h is not None:
            return as_operator(self.h).apply(z)
        a, b = as_operator(self.a), as_operator(self.b)
        x, y = jnp.split(z, 2)
        return jnp.concatenate((a.apply(x) + b.apply(y), b.apply(x) + a.apply(y)))


@dataclass(frozen=True)
class OrbitalBasis:
    """AO cross-overlap and orbital windows shared by local and finite transport."""
    cross_overlap: Callable
    nocc: int | tuple[int, int]
    occupied: tuple | None = None
    virtual: tuple | None = None
    singlet: bool | None = True

    def overlap(self, left, bra, right, ket):
        return bra.swapaxes(-1, -2) @ self.cross_overlap(left, right) @ ket

    def transport(self, left, bra, right, ket):
        m = self.overlap(left, bra, right, ket)
        return orbital_transport(m, nocc=self.nocc, occupied=self.occupied,
                                 virtual=self.virtual, singlet=self.singlet)


@dataclass(frozen=True)
class Problem:
    """Local map from coordinates (bohr) to Operators. See NAC.md for conventions.

    first_order=False requests live isolated eigenframes for nested AD.
    This requires a differentiable builder including both sides of any
    parameter-dependent frame alignment.
    """
    coordinates: object
    build: Callable
    kind: str = "tda"
    ground: bool = False
    first_order: bool = True
    basis: OrbitalBasis | None = None
    build_seeded: Callable | None = None

    def __post_init__(self):
        if self.kind not in ("cis", "tda", "rpa"):
            raise ValueError("kind must be cis, tda or rpa")
        if self.kind == "rpa" and self.ground:
            raise ValueError("Ground-state coupling needs a separate full RPA model")


class Spectrum(NamedTuple):
    energies: object
    vectors: object
    residual_norms: object
    valid: object
    guard: object
    guard_residual: object


class Coupling(NamedTuple):
    vector: object
    weighted: object
    energy_gap: object
    valid: object


class Couplings(NamedTuple):
    vectors: object
    weighted: object
    energy_gap: object
    valid: object


class Subspace(NamedTuple):
    projected_derivative: object
    external_gap: object
    frame: object
    valid: object


class ProjectorResponse(NamedTuple):
    projection: object
    tangent: object
    external_gap: object
    valid: object


def prepare(source, *, forward="reference", integral_cache="none"):
    """Bind the physical model of a molecular CIS, TD or BSE calculation.

    The default uses a local SCF anchor. For CIS and TD sources,
    forward="scf" reconverges SCF at each input geometry.
    """
    if integral_cache != "none" and forward != "scf":
        raise ValueError("The integral cache requires a moving SCF reference")
    if isinstance(source, Problem):
        if forward != "reference":
            raise ValueError("An existing Problem owns its forward settings")
        return source
    from .. import bse, ci, tdscf
    if isinstance(source, bse.BSE):
        if forward != "reference":
            raise ValueError("Use MolecularGW and BSEConfig for a moving GW problem")
        from gradscf_tools.gw_response import bse_nac_problem
        return bse_nac_problem(source)
    cis = type(source) in (ci.CIS, ci.UCIS)
    options = None
    if cis:
        if source.frozen is not None or getattr(source, "singlet", None) is False:
            raise NotImplementedError("CIS couplings require all orbitals and singlet or UHF singles")
    elif isinstance(source, (tdscf.TDA, tdscf.TDDFT)):
        if source.response_kernel_options is not None:
            options = source._response_options()
        if (source.xc_functional is not None or source.xc_params is not None
                or (options is not None and not options.minimal)):
            raise NotImplementedError("A custom TD kernel must supply its own moving Problem")
    else:
        raise TypeError("Expected a NAC Problem, CIS, UCIS, TDA, TDDFT or BSE")
    from gradscf_tools.tddft_response import nac_problem
    problem = nac_problem(source.mf, tda=not isinstance(source, tdscf.TDDFT),
                          response_kernel_options=options,
                          max_memory=source.max_memory, forward=forward, integral_cache=integral_cache)
    if cis and problem.kind != "cis":
        raise ValueError("CIS requires an HF reference")
    return problem


def orbital_transport(mo_overlap, *, nocc, occupied=None, virtual=None, singlet=True):
    """Real first-order electron/hole transport from <MO(left)|MO(right)>.

    At coincidence, dM_ij = -dM_ji. Thus M_oo X M_vv.T includes the hole
    minus sign. This local product is not a finite-displacement Slater overlap.
    Collinear blocks are stacked alpha then beta without spin multiplicities.
    """
    spin = isinstance(nocc, tuple)
    matrices = jnp.asarray(mo_overlap)
    if (matrices.ndim != (3 if spin else 2) or matrices.shape[-2] != matrices.shape[-1]
            or (spin and (len(nocc) != 2 or matrices.shape[0] != 2))
            or jnp.iscomplexobj(matrices)):
        raise ValueError("Expected real square MO overlaps per spin")
    blocks = []
    for s, count in enumerate(nocc if spin else (nocc,)):
        m = matrices[s] if spin else matrices
        occ = range(count) if occupied is None else (occupied[s] if spin else occupied)
        vir = range(count, m.shape[0]) if virtual is None else (virtual[s] if spin else virtual)
        if (not 0 <= count <= len(m) or len(set(occ)) != len(occ) or len(set(vir)) != len(vir)
                or any(i not in range(count) for i in occ)
                or any(a not in range(count, len(m)) for a in vir)):
            raise ValueError("Invalid occupied/virtual orbital windows")
        i, a = jnp.asarray(occ, dtype=int), jnp.asarray(vir, dtype=int)
        blocks.append((m[jnp.ix_(i, i)], m[jnp.ix_(a, a)], m[jnp.ix_(i, a)]))

    def transport(z):
        moved, ground = [], jnp.zeros(z.shape[1], dtype=z.dtype)
        offset = 0
        for oo, vv, ov in blocks:
            x = z[offset:offset+ov.size].reshape(*ov.shape, z.shape[1])
            # Two successive contractions, never a transition-space square.
            y = jnp.einsum('ij,jbk->ibk', oo, x)
            y = jnp.einsum('ab,ibk->iak', vv, y)
            moved.append(y.reshape(ov.size, z.shape[1]))
            ground += jnp.einsum('ia,iak->k', ov, x)
            offset += ov.size
        if offset != z.shape[0]:
            raise ValueError("Amplitude block does not match the orbital windows")
        return jnp.concatenate(moved), ground if spin else ground * (2.**.5 if singlet else 0.)
    return transport


def _metric(z, full):
    return rpa_metric(z) if full else z


def _solve(ops, nroots, solver, full, live, *, initial_vectors=None, initial_search=None):
    cfg = solver or EigenSolverConfig()
    if cfg.value_min is not None:
        raise ValueError("NAC state labels count from the lowest root")
    if full != (ops.b is not None) or (not full and ops.h is not None):
        raise ValueError("A/B blocks must agree with the problem kind")
    n = ops.a.shape[0]
    if not 1 <= nroots <= n:
        raise ValueError("Number of states exceeds the excitation space")
    mode = "implicit_eigenvector" if live else "eigenvalue_only"
    # RPAResult does not expose its internal guard. Request one more positive
    # root for the external gap, even when the cluster itself is degenerate.
    k = min(nroots+int(full), n)
    cfg = replace(cfg, nroots=k, gradient_mode=mode)
    if full:
        out = solve_rpa(ops.a, ops.b, config=cfg, h_operator=ops.h,
                        initial_vectors=initial_vectors, initial_search=initial_search)
        z = jnp.concatenate((out.x, out.y))[:, :nroots]
        e, residual = out.values, out.residual_norms
    else:
        if initial_vectors is not None and initial_search is None:
            from ..solvers.eigen.primal import davidson_start
            initial_vectors = davidson_start(as_operator(ops.a).diagonal, cfg, initial_vectors)
        out = solve_hermitian(ops.a, config=cfg, initial_vectors=initial_vectors,
                              initial_search=initial_search)
        z = out.vectors
        e, residual = out.raw_values, out.raw_residual_norms
    omega = out.values[:nroots]
    gram = z.T @ _metric(z, full)
    valid = (jnp.all(ops.valid) & jnp.all(out.converged) & jnp.all(residual <= cfg.atol)
             & jnp.all(jnp.isfinite(e)) & jnp.all(e > 0)
             & jnp.allclose(gram, jnp.eye(nroots), atol=1e-7, rtol=1e-7))
    if live:
        valid &= jnp.all(out.response_valid)
    guard, err = (e[nroots], residual[nroots]) if nroots < n else (jnp.inf, 0.)
    roots = Spectrum(omega, z, residual[:nroots], valid, jnp.asarray(guard), jnp.asarray(err))
    return roots, out.search


def solve(problem, *, nroots, solver=None):
    """Return the normalized reference frame and its convergence diagnostics."""
    problem = prepare(problem)
    roots, _ = _solve(problem.build(problem.coordinates), nroots, solver,
                      problem.kind == "rpa", not problem.first_order)
    return roots


def _selection(states, problem, gap_tol):
    ids = tuple(states)
    if (not ids or any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in ids)
            or len(set(ids)) != len(ids) or max(ids) == 0):
        raise ValueError("Use distinct nonnegative state labels with at least one excitation")
    if 0 in ids and not problem.ground:
        raise ValueError("This model does not define ground-to-excited coupling")
    if not isfinite(gap_tol) or gap_tol <= 0:
        raise ValueError("gap_tol must be finite and positive")
    return ids


def _transport(ops, z, full):
    if ops.transport is None:
        return z, None
    n = ops.a.shape[0]
    moved, ground = ops.transport(z[:n])
    if full:
        moved = jnp.concatenate((moved, ops.transport(z[n:])[0]))
    return moved, ground


def _project(ops, roots, states, full, *, diagonal=False):
    """Small projected H plus the gap times the moving-basis overlap.

    The derivative holds the frame and energies fixed. Multiplying the
    overlap by E_j-E_i incorporates the connection once, without dH/dR
    tensors. Only requested columns enter the differentiated action.
    """
    excited = [i-1 for i in states if i]
    cols = jnp.asarray(excited)
    z = roots.vectors[:, cols]
    e = roots.energies[cols]
    # For 0 -> I the coefficient derivative vanishes. Only the occupied-
    # virtual orbital overlap contributes. Diagonal block entries are unused.
    projected = (jnp.zeros((1, 1), dtype=z.dtype) if not diagonal and len(excited) == 1 and 0 in states
                 else z.T @ ops.apply(z))
    valid = jnp.all(ops.valid)
    if ops.transport is not None:
        moved, ground = _transport(ops, z, full)
        valid &= jnp.allclose(moved, z, atol=1e-7, rtol=1e-7)
        connection = z.T @ _metric(moved, full)
        projected += (e[None, :]-e[:, None])*connection
    if 0 in states:
        if ops.transport is None:
            raise ValueError("Ground-to-excited coupling requires orbital transport")
        valid &= jnp.all(jnp.abs(ground) < 1e-7)
        projected = jnp.pad(projected, ((1, 0), (1, 0)))
        projected = projected.at[0, 1:].set(e*ground).at[1:, 0].set(e*ground)
        positions = jnp.asarray([0 if i == 0 else 1+excited.index(i-1) for i in states])
        projected = projected[jnp.ix_(positions, positions)]
    return projected, valid


@jax.custom_jvp
def _first_order(value):
    return value


@_first_order.defjvp
def _reject_nested(primals, tangents):
    raise NotImplementedError("Nested NAC derivatives require a live frame (first_order=False)")


def _pull_rows(pullback, y, batch_size):
    """Contract distinct entries against one shared electronic linearization."""
    def one(index):
        return pullback(jax.nn.one_hot(index, y.size, dtype=y.dtype))[0]
    if y.size == 1:
        return one(0)[None]
    return jax.lax.map(one, jnp.arange(y.size), batch_size=batch_size)


def _symmetric(size, rows, cols, values):
    result = jnp.zeros((size, size) + values.shape[1:], dtype=values.dtype)
    return result.at[rows, cols].set(values).at[cols, rows].set(values)


def _derivative(problem, states, solver, direction, diagonal, batch_size):
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    coords = jnp.asarray(problem.coordinates)
    full = problem.kind == "rpa"
    nroots = max(states)
    live = not problem.first_order and not diagonal
    anchor = solve(problem, nroots=nroots, solver=solver) if live else None
    rows, cols = np.triu_indices(len(states), k=0 if diagonal else 1)

    def elements(r):
        ops = problem.build(r)
        frame = anchor
        if frame is None:
            frame, _ = _solve(ops, nroots, solver, full, False)
            frame = jax.tree.map(jax.lax.stop_gradient, frame)
        h, valid = _project(ops, frame, states, full, diagonal=diagonal)
        return h[rows, cols], (frame, valid)

    if direction is not None:
        v = jnp.asarray(direction, dtype=coords.dtype)
        if v.shape != coords.shape:
            raise ValueError("direction must match coordinates")
        _, values, (frame, valid) = jax.jvp(elements, (coords,), (v,), has_aux=True)
    else:
        y, pullback, (frame, valid) = jax.vjp(elements, coords, has_aux=True)
        values = _pull_rows(pullback, y, batch_size)
    if not live:
        values = _first_order(values)
    return _symmetric(len(states), rows, cols, values), frame, valid & frame.valid


def _separation(frame, states, cluster, gap_tol):
    # Include the ground state and upper guard. No clipping of an inverse gap.
    energies = jnp.concatenate((jnp.zeros(1), frame.energies, frame.guard[None]))
    errors = jnp.concatenate((jnp.zeros(1), frame.residual_norms, frame.guard_residual[None]))
    ids = jnp.asarray(states)
    distance = jnp.abs(energies[ids, None]-energies[None, :])
    inside = jnp.arange(energies.size)[None, :] == ids[:, None]
    if cluster:
        inside = jnp.any(inside, axis=0, keepdims=True)
    distances = jnp.where(inside, jnp.inf, distance)
    isolated = jnp.all(distances > gap_tol+errors[ids, None]+errors[None, :], axis=1)
    return energies[ids], isolated, jnp.min(distances)


def couplings(problem, *, states, solver=None, gap_tol=1e-8, direction=None, batch_size=None):
    """Pairwise derivatives in the given order, with axes (state,state,*coords).

    A direction contracts the coordinate axes in a single JVP. By default
    one VJP linearization is reused across distinct upper-triangle pairs.
    Unresolved labels give NaNs and false validity. Diagonal entries are
    zero in the real normalized gauge for isolated states.
    """
    problem = prepare(problem)
    states = _selection(states, problem, gap_tol)
    if len(states) < 2:
        raise ValueError("Need at least two states")
    weighted, frame, ok = _derivative(problem, states, solver, direction, False, batch_size)
    e, isolated, _ = _separation(frame, states, False, gap_tol)
    gaps = e[None, :] - e[:, None]
    finite = jnp.all(jnp.isfinite(weighted), axis=tuple(range(2, weighted.ndim)))
    valid = ok & isolated[:, None] & isolated[None, :] & finite
    divide = valid & ~jnp.eye(len(states), dtype=bool)
    scale = jnp.where(divide, gaps, 1.).reshape(gaps.shape+(1,)*(weighted.ndim-2))
    weighted = jnp.where(valid.reshape(scale.shape), weighted, jnp.nan)
    return Couplings(weighted/scale, weighted, gaps, valid)


def coupling(problem, *, states, **options):
    """One oriented pair, <state_i|d state_j>, and its gap-weighted value."""
    states = tuple(states)
    if len(states) != 2:
        raise ValueError("Specify exactly two states")
    return Coupling(*(x[0, 1] for x in couplings(problem, states=states, **options)))


def directional(problem, *, states, direction, **options):
    """One pair contracted with e.g. a velocity in bohr per atomic time."""
    return coupling(problem, states=states, direction=direction, **options).vector


def subspace(problem, *, states, solver=None, gap_tol=1e-8, direction=None, batch_size=None):
    """Projected covariant operator derivative for an externally isolated block.

    Includes diagonal excitation gradients. No derivative of an individual
    vector inside the cluster is assigned. Results rotate with the frame.
    """
    problem = prepare(problem)
    states = _selection(states, problem, gap_tol)
    if 0 in states or not problem.first_order:
        raise ValueError("Subspace derivatives require first-order excitation blocks")
    matrix, frame, ok = _derivative(problem, states, solver, direction, True, batch_size)
    _, isolated, gap = _separation(frame, states, True, gap_tol)
    valid = ok & jnp.all(isolated) & jnp.all(jnp.isfinite(matrix))
    return Subspace(jnp.where(valid, matrix, jnp.nan), gap,
                    frame.vectors[:, jnp.asarray(states)-1], valid)


def projector_jvp(problem, *, states, probes, direction, solver=None, linear=None, gap_tol=1e-8):
    """Apply the embedded cluster projector and its directional derivative.

    Probes are fixed vectors or block columns in the reference transition
    space. For full RPA P=U U.T eta. Only coupling to the complement is
    solved for, with no full projector or internal energy denominators.
    """
    problem = prepare(problem)
    states = _selection(states, problem, gap_tol)
    if 0 in states:
        raise ValueError("Projectors act in the excitation space")
    cfg = solver or EigenSolverConfig()
    linear = linear or LinearSolverConfig(rtol=cfg.adjoint_tol, maxiter=cfg.adjoint_maxiter)
    full = problem.kind == "rpa"
    idx = jnp.asarray(states)-1
    probes = jnp.asarray(probes)
    coords = jnp.asarray(problem.coordinates)
    v = jnp.asarray(direction, dtype=coords.dtype)
    if coords.shape != v.shape:
        raise ValueError("direction must match coordinates")

    def projection(r):
        ops = problem.build(r)
        roots, search = jax.tree.map(jax.lax.stop_gradient, _solve(ops, max(states), cfg, full, False))
        _, isolated, gap = _separation(roots, states, True, gap_tol)
        ok = roots.valid & jnp.all(isolated)
        u = roots.vectors[:, idx]
        if (probes.ndim not in (1, 2) or probes.shape[0] != u.shape[0]
                or jnp.iscomplexobj(probes)):
            raise ValueError("Expected real probes in the transition space")
        if full:
            diag = as_operator(ops.a).diagonal
            if diag is None:
                diag = jnp.zeros(ops.a.shape[0], dtype=u.dtype)
            outside = [i for i in range(max(states)) if i + 1 not in states]
            recycle = None
            if outside and max(states) <= 8:
                other = jnp.asarray(outside)
                recycle = (roots.energies[other], roots.vectors[:, other])
            frame = _attach_response(ops.apply, roots.energies[idx], u, diag, cfg,
                                     linear, ok, joint=True,
                                     recycle=recycle, search=search,
                                     batch_limit=_response_batch_limit(ops.a, ops.b, ops.h))
        else:
            frame = attach_spectral_response(ops.apply, u, config=linear, valid=ok, search=search)
        y, _ = _transport(ops, frame, full)
        ok &= jnp.allclose(y, u, atol=1e-7, rtol=1e-7)
        return y @ (y.T @ _metric(probes, full)), (gap, ok)

    p, dp, (gap, ok) = jax.jvp(projection, (coords,), (v,), has_aux=True)
    ok &= jnp.all(jnp.isfinite(dp)) & jnp.all(jnp.isfinite(p))
    return ProjectorResponse(jnp.where(ok, p, jnp.nan), _first_order(jnp.where(ok, dp, jnp.nan)),
                             gap, ok)
