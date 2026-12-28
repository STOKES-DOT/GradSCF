"""Moving electronic surfaces for real CIS, TD and static BSE trajectories."""
from dataclasses import dataclass, replace
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ...solvers import EigenSolverConfig
from ...tools import nac


class Surface(NamedTuple):
    """One nuclear point. Energies in Ha, weighted derivatives in Ha/bohr."""
    energies: Array
    gradient: Array | None
    vectors: Array
    orbitals: Array
    valid: Array


class _Guess(NamedTuple):
    electronic: object
    vectors: Array | None
    search: Array | None


class GeometrySeed(NamedTuple):
    """Numerical guesses for the next point of the same molecular model."""
    q: Array
    orbitals: Array
    valid: Array
    seed: _Guess


class _Point(NamedTuple):
    """Step-local response actions. Never carry their closures through a scan."""
    frame: Surface
    seed: _Guess | None
    overlap: Array | None
    pair: Callable
    along: Callable


def _transport_guess(basis, m, seed, valid, rpa):
    """Transport Ritz and search columns together. Recompute all images locally."""
    move = nac.orbital_transport(jax.lax.stop_gradient(m).swapaxes(-1, -2), nocc=basis.nocc,
                                 occupied=basis.occupied, virtual=basis.virtual,
                                 singlet=basis.singlet)
    z = seed.vectors
    if seed.search is not None:
        z = jnp.concatenate((z, seed.search), axis=1)
    moved = jnp.concatenate([move(x)[0] for x in jnp.split(z, 2 if rpa else 1)])
    # A large displacement or a changed orbital window can project most of a
    # column away. Zero rejected guesses so the solver restores its cold slots.
    norm = jnp.linalg.norm(moved, axis=0)
    keep = valid & jnp.all(jnp.isfinite(m)) & jnp.isfinite(norm) & (norm >= .5*jnp.linalg.norm(z, axis=0))
    moved = jnp.where(keep, moved, 0.)
    k = seed.vectors.shape[1]
    return moved[:, :k], moved[:, k:] if seed.search is not None else None


@dataclass(frozen=True)
class MolecularModel:
    """Static electronic problem and state selection for a single SCF branch.

    Coordinates are flattened in atom-major order for propagation. Each call
    recomputes the stationary orbitals, and makes one shared linearization for
    all selected diagonal and off-diagonal derivatives.
    """
    problem: nac.Problem
    states: tuple[int, ...]
    solver: EigenSolverConfig | None
    gap_tol: float
    batch_size: int | None
    warm_start: bool = True
    response: str = "active"

    def __post_init__(self):
        if not isinstance(self.warm_start, bool):
            raise ValueError("warm_start must be a boolean")
        if self.response not in ("active", "full"):
            raise ValueError("response must be 'active' or 'full'")
        if self.batch_size is not None and (type(self.batch_size) is not int or self.batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        if self.problem.basis is None or self.problem.basis.nocc is None:
            raise ValueError("Moving surfaces need an orbital basis and occupations")

    @property
    def coordinates(self):
        return self.problem.coordinates

    def _geometry(self, q):
        q = jnp.asarray(q)
        if q.shape != (self.coordinates.size,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError("Expected real flattened nuclear coordinates in bohr")
        return q.astype(self.coordinates.dtype).reshape(self.coordinates.shape)

    def evaluate(self, q):
        """Return total surfaces and the symmetric matrix of weighted derivatives.

        Diagonal entries are energy gradients. Off-diagonals are
        (E_j-E_i) <i|d j> in the moving Ritz frame. At unresolved endpoints,
        individual states are undefined and the trajectory must stop.
        """
        return self._point(q, full=True).frame

    def evaluate_step(self, q, previous: GeometrySeed | None = None) -> tuple[Surface, GeometrySeed | None]:
        """Return (surface, seed) for a geometry scan or optimization in bohr.

        Pass the seed only to the next evaluation of this same model. Use
        None for a fresh start. The seed carries no response tape or old
        Davidson products. Set solver.recycle_size to retain search columns
        in addition to the Ritz amplitudes. warm_start=False returns no seed.
        """
        point = self._point(q, previous if self.warm_start else None, full=True)
        frame = point.frame
        if point.seed is None:
            return frame, None
        state = GeometrySeed(self._geometry(q).ravel(), frame.orbitals, frame.valid, point.seed)
        return frame, jax.tree.map(jax.lax.stop_gradient, state)

    def _point(self, q, previous=None, *, full=False):
        """Build a single electronic tape and expose individual rows or a JVP."""
        coords = self._geometry(q)
        problem, states = self.problem, self.states
        rpa = problem.kind == "rpa"
        k = len(states)
        rows, cols = np.triu_indices(k)
        solver = self.solver or EigenSolverConfig()
        recycle = self.warm_start and solver.method != "dense"
        if not recycle and solver.recycle_size:
            solver = replace(solver, recycle_size=0)
        old = previous is not None and self.warm_start
        track = previous is not None and not isinstance(previous, GeometrySeed)

        def elements(r):
            if old and problem.build_seeded is not None:
                ops = problem.build_seeded(r, previous.seed.electronic)
            else:
                ops = problem.build(r)
            if ops.orbitals is None or ops.reference_energy is None or jnp.ndim(ops.reference_energy):
                raise ValueError("Moving surfaces need orbitals and a scalar reference energy")
            # One finite MO overlap serves trial-vector transport and state tracking.
            # Keep it separate from the local, differentiated basis connection.
            m = guess = search = None
            if track or (old and recycle):
                prior = previous.frame if track else previous
                m = ops.previous_overlap
                if m is None:
                    m = problem.basis.overlap(self._geometry(previous.q), prior.orbitals,
                                              jax.lax.stop_gradient(r), jax.lax.stop_gradient(ops.orbitals))
                if recycle:
                    guess, search = _transport_guess(problem.basis, m, previous.seed, prior.valid, rpa)
            options = {} if search is None else dict(initial_search=search)
            roots, space = nac._solve(ops, max(states), solver, rpa, False, initial_vectors=guess, **options)
            roots = jax.tree.map(jax.lax.stop_gradient, roots)
            h, valid = nac._project(ops, roots, states, rpa, diagonal=True)
            h += ops.reference_energy*jnp.eye(k, dtype=h.dtype)
            seed = None
            if self.warm_start:
                columns = None if space is None else jnp.where(space.active, space.vectors, 0.)
                seed = _Guess(ops.seed, roots.vectors if recycle else None, columns)
            return h[rows, cols], (roots, valid, ops.reference_energy, ops.orbitals, seed, m)

        y, push, aux = jax.linearize(elements, coords, has_aux=True)
        roots, ok, e0, c, seed, m = aux
        pull = jax.linear_transpose(push, coords)
        e, isolated, _ = nac._separation(roots, states, False, self.gap_tol)
        e = e0 + e
        ok &= roots.valid & jnp.all(isolated) & jnp.all(jnp.isfinite(e))
        ground = states[0] == 0
        z = roots.vectors[:, jnp.asarray(states[int(ground):])-1]
        if ground:
            z = jnp.pad(z, ((1, 0), (1, 0))).at[0, 0].set(1.)
        g = None
        if full or self.response == "full":
            values = nac._first_order(nac._pull_rows(pull, y, self.batch_size))
            ok &= jnp.all(jnp.isfinite(values))
            g = nac._symmetric(k, rows, cols, values.reshape(y.size, -1))
            g = jnp.where(ok, g, jnp.nan)
        frame = Surface(e, g, z, c, ok)
        overlap = self._overlap(m, previous.frame, frame) if track else None

        def pair(i, j):
            if g is not None:
                return g[i, j]
            # Packed upper triangle in row-major order, including the diagonal.
            a, b = jnp.minimum(i, j), jnp.maximum(i, j)
            index = a*k - a*(a+1)//2 + b
            return pull(jax.nn.one_hot(index, y.size, dtype=y.dtype))[0].ravel()

        def along(v):
            if g is not None:
                return g @ v
            return nac._symmetric(k, rows, cols, push(v.reshape(coords.shape)))

        return _Point(frame, seed, overlap, pair, along)

    def overlap(self, q0, left, q1, right):
        """Signed left/right overlaps, without permutation or sign fixing."""
        m = self.problem.basis.overlap(self._geometry(q0), left.orbitals,
                                       self._geometry(q1), right.orbitals)
        return self._overlap(m, left, right)

    def _overlap(self, m, left, right):
        from ..tracking import excitation_overlap
        basis = self.problem.basis
        raw = excitation_overlap(m, left.vectors, right.vectors, nocc=basis.nocc,
                                 occupied=basis.occupied, virtual=basis.virtual,
                                 singlet=basis.singlet, full=self.problem.kind == "rpa",
                                 ground=self.states[0] == 0)
        return jnp.where(left.valid & right.valid, raw, jnp.nan)


def molecular(source, *, states, solver=None, gap_tol=1.e-8, batch_size=None,
              config=None, occupied=None, virtual=None, warm_start=True, response="active",
              reuse_screening=None, integral_cache="none"):
    """Bind a converged CIS, TD or molecular GW source to a moving geometry.

    State 0 denotes the SCF reference, allowed for singles. Positive labels
    select energy-ordered excitations. A static BSE uses a moving MolecularGW
    with an explicit BSEConfig. E_SCF + Omega is a model potential there.
    Choose a smooth QP solution branch and check continuity independently.
    Full RPA yields mode connections. All molecular responses are first order.

    Trajectories reuse numerical guesses unless warm_start=False. The default
    response="active" contracts only the gradients needed by each step.
    Use response="full" for the complete gradient tensor at every point.
    Standalone evaluate always returns all entries, batched by batch_size.
    For direct RI-BSE, reuse_screening=None chooses narrow windows by size.
    False disables the auxiliary predictor independently of orbital reuse.
    integral_cache="auto" permits a bounded full CUDA ERI tile at a small
    unscreened HF geometry. The default "none" preserves direct J/K.
    """
    from gradscf_tools.gw_response import MolecularGW

    if reuse_screening is not None and not isinstance(reuse_screening, bool):
        raise ValueError("reuse_screening must be a boolean or None")
    if reuse_screening and not warm_start:
        raise ValueError("reuse_screening requires warm_start")
    if isinstance(source, MolecularGW):
        if source.reference.forward == "reference":
            raise ValueError("Use forward='scf' or 'minimize' to relax each GW reference")
        if config is None:
            raise ValueError("MolecularGW requires an explicit BSEConfig")
        if integral_cache != "none":
            from copy import copy
            source = copy(source)
            source.reference = source.reference._with_integral_cache(integral_cache)
        problem = source.nac_problem(config=config, occupied=occupied, virtual=virtual,
                                     reuse_screening=reuse_screening if warm_start else False)
    else:
        if reuse_screening or any(x is not None for x in (config, occupied, virtual)):
            raise ValueError("BSE settings require a moving MolecularGW source")
        problem = nac.prepare(source, forward="scf", integral_cache=integral_cache)
    labels = nac._selection(states, problem, gap_tol)
    if len(labels) < 2 or labels != tuple(sorted(labels)):
        raise ValueError("Choose at least two state labels in ascending order")
    return MolecularModel(problem, tuple(map(int, labels)), solver, gap_tol, batch_size,
                          warm_start, response)
