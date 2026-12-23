"""Moving electronic surfaces for real CIS, TD and static BSE trajectories."""
from dataclasses import dataclass, replace
from typing import NamedTuple

import jax.numpy as jnp
from jaxtyping import Array

from ...solvers import EigenSolverConfig
from ...tools import nac


class Surface(NamedTuple):
    """One nuclear point. Energies in Ha, weighted derivatives in Ha/bohr."""
    energies: Array
    gradient: Array
    vectors: Array
    orbitals: Array
    valid: Array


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

    def __post_init__(self):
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
        problem = replace(self.problem, coordinates=self._geometry(q))
        g, roots, ok, (e0, c) = nac._derivative(
            problem, self.states, self.solver, None, True, self.batch_size, total=True)
        e, isolated, _ = nac._separation(roots, self.states, False, self.gap_tol)
        e = e0 + e
        ok &= jnp.all(isolated) & jnp.all(jnp.isfinite(g)) & jnp.all(jnp.isfinite(e))
        k = len(self.states)
        ground = self.states[0] == 0
        z = roots.vectors[:, jnp.asarray(self.states[int(ground):])-1]
        if ground:
            # Explicit reference row followed by unit-normalized singles.
            z = jnp.pad(z, ((1, 0), (1, 0))).at[0, 0].set(1.)
        return Surface(e, jnp.where(ok, g.reshape(k, k, -1), jnp.nan), z, c, ok)

    def overlap(self, q0, left, q1, right):
        """Signed left/right overlaps, without permutation or sign fixing."""
        from ..tracking import excitation_overlap
        basis = self.problem.basis
        m = basis.overlap(self._geometry(q0), left.orbitals, self._geometry(q1), right.orbitals)
        raw = excitation_overlap(m, left.vectors, right.vectors, nocc=basis.nocc,
                                 occupied=basis.occupied, virtual=basis.virtual,
                                 singlet=basis.singlet, full=self.problem.kind == "rpa",
                                 ground=self.states[0] == 0)
        return jnp.where(left.valid & right.valid, raw, jnp.nan)


def molecular(source, *, states, solver=None, gap_tol=1.e-8, batch_size=None,
              config=None, occupied=None, virtual=None):
    """Bind a converged CIS, TD or molecular GW source to a moving geometry.

    State 0 denotes the SCF reference, allowed for singles. Positive labels
    select energy-ordered excitations. A static BSE uses a moving MolecularGW
    with an explicit BSEConfig. E_SCF + Omega is a model potential there.
    Choose a smooth QP solution branch and check continuity independently.
    Full RPA yields mode connections. All molecular responses are first order.
    """
    from gradscf_tools.gw_response import MolecularGW

    if isinstance(source, MolecularGW):
        if source.reference.forward == "reference":
            raise ValueError("Use forward='scf' or 'minimize' to relax each GW reference")
        if config is None:
            raise ValueError("MolecularGW requires an explicit BSEConfig")
        problem = source.nac_problem(config=config, occupied=occupied, virtual=virtual)
    else:
        if any(x is not None for x in (config, occupied, virtual)):
            raise ValueError("BSE settings require a moving MolecularGW source")
        problem = nac.prepare(source, forward="scf")
    labels = nac._selection(states, problem, gap_tol)
    if len(labels) < 2 or labels != tuple(sorted(labels)):
        raise ValueError("Choose at least two state labels in ascending order")
    return MolecularModel(problem, tuple(map(int, labels)), solver, gap_tol, batch_size)
