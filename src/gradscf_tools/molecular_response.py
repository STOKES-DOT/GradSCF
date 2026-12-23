"""A molecular energy E(R,F) for small, fully relaxed derivative examples.

Stationary states use GradSCF's shared orbital optimizer and implicit response.
An optional existing DIIS solve supplies the numerical orbital seed. This
adapter assembles moving molecular inputs and the electric field interaction;
it contains no SCF, response or diagonalization algorithm.
"""
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gradscf import integrals, scf
from gradscf.dft.xc import xc_type
from gradscf.scf.inputs import build_rks_integral_inputs, build_uks_integral_inputs
from gradscf.scf.rsh import local_xc_spec, rsh_preset
from gradscf._memory import (tree_storage_bytes, validate_memory_mb,
                            validate_reserved_bytes, workspace_bytes)


class _ElectronicSeed(NamedTuple):
    """Numerical guesses only. A new stationary solve supplies the live response."""
    coordinates: jax.Array
    coefficients: jax.Array
    valid: jax.Array
    qp_energy: jax.Array | None = None
    mf_energy: jax.Array | None = None
    screening: tuple[jax.Array, jax.Array] | None = None

    @classmethod
    def capture(cls, coordinates, coefficients, valid, qp_energy=None, mf_energy=None):
        fields = cls(coordinates, coefficients, valid, qp_energy, mf_energy)
        stopped = jax.tree.map(jax.lax.stop_gradient, fields)
        ok = stopped.valid
        for value in jax.tree.leaves(stopped):
            ok &= jnp.all(jnp.isfinite(value))
        return stopped._replace(valid=ok)


class MolecularEnergy:
    """Relaxed real HF/LDA/GGA/hybrid E(R,F) in atomic units.

    Construct from converged RHF/RKS or UHF/UKS with real AOs and integer
    occupations. The RO-GW adapter explicitly opts into a common open-shell
    frame. Closed-shell consumers still reject singly occupied orbitals.
    Spherical references with d or higher shells retain the native spherical
    derivative-order limits. Spherical s/p-only references use the equivalent
    Cartesian kernels and their existing higher-order products.
    Coordinates are in bohr, F in atomic electric-field units, E in Hartree.
    E(F) = E(0) - mu.F - F.alpha.F/2 + ... includes the nuclear field energy.
    The initial orbitals seed each forward solve; they are not a frozen density.
    Every call transports the AO metric and relaxes the orbitals again. The
    implicit backward follows this stationary branch, including in nested AD.
    ``forward="scf"`` uses DIIS as the numerical forward solve,
    validates its stationarity without orbital optimization or Newton polishing,
    and attaches the same live implicit response as ``forward="minimize"``.
    ``forward="reference"`` attaches local implicit response to a supplied
    numerical ``solution`` (orbital array), defaulting to the seed orbitals.
    This separates an already completed SCF from response compilation. The
    current stationarity/metric checks still apply; use a fresh solution at
    each geometry. This mode retains orbital response rather than freezing it.

    The default representation inherits a direct seed; otherwise it uses full
    J/K. An explicit ``jk_backend="direct"`` also accepts a full-J/K seed and
    uses moving native J/K without full or long-range AO ERIs.
    Direct calls inherit the seed's J/K workers and screening cutoff. Positive
    cutoff response follows the selected quartet mask away from its thresholds;
    convergence to the unscreened result remains an observable-specific check.
    Full J/K requires a full-J/K seed; direct accepts full or direct seeds.
    Direct workflows inherit the seed memory budget unless explicitly overridden.
    DFT assembly inherits the seed's grid and memory controls;
    an explicit max_memory overrides that assembly budget. Original
    omegaB97X-D retains its geometry-dependent CHG energy in both backends.
    DFT grids and AO values move with R. Isolated state stability and numerical
    grid convergence must be checked for each demonstrated observable.
    """

    def __init__(self, mf, *, mode="implicit", forward="minimize", gradient_tolerance=1e-9,
                 jk_backend=None, max_memory=None, reserved_bytes=0, _restricted_open=False):
        if forward not in ("minimize", "scf", "reference"):
            raise ValueError("forward must be 'minimize', 'scf' or 'reference'.")
        if jk_backend is None:
            jk_backend = "direct" if getattr(mf, "jk_backend", "full") == "direct" else "full"
        if jk_backend not in ("full", "direct"):
            raise ValueError("jk_backend must be 'full' or 'direct'.")
        if max_memory is None and jk_backend == "direct":
            max_memory = getattr(getattr(mf, "execution_plan", None),
                                 "compute_memory", getattr(mf, "max_memory", None))
        self.max_memory = None if max_memory is None else validate_memory_mb(max_memory)
        self.reserved_bytes = validate_reserved_bytes(reserved_bytes)
        if not jax.config.x64_enabled:
            raise ValueError("MolecularEnergy requires JAX float64.")
        if not bool(mf.converged):
            raise ValueError("Supply a converged molecular reference.")
        check_grid = getattr(mf, "_check_response_grid", None)
        if check_grid is not None:
            check_grid()
        coefficients = jnp.asarray(mf.mo_coeff)
        self.integral_device = getattr(getattr(mf, "execution_plan", None), "integral_device", "auto")
        occupations = np.asarray(mf.mo_occ)
        if np.iscomplexobj(coefficients) or coefficients.ndim not in (2, 3):
            raise ValueError("MolecularEnergy requires real restricted or unrestricted orbitals.")
        self.unrestricted = coefficients.ndim == 3
        self.restricted_open = _restricted_open
        if self.restricted_open:
            if self.unrestricted or not isinstance(mf, scf.ROKS):
                raise TypeError("Expected a common-orbital ROHF/ROKS reference.")
            if (occupations.shape != (coefficients.shape[-1],)
                    or not np.isin(occupations, (0, 1, 2)).all()
                    or np.count_nonzero(occupations == 1) != mf.mol.spin
                    or np.sum(occupations) != mf.mol.nelectron or mf.mol.spin <= 0):
                raise ValueError("Expected integer high-spin RO occupations with alpha majority.")
            self.occupations = np.stack((occupations > 0, occupations == 2)).astype(float)
        elif self.unrestricted:
            if (coefficients.shape[0] != 2 or occupations.shape != (2, coefficients.shape[-1])
                    or not np.all((occupations == 0) | (occupations == 1))):
                raise ValueError("Unrestricted orbitals require two integer 0/1 occupation rows.")
            self.occupations = occupations
        else:
            if (occupations.shape != (coefficients.shape[-1],)
                    or not np.all((occupations == 0) | (occupations == 2))):
                raise ValueError("Restricted orbitals require integer 0/2 occupations.")
            self.occupations = np.stack([occupations / 2] * 2)
        seed_backends = ("full", "direct") if jk_backend == "direct" else ("full",)
        if getattr(mf, "jk_backend", "full") not in seed_backends:
            raise NotImplementedError("Use full J/K, or explicitly opt into direct J/K.")
        self.jk_backend = jk_backend
        self.direct_scf_workers = getattr(mf, "direct_scf_workers", 1)
        self.direct_scf_tol = getattr(mf, "direct_scf_tol", 0.)
        self.xc = mf.xc
        self.rsh = rsh_preset(self.xc)
        self.kind = xc_type(local_xc_spec(self.xc))
        if self.kind not in ("HF", "LDA", "GGA"):
            raise NotImplementedError("This molecular adapter supports HF/LDA/GGA/hybrids, not MGGA.")
        self.spec = mf.mol.to_spec()
        self.basis = mf.mol.basis
        self.coordinates = jnp.asarray(self.spec.coords_bohr)
        self.coefficients = jnp.asarray(coefficients)
        self.grids_level = mf.grids_level
        self.max_l = mf.max_l
        self.gradient_tolerance = gradient_tolerance
        self.differentiation = scf.SCFDifferentiationConfig(
            mode=mode, tolerance=1e-10, max_iter=100, restart=40)
        self.forward = forward
        if forward == "reference" and self.differentiation.mode != "implicit":
            raise ValueError("forward='reference' requires implicit response.")
        if forward == "scf":
            if self.differentiation.mode != "implicit":
                raise ValueError("forward='scf' requires implicit response.")
            if self.unrestricted:
                self.nelectron = tuple(int(row.sum()) for row in occupations)
                self.scf_order = tuple(tuple(int(i) for i in np.r_[np.flatnonzero(row),
                    np.flatnonzero(row == 0)]) for row in occupations)
                self.scf_inverse = tuple(tuple(int(i) for i in np.argsort(row)) for row in self.scf_order)
            else:
                self.nelectron = (tuple(int(row.sum()) for row in self.occupations)
                                  if self.restricted_open else int(np.sum(occupations)))
                self.scf_order = tuple(int(i) for i in np.argsort(-self.occupations.sum(0), kind="stable"))
                self.scf_inverse = tuple(int(i) for i in np.argsort(self.scf_order))
        if self.kind != "HF" or forward == "scf":
            self.scf_config = replace(mf._config(), jk_backend=jk_backend,
                                      _numerical_seed=forward == "scf",
                                      direct_scf_tol=self.direct_scf_tol)
            if self.restricted_open and forward == "scf":
                # The RO seed must satisfy the downstream stationarity gate.
                self.scf_config = replace(self.scf_config, conv_tol_grad=min(
                    self.scf_config.conv_tol_grad, gradient_tolerance))
            if self.max_memory is not None:
                self.scf_config = replace(self.scf_config, max_memory=self.max_memory)
        topology, self.parameters = integrals.prepare_basis(
            self.spec, self.basis, cart=mf.mol.cart)
        # The normalized-sp convention gives identical AO ordering and values.
        if not topology.cart and max(topology.angular_momenta) <= 1:
            topology = replace(topology, cart=True)
        self.plan = integrals.make_plan(topology)
        self.owners = self.center_owners(self.parameters)

    def center_owners(self, parameters):
        """Bind fixed orbital or auxiliary shells to their moving nuclei."""
        distances = np.linalg.norm(np.asarray(parameters.centers)[:, None]
                                   - np.asarray(self.coordinates)[None], axis=-1)
        owners = np.argmin(distances, axis=1)
        if np.max(distances[np.arange(len(owners)), owners]) > 1e-12:
            raise ValueError("Every basis center must belong to a molecular atom.")
        return owners

    _cache_tile = False

    def _with_integral_cache(self, policy):
        """Return a private plan for one small, unscreened CUDA tile per geometry."""
        if policy not in ("none", "auto"):
            raise ValueError("integral_cache must be 'none' or 'auto'")
        if (policy == "none" or self.integral_device != "gpu" or self.forward != "scf"
                or self.jk_backend != "direct" or self.direct_scf_tol != 0.
                or self.kind != "HF" or self.rsh is not None or self.restricted_open):
            return self
        from copy import copy
        from gradscf.integrals._native import register_integrals
        from gradscf.integrals.backends.native.autodiff.libintx_slab import supports_slab
        top = self.plan.topology
        n = top.nao
        # One FP64 tile and four copies' worth of AD/scratch headroom.
        size = 8*n**4
        if (size > 128*1024 or not top.cart or max(top.angular_momenta) > 4
                or not supports_slab(n, (n,)*4)
                or not hasattr(register_integrals(), "GradSCFLibintXSlabCUDA")):
            return self
        if self.max_memory is not None:
            resident = self.reserved_bytes + tree_storage_bytes(self._memory_inputs())
            if 5*size > workspace_bytes(self.max_memory, resident_bytes=resident)//8:
                return self
        model = copy(self)
        model._cache_tile = True
        model.scf_config = replace(self.scf_config, jk_backend="full")
        return model

    def _geometry_tile(self, moving):
        """The fixed primitive environment and the live coordinates stay separate."""
        from gradscf.integrals.backends.native.autodiff.geometry import evaluate_eri_slab
        plan = self.plan
        coords = jnp.concatenate((moving.nuclear_coords, moving.centers))
        bounds = jnp.asarray([0, len(plan.bas)]*4, dtype=jnp.int32)
        return evaluate_eri_slab(plan.atm, plan.bas, plan.pack(self.parameters)[2],
                                 coords, bounds, (plan.topology.nao,)*4,
                                 cart=plan.topology.cart, integral_device=self.integral_device)

    def _position_integrals(self, moving):
        origin = jnp.zeros(3, dtype=moving.nuclear_coords.dtype)
        if self.integral_device == "gpu":
            from gradscf.integrals.backends.native.one_electron import one_electron
            return one_electron(self.plan, moving, include_dipole=True, origin=origin)[3]
        return self.plan.evaluate("dipole", moving, origin=origin)

    def _memory_inputs(self):
        # This workflow object is not a dataclass/PyTree. Declare its numerical
        # owners explicitly rather than inspecting arbitrary object internals.
        return (self.coefficients, self.occupations, self.parameters, self.coordinates,
                self.owners, getattr(self, 'spec', None), getattr(self.plan, 'topology', None))

    def inputs(self, coordinates, field=None, *, potential=None):
        """Assemble differentiable inputs, optionally adding a real AO potential.

        The physical one-body perturbation is sym(potential), in Hartree.
        This defines a symmetric full-matrix coordinate convention for energy
        derivatives; an antisymmetric argument has zero physical effect.
        The supplied AO matrix is held fixed with respect to geometry unless
        the caller explicitly supplies its coordinate dependence.
        ``field=None`` omits electric-field assembly. An explicit zero array
        keeps the complete field response live for differentiation.
        """
        coordinates = jnp.asarray(coordinates)
        has_field = field is not None
        field = jnp.asarray(field) if has_field else None
        if coordinates.shape != self.coordinates.shape or (has_field and field.shape != (3,)):
            raise ValueError("Expected (natom,3) coordinates and a three-component field.")
        if jnp.iscomplexobj(coordinates) or (has_field and jnp.iscomplexobj(field)):
            raise ValueError("Coordinates and electric fields must be real.")
        if potential is not None:
            potential = jnp.asarray(potential)
            nao = self.coefficients.shape[-2]
            if potential.shape != (nao, nao) or jnp.iscomplexobj(potential):
                raise ValueError("AO potential must be a real (nao, nao) matrix.")
        if self.max_memory is not None and self.kind == 'HF':
            nao = self.coefficients.shape[-2]
            resident = self.reserved_bytes+tree_storage_bytes(
                self._memory_inputs(), coordinates, field, potential)
            # S/h, kinetic/nuclear terms and immutable one-body updates;
            # a requested dipole and full s1 ERI remain mandatory outputs.
            required = 8*(6*nao**2+(3*nao**2 if has_field else 0)
                          +(nao**4 if self.jk_backend == 'full' else 0))
            required += self.parameters.centers.size*8
            if self._cache_tile:
                required += 5*8*nao**4
            elif self.jk_backend == 'direct':
                from gradscf.integrals.backends.native.jk import NativeDirectBasis
                from gradscf.scf.orbital_optimization import _native_workspace
                required += _native_workspace(NativeDirectBasis(self.plan, None),
                                               self.direct_scf_workers, self.direct_scf_tol)
            workspace_bytes(self.max_memory, resident_bytes=resident+required)
        moving = replace(self.parameters, centers=coordinates[self.owners],
                         nuclear_coords=coordinates)
        # IntegralPlan defaults to a moving nuclear-charge-center origin.
        # A field Hamiltonian needs the same fixed origin for electrons/nuclei.
        if has_field and (self.kind != "HF" or self.integral_device != "gpu"):
            dipole = self._position_integrals(moving)
        extra = {}
        if self.kind == "HF":
            nao = self.coefficients.shape[-2]
            if self.integral_device == "gpu":
                from gradscf.integrals.backends.native.one_electron import one_electron
                overlap, kinetic, nuclear, dipole = one_electron(
                    self.plan, moving, include_dipole=has_field, origin=jnp.zeros(3) if has_field else None)
                hcore = kinetic + nuclear
            else:
                overlap = self.plan.evaluate("overlap", moving)
                hcore = self.plan.evaluate("kinetic", moving) + self.plan.evaluate("nuclear", moving)
            if self._cache_tile:
                eri = self._geometry_tile(moving)
            elif self.jk_backend == "direct":
                from gradscf.integrals.backends.native.jk import NativeDirectBasis
                eri = None
                extra = dict(direct_basis=NativeDirectBasis(self.plan, moving, integral_device=self.integral_device))
            else:
                eri = self.plan.evaluate("eri", moving)
            enuc = scf.nuclear_repulsion_energy(coordinates, jnp.asarray(self.spec.charges))
            ao, dao, weights = jnp.zeros((0, nao)), jnp.zeros((4, 0, nao)), jnp.zeros(0)
        else:
            spin = self.unrestricted or self.restricted_open
            build = build_uks_integral_inputs if spin else build_rks_integral_inputs
            options = {} if self.unrestricted else dict(include_dipole_integrals=False)
            data = build(
                atom=replace(self.spec, coords_bohr=coordinates), basis=self.basis,
                config=self.scf_config, xc_spec=self.xc,
                grids_level=self.grids_level, max_l=self.max_l,
                cart=self.plan.topology.cart, **options)
            overlap, hcore = data.overlap, data.hcore
            eri = data.eri if data.eri is not None else getattr(data, "eri_pair_matrix", None)
            enuc = data.nuclear_repulsion
            ao, dao, weights = data.ao, data.ao_deriv1, data.grid_weights
            if data.grid_ao is not None:
                extra["grid_ao"] = data.grid_ao
            if data.direct_basis is not None:
                extra["direct_basis"] = data.direct_basis
            if self.rsh is not None:
                extra.update(eri_lr=data.eri_lr, dispersion_energy=data.dispersion_energy)
        if potential is not None:
            hcore = hcore+.5*(potential+potential.T)
        if has_field:
            hcore = hcore+jnp.einsum("x,xpq->pq", field, dipole)
            enuc = enuc-field@(jnp.asarray(self.spec.charges) @ coordinates)
        return dict(overlap=overlap, hcore=hcore, eri=eri, nuclear_repulsion=enuc,
                    ao=ao, ao_deriv1=dao, grid_weights=weights, **extra)

    def solve(self, coordinates, field=None, *, potential=None, solution=None):
        """Return the relaxed array-valued state, retaining its implicit response."""
        return self.solve_with_inputs(coordinates, field, potential=potential, solution=solution)[0]

    def _scf_seed(self, inputs, coefficients=None):
        """Use existing DIIS for the numerical forward, before implicit AD."""
        from gradscf.scf.orbital_optimization import _orthonormalize
        from gradscf.scf.rks import run_rks_from_integrals_traceable

        if coefficients is None:
            coefficients = self.coefficients
        numerical, coefficients = jax.tree.map(jax.lax.stop_gradient, (inputs, coefficients))
        if self.unrestricted:
            from gradscf.scf.uks import run_uks_from_integrals
            coefficients = _orthonormalize(coefficients, numerical['overlap'])
            ordered = tuple(c[:, jnp.asarray(order)] for c, order in zip(coefficients, self.scf_order))
            state = run_uks_from_integrals(**numerical,
                nalpha=self.nelectron[0], nbeta=self.nelectron[1],
                init_mo_coeff_alpha=ordered[0], init_mo_coeff_beta=ordered[1], config=self.scf_config)
            coefficients = jnp.stack([c[:, jnp.asarray(order)] for c, order in zip(
                (state.mo_coeff_alpha, state.mo_coeff_beta), self.scf_inverse)])
            return jax.lax.stop_gradient(jnp.where(state.converged, coefficients, jnp.nan))
        reordered = self.scf_order != tuple(range(coefficients.shape[-1]))
        if reordered:
            coefficients = coefficients[:, jnp.asarray(self.scf_order)]
        coefficients = _orthonormalize(coefficients[None], numerical["overlap"])[0]
        if self.restricted_open:
            state = scf.run_roks_from_integrals(
                **numerical, nalpha=self.nelectron[0], nbeta=self.nelectron[1],
                init_mo_coeff=coefficients, config=self.scf_config)
            # ROKS picks singly occupied orbitals by majority-spin energy.
            # Restore the original 2/1/0 labels before the common SCF response.
            coefficients = state.mo_coeff[:, jnp.argsort(-state.mo_occ)]
        else:
            state = run_rks_from_integrals_traceable(
                **numerical, nelectron=self.nelectron,
                init_mo_coeff=coefficients, config=self.scf_config)
            coefficients = state.mo_coeff
        coefficients = jnp.where(state.converged, coefficients, jnp.nan)
        if reordered:
            coefficients = coefficients[:, jnp.asarray(self.scf_inverse)]
        return jax.lax.stop_gradient(coefficients)

    def solve_with_inputs(self, coordinates, field=None, *, potential=None, solution=None,
                          orbital_cholesky=None, seed=None):
        """Return ``(state, inputs)`` from one assembly for downstream response.

        The previous point seeds SCF or minimization in the new AO metric.
        A supplied stationary solution is local to forward='reference'.
        """
        if solution is not None and self.forward != "reference":
            raise ValueError("A supplied solution requires forward='reference'.")
        coefficients = self.coefficients if solution is None else jnp.asarray(solution)
        if seed is not None:
            if self.forward == "reference":
                raise ValueError("A numerical seed requires forward='scf' or 'minimize'.")
            guess = jax.lax.stop_gradient(seed.coefficients)
            if guess.shape != coefficients.shape or jnp.iscomplexobj(guess):
                raise ValueError("SCF seed must match the real orbital frame.")
            coefficients = jnp.where(seed.valid & jnp.all(jnp.isfinite(guess)), guess, coefficients)
        inputs = self.inputs(coordinates, field, potential=potential)
        if self.forward == "scf":
            coefficients = self._scf_seed(inputs, coefficients)
        minimize = scf.minimize_uks_from_integrals if self.unrestricted else scf.minimize_roks_from_integrals
        options = (dict(direct_scf_workers=self.direct_scf_workers,
                        direct_scf_tol=self.direct_scf_tol)
                   if self.jk_backend == "direct" else {})
        if self.max_memory is not None:
            options.update(max_memory=self.max_memory,
                reserved_bytes=self.reserved_bytes+tree_storage_bytes(
                    self._memory_inputs(), coordinates, field, potential, solution, seed,
                    exclude=(inputs, coefficients, self.occupations)))
        if self.forward == "scf" and self.integral_device == "gpu" and self.jk_backend == "direct":
            options["_moving_scf"] = True
        if orbital_cholesky is not None:
            if self.unrestricted or self.forward != "reference":
                raise ValueError("An orbital factor requires a restricted stationary reference.")
            options["orbital_cholesky"] = orbital_cholesky
        state = minimize(
            **inputs, xc_spec=self.xc,
            mo_coeff=coefficients, mo_occ=self.occupations,
            orthonormalize_initial=self.forward == "minimize", max_iterations=300 if self.forward == "minimize" else 0,
            gradient_tolerance=self.gradient_tolerance, differentiation=self.differentiation, **options)
        return state, inputs

    def __call__(self, coordinates, field=None, *, potential=None, solution=None):
        state = self.solve(coordinates, field, potential=potential, solution=solution)
        return jnp.where(state.stationary, state.total_energy, jnp.nan)

    def dipole(self, coordinates, field=None, *, potential=None):
        """Total dipole from the stationary first-field-derivative identity.

        The field enters this adapter only through h(F)=h(0)+F.r and the
        nuclear term -F.sum(Z*R). At stationarity, -dE/dF is therefore
        sum(Z*R)-Tr[D*r]. D remains the fully differentiable relaxed density:
        further field/geometry derivatives include its implicit response.
        This avoids building higher state derivatives multiplied by the
        vanishing stationarity residual in a direct nested energy graph.
        """
        coordinates = jnp.asarray(coordinates)
        state = self.solve(coordinates, field, potential=potential)
        moving = replace(self.parameters, centers=coordinates[self.owners],
                         nuclear_coords=coordinates)
        position = self._position_integrals(moving)
        density = jnp.sum(state.density_matrix, axis=0)
        value = (jnp.asarray(self.spec.charges) @ coordinates
                 - jnp.einsum("pq,xqp->x", density, position))
        return jnp.where(state.stationary, value, jnp.nan)


def _restricted_reference(model, state, inputs, nocc, position=None):
    """Share one relaxed, noncanonical AO reference across TD observables."""
    from gradscf.scf.molecules import QuadratureGrid, RestrictedMolecule

    c = state.mo_coeff
    fock = state.fock_matrix[0]
    eri = inputs['eri']
    extra = {}
    if model.rsh is not None:
        extra.update(eri_lr=inputs['eri_lr'], dispersion_energy=inputs['dispersion_energy'],
                     range_separated_coefficients=model.rsh.to_range_separated_hybrid_coefficients())
    if model.max_memory is not None:
        extra["max_memory"] = model.max_memory
    return RestrictedMolecule(
        ao=inputs['ao'], ao_deriv1=inputs['ao_deriv1'], grid_ao=inputs.get('grid_ao'),
        grid=QuadratureGrid(inputs['grid_weights']), dipole_integrals=position,
        rep_tensor=eri if eri is not None and eri.ndim == 4 else jnp.zeros(0, dtype=c.dtype),
        eri_pair_matrix=eri if eri is not None and eri.ndim == 2 else None,
        direct_basis=inputs.get('direct_basis'), mo_coeff=c, mo_occ=state.mo_occ[0]*2,
        mo_energy=jnp.diag(c.T@fock@c), rdm1=state.density_matrix, h1e=inputs['hcore'],
        nuclear_repulsion=inputs['nuclear_repulsion'], overlap_matrix=inputs['overlap'],
        nocc=nocc, fock_matrix=fock, **extra)
