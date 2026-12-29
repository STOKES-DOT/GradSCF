"""Relaxed nuclear response of molecular singles and RPA excitations."""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from gradscf._memory import DEFAULT_MAX_MEMORY_MB, workspace_bytes
from gradscf.scf.molecules import QuadratureGrid, UnrestrictedMolecule
from gradscf.solvers import EigenSolverConfig, LinearOperator, solve_stable_rpa
from gradscf.tddft import RPAEnergyResponse, gen_tdhf_vind
from gradscf.tddft._semilocal_response import SemilocalResponseFunctional
from gradscf.tddft.casida import _rpa_operators
from gradscf.tddft.response import build_restricted_tda_operator
from gradscf.tddft.response_options import normalize_response_kernel_options
from gradscf.tddft.unrestricted import (
    UnrestrictedSemilocalResponseFunctional,
    build_unrestricted_tda_operator,
    build_unrestricted_tdhf_operator,
)

from .molecular_ep import _cross_overlap_fn
from .molecular_response import MolecularEnergy, _ElectronicSeed, _restricted_reference


def _td_model(mf, gradient_tolerance, max_memory, *, forward="reference",
              response_kernel_options=None):
    """Keep the stationary orbital response independent of the transition fit."""
    model = MolecularEnergy(mf, forward=forward, jk_backend="direct",
                            gradient_tolerance=gradient_tolerance, max_memory=max_memory)
    if model.direct_scf_tol != 0:
        raise NotImplementedError("Nuclear response requires zero direct screening threshold.")
    counts = tuple(int(row.sum()) for row in model.occupations)
    if any(not np.all(row[:n] == 1) for row, n in zip(model.occupations, counts)):
        raise ValueError("Occupied orbitals must precede virtual orbitals.")
    if response_kernel_options is None:
        response_kernel_options = dict(two_electron_mode="direct", direct_tol=0.,
                                       direct_workers=model.direct_scf_workers,
                                       integral_cache="none", grid_block_size=4096)
    options = normalize_response_kernel_options(
        response_kernel_options, default_max_memory=model.max_memory or DEFAULT_MAX_MEMORY_MB)
    if max_memory is not None:
        options = replace(options, max_memory=model.max_memory)
    if model.rsh is not None and not (options.minimal and model.rsh.name == "cam-b3lyp"):
        raise NotImplementedError("Range-separated nuclear TD response requires CAM-B3LYP with RIS or RISp.")
    if options.minimal:
        if model.unrestricted:
            raise NotImplementedError("RIS nuclear response requires a closed-shell reference.")
        if options.ris_k_cutoff_ev is not None:
            raise NotImplementedError("RIS nuclear response requires an untruncated exchange space.")
    elif options.two_electron_mode != "direct" or options.direct_tol != 0:
        raise NotImplementedError("Nuclear response requires unscreened direct J/K or RIS.")
    if model.unrestricted:
        return model, counts, UnrestrictedSemilocalResponseFunctional(model.xc), options
    return model, counts[0], SemilocalResponseFunctional(model.xc), options


def _transition_reference(model, state, inputs, nocc, coords, functional, options):
    """Move both orbital and auxiliary functions on the live nuclear coordinates."""
    if model.unrestricted:
        return _unrestricted_reference(state, inputs, nocc)
    ref = _restricted_reference(model, state, inputs, nocc)
    if options.minimal:
        from gradscf.tdscf.ris import _prepare_reference
        return _prepare_reference(ref, replace(model.spec, coords_bohr=coords), model.basis,
                                  cart=model.plan.topology.cart, options=options,
                                  integral_device=model.integral_device, functional=functional)
    return ref


def _unrestricted_reference(state, inputs, nocc):
    """Preserve the noncanonical Fock blocks and the two independent spin frames."""
    c, f = state.mo_coeff, state.fock_matrix
    return UnrestrictedMolecule(
        ao=inputs["ao"], ao_deriv1=inputs["ao_deriv1"], grid_ao=inputs.get("grid_ao"),
        grid=QuadratureGrid(inputs["grid_weights"]), dipole_integrals=None,
        rep_tensor=inputs["eri"] if inputs["eri"] is not None else jnp.zeros(0, dtype=c.dtype),
        direct_basis=inputs.get("direct_basis"),
        mo_coeff=c, mo_occ=state.mo_occ, mo_energy=jnp.einsum("spi,spi->si", c, f @ c),
        rdm1=state.density_matrix, h1e=inputs["hcore"], nuclear_repulsion=inputs["nuclear_repulsion"],
        overlap_matrix=inputs["overlap"], nocc_alpha=nocc[0], nocc_beta=nocc[1], fock_matrix=f)


def nac_problem(mf, *, tda=True, gradient_tolerance=1e-7, max_memory=None, forward="reference",
                integral_cache="none", response_kernel_options=None):
    """Local spin-conserving singles or RPA coupling at a stationary HF/KS geometry.

    Supply a real RHF/RKS (singlet) or UHF/UKS reference with full or
    unscreened direct J/K. The default reference is local to mf. For scans,
    forward="scf" reconverges at each new Problem.coordinates, then attaches
    the implicit response to the new stationary orbitals. The
    operators act on unit-normalized spin-adapted singles or concatenated
    alpha/beta transitions, in occupied-major order within each spin.
    Closed-shell RIS and RISp use live, untruncated transition fits with the
    parent KS orbital response, including CAM-B3LYP.
    """
    from gradscf.tools.nac import Operators, OrbitalBasis, Problem

    if forward not in ("reference", "scf"):
        raise ValueError("NAC requires forward='reference' or 'scf'")
    model, nocc, functional, options = _td_model(
        mf, gradient_tolerance, max_memory, forward=forward,
        response_kernel_options=response_kernel_options)
    model = model._with_integral_cache(integral_cache)
    cross = _cross_overlap_fn(model.plan.topology, model.parameters, model.owners, integral_device=model.integral_device)
    unrestricted = model.unrestricted
    basis = OrbitalBasis(cross, nocc, singlet=None if unrestricted else True)

    def build(coords, seed=None):
        state, inputs = model.solve_with_inputs(coords, seed=seed)
        ref = _transition_reference(model, state, inputs, nocc, coords, functional, options)
        # Only the ket moves. The derivative of the same-geometry AO
        # overlap would include the bra and lose the antisymmetric part.
        left, bra = model.coordinates, model.coefficients
        next_seed = None
        if forward == "scf":
            next_seed = _ElectronicSeed.capture(coords, state.mo_coeff, state.stationary)
            left, bra = next_seed.coordinates, next_seed.coefficients
        common = dict(transport=basis.transport(left, bra, coords, state.mo_coeff),
                      valid=state.stationary, reference_energy=state.total_energy, orbitals=state.mo_coeff,
                      seed=next_seed)
        if tda:
            builder = build_unrestricted_tda_operator if unrestricted else build_restricted_tda_operator
            action, diagonal, *_ = builder(ref, functional, response_kernel_options=options)
            n = diagonal.size
            a = LinearOperator((n, n), diagonal.dtype, lambda v: action(v[None, :])[0],
                               diagonal=diagonal, matmat=lambda v: action(v.T).T)
            return Operators(a, **common)

        if unrestricted:
            action, da, db = build_unrestricted_tdhf_operator(ref, functional, response_kernel_options=options)
            gaps = jnp.concatenate((da.ravel(), db.ravel()))
        else:
            action = gen_tdhf_vind(ref, functional, response_kernel_options=options)
            gaps = action.delta_eps
        a, b, h = _rpa_operators(gaps, action)
        return Operators(a, b, h=h, **common)

    cis = model.kind == "HF" and not options.minimal
    kind = ("cis" if cis else "tda") if tda else "rpa"
    return Problem(coordinates=model.coordinates, build=build, kind=kind, ground=tda, basis=basis,
                   build_seeded=build if forward == "scf" else None)


class TDDFTGeometry:
    """Local full TDHF/TDDFT derivatives at one converged closed-shell geometry.

    Use a fresh instance after changing the geometry or the SCF inputs. The
    dense occupied/virtual space is bounded by max_dense. The unscreened
    direct AO engine never needs a four-index AO tensor. Coordinates are in
    bohr and energies in Hartree. Weights act on the lowest positive roots
    in energy order and must be equal within each unresolved cluster.

    For a converged direct RKS reference, for example::

        model = TDDFTGeometry(mf)
        energies, gradients = model.derivatives(np.eye(3))
        hv = model.total_hessian_vector([1., 0., 0.], direction)

    The first entry of energies and gradients is the ground state, followed
    by the requested excitation gaps. The second call uses the total energy
    of S1, which must be isolated. Use [.5, .5] for an S1/S2 centroid.
    For a minimal transition fit pass response_kernel_options with
    two_electron_mode="ris" or "risp". The SCF response retains the parent
    functional and unscreened direct J/K.
    """

    def __init__(self, mf, *, gradient_tolerance=1e-7, gap_tol=1e-8,
                 residual_tol=1e-8, max_dense=2048, max_memory=None, response_kernel_options=None):
        self.model, self.nocc, self.functional, self.options = _td_model(
            mf, gradient_tolerance, max_memory, response_kernel_options=response_kernel_options)
        model = self.model
        if model.unrestricted:
            raise NotImplementedError("TDDFTGeometry requires closed-shell HF or KS.")
        n = self.nocc * (model.coefficients.shape[1] - self.nocc)
        if not 0 < n <= max_dense:
            raise ValueError("The occupied/virtual dimension must be positive and within max_dense.")
        if model.max_memory is not None:
            # A/B, their actions, the full X/Y frame and dense factorizations.
            workspace_bytes(model.max_memory, resident_bytes=16 * n * n * model.coefficients.dtype.itemsize)
        self.gap_tol = gap_tol
        self.residual_tol = residual_tol
        self.coordinates = model.coordinates
        a, b, stationary = jax.jit(self._blocks)(self.coordinates, model.coefficients)
        if not bool(stationary):
            raise ValueError("The SCF reference is not stationary.")
        config = EigenSolverConfig(method="dense", nroots=n, atol=residual_tol, max_dense=max_dense)
        self.spectrum = solve_stable_rpa(a, b, config=config)
        if not bool(self.spectrum.stable & jnp.all(self.spectrum.converged)):
            raise ValueError("A stable and converged full RPA spectrum is required.")
        # Only full parent A+B gives the orbital Hessian. With an approximate
        # transition kernel, solve the parent SCF residual implicitly instead.
        self._factor = None if self.options.minimal else jnp.linalg.cholesky(4 * (a + b))
        self._prepare = jax.jit(self._linearization)
        self._product = jax.jit(self._hvp)
        self._mixed_product = jax.jit(self._mixed)

    def _action(self, coords, coeff, factor=None):
        state, inputs = self.model.solve_with_inputs(coords, solution=coeff, orbital_cholesky=factor)
        reference = _transition_reference(
            self.model, state, inputs, self.nocc, coords, self.functional, self.options)
        return state, gen_tdhf_vind(reference, self.functional, response_kernel_options=self.options)

    def _blocks(self, coords, coeff):
        state, op = self._action(coords, coeff)
        n = op.delta_eps.size
        rows = op(jnp.eye(n, 2 * n, dtype=coords.dtype))
        return rows[:, :n].T, -rows[:, n:].T, state.stationary

    def _targets(self, weights):
        return RPAEnergyResponse.from_result(self.spectrum, weights,
            gap_tol=self.gap_tol, residual_tol=self.residual_tol)

    def _local(self, coords, coeff, factor, targets, order):
        state, op = self._action(coords, coeff, factor)
        gaps = targets.local_energies(op(targets.rows), order=order)
        values = jnp.concatenate((state.total_energy[None], gaps))
        return jnp.where(state.stationary, values, jnp.nan)

    def _linearization(self, coords, coeff, factor, targets):
        return jax.vjp(lambda r: self._local(r, coeff, factor, targets, 1), coords)

    def linearize(self, weights):
        """Return [E0, weighted gaps] and a reusable nuclear-coordinate VJP.

        A scalar loss can supply its cotangent directly to this pullback.
        The pullback returns a one-element tuple as in jax.vjp.
        """
        return self._prepare(self.coordinates, self.model.coefficients, self._factor,
                             self._targets(weights))

    def derivatives(self, weights, *, batch_size=4):
        """Evaluate ground and gap gradients (Ha/bohr) from one linearization.

        Batch independent adjoints to reuse direct shell integrals. Use
        batch_size=1 to minimize peak memory for large response spaces.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        values, pull = self.linearize(weights)
        gradients = _all_gradients(pull, jnp.eye(values.size, dtype=values.dtype),
                                   min(batch_size, values.size))
        _check(values, gradients)
        return values, gradients

    def _hvp(self, coords, coeff, factor, targets, direction):
        def total(r):
            values = self._local(r, coeff, factor, targets, 2)
            return values[0] * targets.weights.sum() + values[1]

        return jax.jvp(jax.value_and_grad(total), (coords,), (direction,))

    def total_hessian_vector(self, weights, direction):
        """Return H v for a fixed weighted sum of total excited-state energies."""
        direction = jnp.asarray(direction)
        if (direction.shape != self.coordinates.shape or jnp.iscomplexobj(direction)
                or not np.isfinite(direction).all()):
            raise ValueError("A finite real nuclear direction of shape (natom, 3) is required.")
        if np.ndim(weights) != 1:
            raise ValueError("Supply one weight vector for a Hessian-vector product.")
        targets = self._targets(np.asarray(weights)[None, :])
        (value, gradient), (_, product) = self._product(
            self.coordinates, self.model.coefficients, self._factor, targets,
            direction.astype(self.coordinates.dtype))
        _check(value, gradient, product)
        return product

    def _mixed(self, coords, coeff, factor, targets, u, v):
        def totals(r):
            values = self._local(r, coeff, factor, targets, 2)
            return values[0] * targets.weights.sum(axis=1) + values[1:]

        def first(r):
            return jax.jvp(totals, (r,), (u,))[1]

        return jax.jvp(first, (coords,), (v,))[1]

    def total_hessians(self, weights, *, use_translation=False):
        """Compute all requested Cartesian Hessians in Ha/bohr² at this anchor.

        Each pair of coordinate directions is shared across the full set of
        target energies. Two forward derivatives avoid a separate transpose
        for each output. Only the upper triangle is evaluated. This mode
        targets many states of small molecules. For a single state or just
        a few directions, prefer total_hessian_vector.

        For an isolated molecule with co-moving AOs and grid, use_translation
        reconstructs the last atom's three rows and columns from the zero
        translation sums. Leave it off to test the sums independently.
        """
        targets = self._targets(weights)
        size = self.coordinates.size
        n = size - 3 if use_translation and size > 3 else size
        axes = jnp.eye(n, size, dtype=self.coordinates.dtype).reshape(n, *self.coordinates.shape)
        out = np.empty((targets.weights.shape[0], n, n))
        # Stream pairs so the number of live integral and grid workspaces
        # does not grow with the number of direction pairs.
        for i, j in zip(*np.triu_indices(n)):
            values = self._mixed_product(self.coordinates, self.model.coefficients,
                                         self._factor, targets, axes[i], axes[j])
            _check(values)
            out[:, i, j] = out[:, j, i] = np.asarray(values)
        if n != size:
            # For each Cartesian axis d/dR_last = -sum_{a != last} d/dR_a.
            last_columns = -out.reshape(len(out), n, -1, 3).sum(axis=2)
            top = np.concatenate((out, last_columns), axis=2)
            last_rows = -top.reshape(len(out), -1, 3, size).sum(axis=1)
            out = np.concatenate((top, last_rows), axis=1)
        return jnp.asarray(out)


@partial(jax.jit, static_argnums=(2,))
def _all_gradients(pull, rows, batch_size):
    return jax.lax.map(lambda w: pull(w)[0], rows, batch_size=batch_size)


def _check(*values):
    if not all(np.isfinite(v).all() for v in values):
        raise RuntimeError("TD energy or relaxed response failed. Check the SCF and linear residuals.")
