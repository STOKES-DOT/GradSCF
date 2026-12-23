"""Small molecular GW/BSE geometry maps using GradSCF's existing methods."""
from dataclasses import replace
from functools import cached_property
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from gradscf import bse, gw, scf
from gradscf._memory import array_device, resolve_memory_mb, tree_storage_bytes, workspace_bytes
from ._gw_geometry import geometry_auxiliary, geometry_factors, geometry_source
from gradscf.gw._continuation import check_steps
from gradscf.gw._iterations import diis_history
from gradscf.gw._wac import resolve as resolve_wac
from gradscf.gw import conventional
from gradscf.gw.integrals import prepare_restricted
from gradscf.gw.outer_response import occupation_gap
from gradscf.gw.g0w0 import (
    _graphical_batch, _mo_factors, _prepare_unrestricted, _requested_orbitals,
    _validate_qp_controls, _window_indices,
)
from gradscf.solvers import EigenResponseConfig, EigenSolverConfig, solve_hermitian
from .molecular_response import MolecularEnergy, _ElectronicSeed
from ._ro_gw_response import MolecularROGW

__all__ = ["MolecularGW", "MolecularROGW", "bse_nac_problem"]


def _canonical(c, f, density, metric, nocc, occupancy):
    """Canonicalize one spatial or spin frame with differentiable eigenpairs."""
    h = c.T @ f @ c
    orbitals = solve_hermitian(.5*(h+h.T),
        config=EigenSolverConfig(method="dense", nroots=c.shape[1], atol=1e-10),
        response=EigenResponseConfig(target="eigenpairs"))
    c = c @ orbitals.vectors
    expected = jnp.diag(jnp.where(jnp.arange(c.shape[1]) < nocc, occupancy, 0.))
    error = c.T @ metric @ density @ metric @ c - expected
    valid = jnp.all(orbitals.response_valid) & (jnp.max(jnp.abs(error)) < 1e-8)
    return orbitals.values, c, valid


def _qp_guess(seed, levels, overlap, nocc, windows):
    """Move QP corrections between isolated MO frames, or start at the new MF.

    Old MOs index rows. A unique match above 0.9 in every row and column
    suffices for a signed permutation. Reject mixed blocks and any change of
    occupations or G/W/QP windows. The implicit GW residual stays unchanged.
    """
    from_previous = jnp.abs(overlap) >= .9
    ok = seed.valid & jnp.all(jnp.isfinite(overlap))
    ok &= jnp.all(from_previous.sum(-1) == 1) & jnp.all(from_previous.sum(-2) == 1)
    order = jnp.argmax(from_previous, axis=-2)
    indices = np.arange(levels.shape[-1])
    occupied = indices < np.asarray(nocc)[..., None]
    ok &= jnp.all(jnp.take_along_axis(jnp.asarray(occupied), order, axis=-1) == occupied)
    for ids in windows.values():
        if 0 < len(ids) < indices.size:
            member = jnp.asarray(np.isin(indices, ids))
            ok &= jnp.all(member[order] == member)
    computed = jnp.asarray(np.isin(indices, windows["orbs"]))
    delta = jnp.take_along_axis(seed.qp_energy - seed.mf_energy, order, axis=-1)
    guess = levels + jnp.where(computed, delta, 0.)
    return jax.lax.stop_gradient(jnp.where(ok & (occupation_gap(guess, nocc) > 0), guess, levels))


def _screening_anchor(state, coordinates, previous):
    """Stop the numerical inverse and refresh it after accumulated nuclear motion."""
    from jax.scipy.linalg import cho_solve
    coords = jax.lax.stop_gradient(coordinates)

    def build():
        lower = state.numerical_factor()
        eye = jnp.eye(state.naux, dtype=lower.dtype)
        return coords, cho_solve((lower, True), eye)

    if previous is None:
        return build()
    origin, inverse = previous
    # This threshold (bohr) controls cost only. Each solve independently
    # checks the current dielectric, including the differentiated RHS.
    displacement = jnp.max(jnp.linalg.norm(coords-origin, axis=-1))
    refresh = ~(displacement <= .025) | ~jnp.all(jnp.isfinite(inverse))
    # Do not speculatively rebuild every anchor when vmap batches the paths.
    return jax.lax.while_loop(lambda s: s[0], lambda _: (False, build()),
                              (refresh, previous))[1]


class MolecularGW:
    """Real RHF/RKS or UHF/UKS molecular GW, with moving native inputs.

    Coordinates are in bohr and energies in Hartree. All AO integrals, the
    metric, KS orbitals, QP roots and screening are rebuilt inside the map.
    Canonical MO roots must be isolated; orbital crossings are not assigned
    individual derivatives. Reuse the actual four-center AO source by default.
    With auxbasis, only post-SCF GW/BSE uses RI. The auxiliary Coulomb metric
    must have full rank and all primitive parameters must stay fixed. Without
    auxbasis, UGW and Matsubara scGW also use four-center interactions
    directly. Unrestricted G0W0, evGW0 and evGW share charge screening,
    keep separate spin spectra, and require singlet=None for spin BSE.

    evGW0 holds W0 fixed only during its QP iteration. W0 still depends on the
    geometry. evGW updates both G and W. Both use the existing outer implicit
    response; neither differentiates the numerical fixed-point trajectory.
    ``max_cycle`` and ``damp`` control that trajectory; ``conv_tol`` controls
    the converged outer root (default 1e-10). It is separate from G0W0's inner
    ``qp_tol`` and the unchanged 1e-10 implicit linear-response tolerance.
    A QP residue is a local frequency derivative, not an EOM Dyson weight.
    Use frequency="poles" to evaluate analytic on-shell evGW or evGW0
    with a single self-energy width eta. The standard pole iteration defaults
    to a DIIS history of eight.

    qsGW and finite-T Matsubara scGW use the KS frame to initialize their full
    implicit self-consistency. scGW returns an SCGWResult with no QP poles;
    beta/mixing replace real-axis eta and outer damping. Its total energy uses
    bare nuclear repulsion, without the starting DFT dispersion correction.
    max_memory bounds known preparation and CD/qsGW arrays, not arbitrary AD,
    compiler residency or the scGW/BSE working arrays. Original full/LR ERIs need
    CPU placement; the moving reference otherwise follows MolecularEnergy.
    """

    def __init__(self, mf, *, method="g0w0", nw=100, eta=None, qp_solver=None, qp_tol=1e-11,
                 auxbasis=None, factor_tolerance=1e-12, orbs=None, g_orbitals=None,
                 screening_occupied=None, screening_virtual=None, qp_initial=None,
                 max_cycle=100, conv_tol=1e-10, damp=.3, diis_space=None, beta=20., mixing=.5,
                 jk_backend=None, max_memory=None, forward="minimize",
                 qp_policy="nearest_on_shell", qp_scan=None, retarded_config=None,
                 response_preconditioner=False, continuation_steps=0,
                 continuation_method="coupling", continuation_eta=None, ev_solver="standard",
                 broadening="cd", frequency=None, wac=None):
        ndim = jnp.ndim(mf.mo_coeff)
        if ndim not in (2, 3) or jnp.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("Use a real restricted or collinear unrestricted reference.")
        self.unrestricted = ndim == 3
        if not self.unrestricted and np.any(np.asarray(mf.mo_occ) == 1):
            raise ValueError("Use MolecularROGW for a common-orbital ROHF/ROKS reference.")
        method = str(method).lower()
        self.frequency = frequency
        self.wac = resolve_wac(frequency, wac, method)
        if method not in {"g0w0", "evgw0", "evgw", "qsgw", "scgw"}:
            raise ValueError("Choose g0w0, evgw0, evgw, qsgw or scgw.")
        if self.unrestricted:
            if method not in {"g0w0", "evgw0", "evgw"}:
                raise NotImplementedError("UGW geometry supports g0w0, evgw0 and evgw")
            if any(x is not None for x in (g_orbitals, screening_occupied, screening_virtual)):
                raise NotImplementedError("UGW geometry requires full internal spin windows")
            if continuation_steps:
                raise NotImplementedError("Unrestricted evGW geometry does not support continuation")
        if not np.isfinite(conv_tol) or conv_tol <= 0:
            raise ValueError("conv_tol must be finite and positive.")
        if method == "g0w0" and conv_tol != 1e-10:
            raise ValueError("G0W0 has no outer conv_tol; configure its inner qp_tol instead.")
        self.eta = None if method == "scgw" else (1e-5 if eta is None else eta)
        self.qp_solver = _validate_qp_controls(qp_solver, qp_policy, qp_scan,
                                               method=method, eta=self.eta, qp_initial=qp_initial)
        check_steps(continuation_steps, continuation_method, continuation_eta)
        if continuation_steps and method not in {"evgw", "evgw0", "qsgw"}:
            raise ValueError("continuation_steps requires evGW, evGW0 or qsGW")
        if continuation_steps and qp_initial is not None:
            raise ValueError("continuation_steps is incompatible with qp_initial")
        if ev_solver != "standard" and method not in {"evgw", "evgw0"}:
            raise ValueError("ev_solver requires evGW or evGW0")
        if broadening != "cd":
            if method not in {"evgw", "evgw0"}:
                raise ValueError("Spectral broadening requires evGW or evGW0")
            from gradscf.gw.evgw import _width_layout
            retarded_config = _width_layout(broadening, self.eta, retarded_config, continuation_eta)
        self.broadening = broadening
        self.ev_solver = ev_solver
        self.continuation_steps = continuation_steps
        self.continuation_method = continuation_method
        self.continuation_eta = continuation_eta
        if type(response_preconditioner) is not bool:
            raise TypeError("response_preconditioner must be boolean")
        if response_preconditioner and method not in {"evgw", "evgw0", "qsgw"}:
            raise ValueError("Response preconditioning requires evGW, evGW0 or qsGW")
        self.response_preconditioner = response_preconditioner
        if method == "g0w0" and diis_space:
            raise ValueError("G0W0 has no outer DIIS iteration.")
        if not np.isfinite(factor_tolerance) or factor_tolerance <= 0:
            raise ValueError("The factor truncation tolerance must be positive and finite.")
        windows = dict(orbs=orbs, g_orbitals=g_orbitals,
                       screening_occupied=screening_occupied, screening_virtual=screening_virtual)
        if method in {"qsgw", "scgw"}:
            if any(value is not None for value in windows.values()):
                raise ValueError("qsGW/scGW require the complete orbital space.")
            if qp_initial is not None or qp_tol != 1e-11:
                raise ValueError("qsGW/scGW do not use diagonal-QP seeds or qp_tol.")
        if method == "scgw":
            if diis_space or retarded_config is not None:
                raise ValueError("Matsubara scGW does not use DIIS or retarded screening.")
            if eta is not None or damp != .3:
                raise ValueError("Matsubara scGW uses beta/mixing, not eta/damp.")
        elif beta != 20. or mixing != .5:
            raise ValueError("beta and mixing configure only Matsubara scGW.")
        self.max_memory = resolve_memory_mb(max_memory, mf)
        self.reference = MolecularEnergy(mf, gradient_tolerance=1e-10, jk_backend=jk_backend,
                                         max_memory=self.max_memory, forward=forward)
        self.coordinates = self.reference.coordinates
        self._cpu_reference = getattr(array_device(mf.mo_coeff), "platform", None) == "cpu"
        self.method, self.nw = method, nw
        self.beta, self.mixing = beta, mixing
        self.qp_policy, self.qp_scan = qp_policy, qp_scan
        self.retarded_config = (retarded_config if retarded_config is not None else
                                 _graphical_batch(self.qp_solver, mf.mo_coeff, None))
        self.qp_initial = qp_initial
        self.qp_tol = qp_tol
        self.max_cycle, self.damp = max_cycle, damp
        self.conv_tol = float(conv_tol)
        self.diis_space = diis_history(frequency, ev_solver, diis_space)
        self.nmo = mf.mo_coeff.shape[-1]
        self.nocc = (tuple(int(x.sum()) for x in self.reference.occupations)
                     if self.unrestricted else int(np.count_nonzero(np.asarray(mf.mo_occ))))
        self.factor_tolerance = factor_tolerance
        self.auxiliary = geometry_auxiliary(mf, self.reference, auxbasis)
        self.windows = dict(orbs=_requested_orbitals(orbs, self.nmo))
        if not self.unrestricted:
            self.windows.update(
                g_orbitals=_window_indices(g_orbitals, range(self.nmo), "g_orbitals"),
                screening_occupied=_window_indices(screening_occupied, range(self.nocc), "screening_occupied"),
                screening_virtual=_window_indices(screening_virtual, range(self.nocc, self.nmo), "screening_virtual"))
        self.outer_response = scf.SCFDifferentiationConfig(tolerance=1e-10, max_iter=100, restart=40)

    def _prepare(self, coordinates, *, with_energy=False, seed=None):
        if seed is not None:
            # GW stores canonical order. Restore the caller's SCF occupation labels.
            occ = self.reference.occupations
            if not self.unrestricted:
                occ = occ[0]
            if np.any(np.diff(occ) > 0):
                inverse = np.argsort(np.argsort(-occ, kind="stable"))
                seed = seed._replace(coefficients=jnp.take_along_axis(
                    seed.coefficients, jnp.asarray(inverse)[..., None, :], axis=-1))
        state, inputs = self.reference.solve_with_inputs(coordinates, seed=seed)
        metric = inputs["overlap"]
        density = state.density_matrix.sum(axis=0)
        diagonal = self.method in {"g0w0", "evgw0", "evgw"}
        if self.unrestricted:
            fock = state.fock_matrix
            frames = [_canonical(c, f, d, metric, n, 1.) for c, f, d, n in zip(
                state.mo_coeff, fock, state.density_matrix, self.nocc, strict=True)]
            levels, coefficients, valid = map(jnp.stack, zip(*frames))
        else:
            fock = state.fock_matrix.mean(axis=0)
            levels, coefficients, valid = _canonical(
                state.mo_coeff, fock, density, metric, self.nocc, 2.)
        reference_valid = state.stationary & jnp.all(valid)
        owners = (self.reference._memory_inputs(), coordinates, seed, state, inputs,
                  levels, coefficients, fock, density)
        reserved = tree_storage_bytes(*owners)
        available = workspace_bytes(self.max_memory, resident_bytes=reserved,
                                    device=array_device(coordinates))
        needs_factors = self.auxiliary is not None
        source = geometry_source(inputs, cache_small=self._cpu_reference and not needs_factors,
                                 available=available)
        common = dict(mo_energy=levels, mo_coeff=coefficients, nocc=self.nocc,
                      hcore_matrix=inputs["hcore"], nw=self.nw)
        if diagonal:
            common.update(fock_matrix=fock, density_matrix=state.density_matrix if self.unrestricted
                          else density, eta=self.eta, **self.windows)

        factors = None
        if needs_factors:
            factors = geometry_factors(self.reference, coordinates, inputs, coefficients,
                self.auxiliary, max_memory=self.max_memory, reserved_bytes=reserved,
                tol=self.factor_tolerance, packed=diagonal and not self.unrestricted)
        if factors is None:
            common.update(source)
        elif diagonal:
            # Subtract the actual SCF Hartree contribution even if the
            # post-SCF auxiliary basis differs from the reference J/K.
            extra = tree_storage_bytes(*owners, factors, exclude=(source, density))
            j = conventional._coulomb(source, density, self.max_memory, reserved_bytes=extra)
            common.update(v_mf_matrix=fock-inputs["hcore"]-j)
        else:
            common["df_factors"] = factors

        if self.method == "scgw":
            common["nuclear_repulsion"] = inputs["nuclear_repulsion"]
            if factors is None:
                common.update(max_memory=self.max_memory,
                              reserved_bytes=tree_storage_bytes(*owners, exclude=(common,)))
        else:
            extra = tree_storage_bytes(*owners, exclude=(common,))
            common.update(max_memory=self.max_memory, retarded_config=self.retarded_config,
                          reserved_bytes=extra)
            grid_size = None if self.frequency == "poles" else self.nw
            if self.unrestricted:
                common["df_factors"] = factors
                common["_preparation"] = _prepare_unrestricted(
                    **{k: v for k, v in common.items() if k not in ("eta", "nw")}, nw=grid_size)["_preparation"]
            elif diagonal:
                # One live AO-to-MO preparation per geometry, shared with BSE.
                prep = dict(nocc=self.nocc, nw=grid_size, fock=fock, hcore=inputs["hcore"],
                            density=density, max_memory=self.max_memory, reserved_bytes=extra,
                            retarded_config=self.retarded_config)
                if factors is None:
                    data = conventional.prepare(coefficients, levels, source=source,
                        orbs=self.windows["orbs"], gi=self.windows["g_orbitals"],
                        oi=self.windows["screening_occupied"], va=self.windows["screening_virtual"],
                        config=None, v_mf=None, **prep)
                else:
                    data = prepare_restricted(factors, coefficients, levels,
                        v_mf=common["v_mf_matrix"], **self.windows, **prep)
                common["_preparation"] = data
        if self.wac is not None:
            common["wac"] = self.wac
        if with_energy:
            return common, reference_valid, factors, state.total_energy
        return common, reference_valid, factors

    def _ev_settings(self):
        settings = dict(update_w=self.method == "evgw", ev_solver=self.ev_solver,
                        broadening=self.broadening, response_preconditioner=self.response_preconditioner,
                        max_iter=self.max_cycle, tol=self.conv_tol, damping=self.damp,
                        diis_space=self.diis_space, differentiation=self.outer_response)
        if self.frequency == "poles":
            settings["frequency"] = self.frequency
        return settings

    @cached_property
    def _cross_overlap(self):
        from .molecular_ep import _cross_overlap_fn
        ref = self.reference
        return _cross_overlap_fn(ref.plan.topology, ref.parameters, ref.owners, integral_device=ref.integral_device)

    def track(self, start, target, *, initial_guess=None, **controls):
        """Track evGW along a straight segment in Bohr, matching moving AO frames."""
        if self.frequency == "poles":
            raise ValueError("Geometry tracking requires a CD frequency backend")
        if self.method not in {"evgw", "evgw0"} or self.continuation_steps:
            raise ValueError("Geometry tracking requires evGW or evGW0 without coupling continuation")

        def prepare(point):
            data, valid, _ = self._prepare(point)
            if not bool(valid):
                raise ArithmeticError("Invalid stationary reference or unresolved canonical orbitals")
            data.pop("nocc")
            return data

        return gw.track_evgw(prepare, start, target, nocc=self.nocc, cross_overlap=self._cross_overlap,
            initial_guess=self.qp_initial if initial_guess is None else initial_guess,
            **self._ev_settings(), **controls)

    def _can_seed_qp(self, initial_guess):
        # Adaptive and WAC drivers own their cold predictors. Explicit branch
        # seeds and continuation also take precedence over trajectory history.
        return (self.method in {"evgw0", "evgw"} and self.ev_solver == "standard"
                and self.wac is None and not self.continuation_steps
                and self.qp_initial is None and initial_guess is None)

    def _solve(self, coordinates, *, initial_guess=None, previous=None):
        if initial_guess is not None and self.method not in {"evgw", "evgw0"}:
            raise ValueError("initial_guess requires evGW or evGW0")
        common, reference_valid, factors, e0 = self._prepare(coordinates, with_energy=True, seed=previous)
        previous_overlap = None
        if (previous is not None and previous.screening is not None and
                self.frequency != "poles" and self.method in {"evgw0", "evgw", "g0w0"}):
            data = common["_preparation"]
            if data["plan"].ri_panel_size:
                common["_preparation"] = dict(data, ri_inverse=previous.screening[1])
        if self.continuation_steps:
            common.update(continuation_steps=self.continuation_steps,
                          continuation_method=self.continuation_method,
                          continuation_eta=self.continuation_eta)
        if self.method == "g0w0":
            driver = gw.g0w0_cd_unrestricted if self.unrestricted else gw.g0w0_cd_restricted
            result = driver(**common, qp_policy=self.qp_policy, qp_scan=self.qp_scan,
                            qp_solver=self.qp_solver, qp_initial=self.qp_initial, qp_tol=self.qp_tol)
        elif self.method in {"evgw0", "evgw"}:
            driver = gw.evgw_cd_unrestricted if self.unrestricted else gw.evgw_cd_restricted
            seed = self.qp_initial if initial_guess is None else initial_guess
            if (previous is not None and previous.qp_energy is not None
                    and self._can_seed_qp(initial_guess)):
                left, right, bra, ket = jax.tree.map(jax.lax.stop_gradient, (
                    previous.coordinates, coordinates, previous.coefficients, common["mo_coeff"]))
                previous_overlap = bra.swapaxes(-1, -2) @ self._cross_overlap(left, right) @ ket
                seed = _qp_guess(previous, common["mo_energy"], previous_overlap, self.nocc, self.windows)
            result = driver(**common, **self._ev_settings(), initial_guess=seed)
        elif self.method == "qsgw":
            result = gw.qsgw_cd_restricted(**common, eta=self.eta,
                max_iter=self.max_cycle, tol=self.conv_tol, tol_density=self.conv_tol, damping=self.damp,
                diis_space=self.diis_space, response_preconditioner=self.response_preconditioner,
                differentiation=self.outer_response)
            result = replace(result, qp_computed_mask=jnp.ones(self.nmo, dtype=bool),
                converged_mask=jnp.full(self.nmo, result.converged, dtype=bool),
                g_orbitals=tuple(range(self.nmo)), screening_occupied=tuple(range(self.nocc)),
                screening_virtual=tuple(range(self.nocc, self.nmo)))
        else:
            result = gw.scgw_matsubara_restricted(**common, beta=self.beta, mixing=self.mixing,
                max_iter=self.max_cycle, tol=self.conv_tol, particle_tol=1e-12,
                differentiation=self.outer_response)
            result = replace(result, converged=result.converged & reference_valid,
                total_energy=jnp.where(reference_valid, result.total_energy, jnp.nan),
                density_matrix=jnp.where(reference_valid, result.density_matrix, jnp.nan),
                chemical_potential=jnp.where(reference_valid, result.chemical_potential, jnp.nan))
            return result, None
        # Preserve the GW driver's per-level diagnostics on numerical failure.
        # The result's masks certify QP convergence; its implicit rule rejects
        # derivatives of failed roots. An invalid KS frame invalidates all levels.
        result = replace(result, mo_energy=jnp.where(reference_valid, result.mo_energy, jnp.nan),
                          converged=result.converged & reference_valid,
                          converged_mask=result.converged_mask & reference_valid)
        return result, (common, factors, e0, previous_overlap)

    def pole_seeds(self, coordinates=None, *, max_dense=2048, solver="dense"):
        """Host-only eta=0 largest-weight seeds for the full G0W0 orbital space.

        Native KS and the existing direct-RPA pole expansion provide the
        model. The default dense solver returns isolated spectral groups.
        With solver="secular", rank the dominant central weight directly.
        max_dense still bounds the upstream RPA dimension in this mode.
        Use the resulting seeds in the finite-eta CD solve and check its actual
        roots/residues. The seed selector itself is not differentiated and does
        not certify finite-eta global maximum weight or geometric continuity.
        Partial G/W windows are deliberately excluded from this small adapter.
        """
        from gradscf.gw.branches import pole_seeds
        from gradscf.gw.poles import rpa_pole_expansion, transition_poles

        if self.unrestricted:
            raise NotImplementedError("pole_seeds requires a restricted orbital spectrum")
        if self.method == "scgw":
            raise NotImplementedError("Matsubara scGW supplies no QP poles for starting-branch seeds.")
        coordinates = self.coordinates if coordinates is None else coordinates
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(coordinates)):
            raise TypeError("Molecular pole seeds are host-only; build them outside JIT and AD")
        if self.method != "g0w0":
            raise NotImplementedError("This seed adapter currently constructs G0W0 starting branches")
        allowed = dict(orbs=tuple(range(self.nmo)), g_orbitals=tuple(range(self.nmo)),
                       screening_occupied=tuple(range(self.nocc)),
                       screening_virtual=tuple(range(self.nocc, self.nmo)))
        if any(value is not None and tuple(value) != allowed[name] for name, value in self.windows.items()):
            raise NotImplementedError("Molecular pole seeds currently require the full G/W/QP windows")
        if solver not in ("dense", "secular"):
            raise ValueError("Pole seed solver must be dense or secular")
        transitions = self.nocc*(self.nmo-self.nocc)
        dimension = transitions if solver == "secular" else 1+transitions*self.nmo
        if dimension > max_dense:
            raise ValueError(f"Pole seed dimension {dimension} exceeds max_dense={max_dense}")
        inputs, valid, _ = self._prepare(jnp.asarray(coordinates))
        if not bool(valid):
            raise RuntimeError("Converge an isolated canonical Aufbau KS reference before making seeds")
        data = inputs["_preparation"]
        e = inputs["mo_energy"]
        workspace_bytes(self.max_memory, device=array_device(e),
            resident_bytes=tree_storage_bytes(inputs) +
            8 * (8*transitions**2 + 4*transitions*self.nmo**2))
        if "vertices" in data:
            v = data["vertices"]
            poles, couplings = rpa_pole_expansion(e, v["b_ov"], v["b_pm"])
        else:
            gap = (e[None, self.nocc:]-e[:self.nocc, None]).ravel()
            pair = data["right"].transpose(1, 0, 2).reshape(transitions, -1)
            poles, couplings = transition_poles(gap, data["matrix"], pair)
            couplings = couplings.reshape(transitions, self.nmo, self.nmo)
        args = (e+data["delta_v"], e, self.nocc, poles, couplings)
        if solver == "secular":
            return gw.dominant_pole_seeds(*args, max_memory=self.max_memory)
        return pole_seeds(*args, max_dense=max_dense)

    def __call__(self, coordinates, *, initial_guess=None):
        """Evaluate the live endpoint. An evGW seed overrides the constructor default."""
        return self._solve(coordinates, initial_guess=initial_guess)[0]

    def _optical_space(self, occupied, virtual):
        if self.method == "scgw":
            raise NotImplementedError("Matsubara scGW has no QP poles for a static optical/BSE reference.")
        return bse.make_bse_space(self.nmo, self.nocc, occupied=occupied, virtual=virtual)

    def _bse_inputs(self, coordinates, initial_guess, previous=None):
        """Share moving GW, optical vertices and screening windows across properties."""
        options = {} if initial_guess is None else dict(initial_guess=initial_guess)
        if previous is not None:
            options["previous"] = previous
        result, (inputs, packed, e0, overlap) = self._solve(coordinates, **options)
        full = tuple(range(self.nmo))
        complete = self.windows["orbs"] == self.windows.get("g_orbitals", full) == full
        data = inputs.get("_preparation")
        factors = mo_eri = None
        if self.unrestricted and self.auxiliary is not None:
            if complete:
                factors = jnp.stack([v["b_pm"] for v in data["vertices"]])
            else:
                factors = jnp.stack([_mo_factors(packed, c, max_memory=self.max_memory)
                                     for c in result.mo_coeff])
        elif self.auxiliary is None:
            source = {k: inputs[k] for k in ("eri", "eri_pair_matrix", "direct_basis") if k in inputs}
            if complete and self.unrestricted:
                sw = bse.make_bse_space(self.nmo, self.nocc)
                # Undo the spin multiplicity folded into the CD kernel.
                vertex = data["right"].reshape(2,self.nmo,sw.size,self.nmo)
                source.update(transition_matrix=2*data["matrix"],
                    transition_vertices=jnp.sqrt(2.)*vertex.transpose(0,2,3,1),
                    screening_window=(sw.occupied, sw.virtual))
            elif complete and data is not None:
                source.update(transition_matrix=data["matrix"],
                    transition_vertices=data["right"].transpose(1, 2, 0),
                    screening_window=(self.windows["screening_occupied"], self.windows["screening_virtual"]))
            # Charge any extra GW preparation still live in the caller. The
            # BSE planner already owns the transition matrix and RHS view.
            cached = ((data["matrix"], data["right"])
                      if complete and data is not None and not self.unrestricted else ())
            held = tree_storage_bytes(data, result, exclude=(
                *cached, result.mo_coeff, result.mo_energy, result.screening_energy))
            mo_eri = bse.ConventionalSource(result.mo_coeff, **source, max_memory=self.max_memory,
                                            reserved_bytes=inputs["reserved_bytes"]+held)
        elif complete and data is not None:
            factors = data["vertices"]["b_pm"]
        else:
            # qsGW changes the orbital frame. Partial windows may also
            # require optical columns absent from the original QP request.
            factors = _mo_factors(packed, result.mo_coeff, max_memory=self.max_memory)
        screening = bse.make_bse_space(self.nmo, self.nocc,
            occupied=result.screening_occupied, virtual=result.screening_virtual)
        frame = (inputs["mo_coeff"], inputs["mo_energy"], overlap)
        return result, e0, frame, dict(
            qp_energy=result.mo_energy, screening_energy=result.screening_energy,
            mo_factors=factors, mo_eri=mo_eri, screening_space=screening,
            qp_computed_mask=result.qp_computed_mask, qp_converged_mask=result.converged_mask,
        )

    def optical(self, coordinates, *, config=None, occupied=None, virtual=None, initial_guess=None):
        """Return (GW result, BSE result, moving MO position, excitation space).

        This is a complete dOmega/dR or optical-property geometry map, not a
        definition of a variational GW+BSE total excited-state energy.
        Full BSE and TDA have their separate shared response contracts.
        """
        space = self._optical_space(occupied, virtual)
        result, _, _, inputs = self._bse_inputs(coordinates, initial_guess)
        response = bse.run_bse(space=space, config=config, **inputs)
        moving = replace(self.reference.parameters, centers=coordinates[self.reference.owners],
                         nuclear_coords=coordinates)
        position = self.reference._position_integrals(moving)
        dipole = jnp.einsum("xpq,...pi,...qj->...xij", position, result.mo_coeff, result.mo_coeff)
        return result, response, dipole, space

    def nac_problem(self, *, config, occupied=None, virtual=None, initial_guess=None,
                    _reference_qp=None, reuse_screening=False):
        """Static BSE mode couplings in the moving GW orbital frame (bohr).

        The NAC solver controls root selection. The BSE config specifies the
        kernel, spin and screening. Coordinates move the QP and screening
        spectra as in optical(). The bra frame is held fixed locally, so the
        orbital connection is first order and follows one smooth QP branch.
        Spin-conserving unrestricted calculations require RI and singlet=None.
        For moving direct RI, reuse_screening carries only a numerical inverse.
        Narrow optical windows use checked static refinement. Retarded CD can
        also consume that inverse when its auxiliary panel route is selected.
        Only singlet TDA defines the reference-to-excited singles coupling.
        """
        from gradscf.bse.response import _build_operators
        from gradscf.tools.nac import Operators, OrbitalBasis, Problem

        space = self._optical_space(occupied, virtual)
        if self.unrestricted and self.auxiliary is None:
            raise NotImplementedError("Matrix-free spin BSE couplings require an auxiliary basis")
        if (config.singlet is None) != self.unrestricted:
            raise ValueError("Use singlet=None for unrestricted spin-conserving BSE only")

        basis = OrbitalBasis(self._cross_overlap, self.nocc, space.occupied, space.virtual, config.singlet)

        moving = self.reference.forward != "reference"
        reuse_qp = self._can_seed_qp(initial_guess)
        narrow = False
        recycle = moving and self.auxiliary is not None and (
            config.screening_config is None or config.screening_config.method == "direct")
        if recycle:
            q = self.auxiliary[0].auxiliary.nao
            blocks = space.channels if self.unrestricted else (space,)
            cols = sum(len(s.occupied)**2 + (0 if config.tda else s.size) for s in blocks)
            narrow = all(len(s.occupied) <= min(len(s.virtual), config.block_size) and
                         (config.tda or s.size <= config.block_size) for s in blocks if s.size)
            # Keep at most one stopped matrix per trajectory. Only narrow
            # blocks can amortize refinement against a direct factorization.
            fits = 8*q*q <= min(32 << 20, self.max_memory*1.e6/32)
            minimum = 192 if self._cpu_reference else 384
            recycle = fits and (reuse_screening if reuse_screening is not None
                                else narrow and q >= max(minimum, 32*cols))
        if reuse_screening and not recycle:
            raise ValueError("Screening reuse requires moving direct RI within the memory budget")

        def build(coordinates, seed=None):
            result, e0, frame, inputs = self._bse_inputs(coordinates, initial_guess, seed)
            previous = seed.screening if recycle and seed is not None else None
            predictor = previous[1] if previous is not None and narrow else None
            a, b, valid, _, _, state = _build_operators(
                space=space, config=config, numerical_inverse=predictor, **inputs)
            if _reference_qp is not None:
                # Reject a different endpoint after rebuilding a live facade.
                valid &= jnp.allclose(result.mo_energy, _reference_qp, atol=1.e-6, rtol=0.)
            # Differentiate the ket only, sharing the reference solve for both sides.
            c = result.mo_coeff
            left, bra = jax.tree.map(jax.lax.stop_gradient, (coordinates, c))
            transport = basis.transport(left, bra, coordinates, c)
            # qsGW rotates its output orbitals. Only its input KS orbitals
            # can initialize the next SCF at the same occupation topology.
            coeff, levels, previous_overlap = frame
            next_seed = None
            if moving:
                next_seed = _ElectronicSeed.capture(coordinates, coeff, valid & result.converged,
                    result.mo_energy if reuse_qp else None, levels if reuse_qp else None)
                if recycle:
                    anchor = _screening_anchor(state, coordinates, previous)
                    next_seed = next_seed._replace(screening=anchor)
            return Operators(a, b=b, transport=transport, valid=valid,
                             reference_energy=e0, orbitals=c, seed=next_seed,
                             previous_overlap=previous_overlap)

        return Problem(coordinates=self.coordinates, build=build,
                       kind="tda" if config.tda else "rpa",
                       ground=bool(config.tda and config.singlet), basis=basis,
                       build_seeded=build if moving else None)

    def transition_dipole_response(self, coordinates, *, config=None, state=0,
                                   cotangents=None, batch_size=None, initial_guess=None):
        """Return (GW, BSE, dipole, d_dipole/dR) from a single optical solve.

        The differentiated outputs are Cartesian components of one isolated
        transition, or linear combinations specified by cotangents. The
        remaining states and GW diagnostics are auxiliary outputs. One VJP
        retains the live orbital, screening and moving-integral dependencies
        for every RHS. Set batch_size=1 to trade time for less working memory.
        Coordinates are in bohr. The derivative has shape (nrhs, natom, 3)
        and follows the local phase of the returned transition dipole.
        """
        if not isinstance(state, Integral) or isinstance(state, bool) or state < 0:
            raise ValueError("state must be a nonnegative integer")
        if config is None:
            config = bse.BSEConfig(tda=False, nroots=state + 1, singlet=None if self.unrestricted else True)
        if state >= config.nroots:
            raise ValueError("state must index one of the requested BSE roots")
        if config.gradient_mode != "implicit_eigenvector":
            raise ValueError("Transition dipole derivatives require BSE amplitude response")

        def moments(r):
            qp, excited, dipole, space = self.optical(r, config=config, initial_guess=initial_guess)
            mu = bse.transition_dipoles(excited, dipole, space)[state]
            return mu, (qp, excited)

        mu, (gradient,), (qp, excited) = bse.transition_dipole_response(
            moments, coordinates, cotangents=cotangents, batch_size=batch_size, has_aux=True)
        return qp, excited, mu, gradient


def bse_nac_problem(bs):
    """Local NAC adapter for a molecular BSE backed by a converged GW facade.

    Use explicit GW density fitting or restricted conventional integrals, a
    complete QP spectrum and the GW screening window. A fresh evGW solve is
    seeded at the original solution. Rebuilt QP levels must agree to 1e-6 Ha.
    For independent branch control construct MolecularGW.nac_problem directly.
    """
    if not isinstance(bs, bse.BSE) or not isinstance(bs.source, (gw.GW, gw.UGW)):
        raise TypeError("BSE couplings require a live molecular GW or UGW source")
    source = bs.source
    if source.method not in ("g0w0", "evgw0", "evgw"):
        raise NotImplementedError("The BSE facade adapter supports G0W0, evGW0 and evGW")
    if bs.result is None:
        source.state_signature()
    elif bs._key() != bs._state_key or not np.all(bs.result.converged & bs.result.stable):
        raise RuntimeError("BSE source or settings changed or roots are unstable; rerun BSE")
    result = source.result
    if not result.converged or not np.all(result.qp_computed_mask):
        raise ValueError("BSE couplings require a converged full QP spectrum")
    if source.auxbasis is None and not source._conventional:
        raise NotImplementedError("Select an explicit GW density_fit(auxbasis) or conventional()")
    if bs.matrix_free is not None and not (
            bs.matrix_free is True and source._conventional and bs.solver == "davidson"):
        raise NotImplementedError("Explicit matrix_free must be True with conventional GW and Davidson")
    if (source.screening_config is not None or source.drpa_rank is not None
            or getattr(source, "iw_time_grid", None) is not None
            or getattr(source, "continuation_steps", 0) or getattr(source, "_streamed_ri", False)
            or bs.screening_occupied is not None or bs.screening_virtual is not None):
        raise NotImplementedError("Use standard GW screening and its default BSE screening window")

    options = dict(method=source.method, nw=source.nw, eta=source.eta, auxbasis=source.auxbasis,
                   max_memory=source.max_memory, retarded_config=source.retarded_config,
                   frequency=source.frequency, wac=source.wac)
    if isinstance(source, gw.GW):
        options.update(g_orbitals=source.g_orbitals, screening_occupied=source.screening_occupied,
                       screening_virtual=source.screening_virtual)
    if source.method == "g0w0":
        options.update(qp_solver=source.qp_solver, qp_policy=source.qp_policy,
                       qp_scan=source.qp_scan, qp_tol=1.e-6)  # Match the facade G0W0 tolerance.
    else:
        options.update(qp_initial=result.mo_energy, ev_solver=source.ev_solver,
                       max_cycle=source.max_cycle, conv_tol=source.conv_tol, damp=source.damp,
                       diis_space=source.diis_space, broadening=source.broadening)
    return MolecularGW(source._scf, **options).nac_problem(
        config=bs._config(), occupied=bs.occupied, virtual=bs.virtual, _reference_qp=result.mo_energy,
    )
