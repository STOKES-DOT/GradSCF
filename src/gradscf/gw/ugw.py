"""PySCF-style unrestricted GW facade.

References
----------
- L. Hedin, Phys. Rev. 139, A796 (1965). DOI:10.1103/PhysRev.139.A796
- T. Zhu and G. K.-L. Chan, J. Chem. Theory Comput. 14, 4856 (2018).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
import weakref

from gradscf.io._hooks import recorded
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.integrals.molecular.factorization import eri_pair_matrix_to_df_factors
from .._memory import array_device, tree_storage_bytes, workspace_bytes
from ..scf.reference import as_reference, reference_state_signature, _array_signature
from .evgw import _compiled_uev, _adaptive_driver, evgw_cd_unrestricted
from .g0w0 import (
    g0w0_cd_unrestricted, _mo_factors, _requested_orbitals, _validate_drpa_rank, _validate_qp_controls,
)
from ._iterations import diis_history, evgw_options, progress_options, run_driver
from ._wac import resolve as resolve_wac
from .qp import SecularPath, resolve_qp_method


class UGW:
    """Spin-unrestricted G0W0/evGW/evGW0 from HF or complete KS states.

    Parameters
    ----------
    mf:
        A converged :class:`gradscf.dft.UKS` facade object.  The
        unrestricted reference (``mf.reference``) supplies spin-resolved
        orbital energies/coefficients, densities and ``h1e``.
    frequency, wac:
        Use frequency="cd-wac" for a screened-interaction fit or supply
        a WAC configuration. Use frequency="poles" for analytic on-shell
        evGW or evGW0 with a single pole width eta. Ordinary CD is the default.
    diis_space:
        Standard analytic pole iterations default to a DIIS history of eight.
        Zero disables DIIS. Adaptive iterations manage their own history.
    nw, eta:
        Imaginary-grid size and broadening.
    broadening:
        Molecular evGW and evGW0 accept "cd" (default) or "spectral" for a
        single finite width on the self-energy poles.
    ev_solver:
        "standard" uses the ordinary iteration. "adaptive" predicts both
        spin spectra together and corrects the full evGW or evGW0 CD residual.
    qp_policy, qp_scan:
        G0W0 branch selection and optional targeted ``QPScan``, as in
        :func:`g0w0_cd_unrestricted`. The iterative method remains ``qp_solver``.
    max_memory, screening_config:
        Inherited decimal-MB G0W0 budget and optional shared GMRES config.
        Omit the config for dense screening. density_fit(auxbasis) supplies
        independent fixed-geometry RI without replacing the SCF state.
    """

    def __init__(self, mf, *, nw: int = 100, eta: float = 1e-3, qp_solver=None,
                 qp_policy="nearest_on_shell", qp_scan=None,
                 method="g0w0", max_cycle=20, conv_tol=1e-6, damp=0., ev_solver="standard", broadening="cd",
                 max_memory=None, screening_config=None, retarded_config=None,
                 drpa_rank: int | tuple[int, ...] | None = None,
                 frequency=None, wac=None, diis_space=None):
        if getattr(mf, "mo_energy", None) is None:
            raise RuntimeError("UGW requires a converged mean-field object; call mf.kernel() first.")
        self.qp_policy, self.qp_scan = qp_policy, qp_scan
        self.drpa_rank = drpa_rank
        self.ev_solver = ev_solver
        self.broadening = broadening
        self.method, self.max_cycle, self.conv_tol, self.damp = method, max_cycle, conv_tol, damp
        self.frequency = frequency
        self.diis_space = diis_history(frequency, ev_solver, diis_space)
        self.wac = resolve_wac(frequency, wac, self.method)
        self.qp_solver = resolve_qp_method(qp_solver) if self.method == "g0w0" else qp_solver
        self._scf = mf
        from .._memory import resolve_memory_mb
        self.max_memory = resolve_memory_mb(max_memory, mf)
        self.screening_config = screening_config
        self.retarded_config = retarded_config
        self.auxbasis = None
        self._conventional = False
        self._ri_key = self._ri_factors = None
        self.nw = int(nw)
        self.eta = float(eta)
        self.mo_energy = None
        self.mo_coeff = getattr(mf, "mo_coeff", None)
        self.mo_occ = getattr(mf, "mo_occ", None)
        self.converged = None
        self.iteration_history = {}
        self.result = None
        self._source_key = None
        self._ao_factors = None
        self._bse_factors = None

    def _source_signature(self):
        mf = self._scf
        if not mf.converged or mf._cached_scf_key != mf._scf_signature():
            raise RuntimeError("SCF source changed or is unconverged; run SCF and GW again")
        reference = as_reference(mf, allow_range_separated=True)
        arrays = []
        for name in ("mo_energy", "mo_coeff", "mo_occ"):
            value = _array_signature(getattr(reference, name))
            if value != _array_signature(getattr(mf, name)):
                raise RuntimeError("SCF orbitals changed; run SCF and GW again")
            arrays.append(value)
        for name in ("rdm1", "h1e", "fock_matrix", "df_factors", "df_factors_lr", "df_omega", "rep_tensor", "dipole_integrals"):
            value = getattr(reference, name, None)
            arrays.append(None if value is None else _array_signature(value))
        return (self.nw, self.eta, self.qp_solver, self.qp_policy, self.qp_scan, self.drpa_rank,
                self.method, self.max_cycle, self.ev_solver, self.broadening, self.frequency, self.wac,
                self.max_memory, self.screening_config, self.retarded_config, self.auxbasis, self._conventional,
                self.conv_tol, self.damp, self.diis_space,
                reference_state_signature(mf, allow_range_separated=True), tuple(arrays))

    def state_signature(self):
        """Reject stale SCF/GW data before downstream optical calculations."""
        if self.result is None or self._source_key is None:
            raise RuntimeError("Run GW before requesting BSE inputs")
        if self._source_signature() != self._source_key:
            raise RuntimeError("GW source or settings changed; run GW again")
        if _array_signature(self.mo_occ) != _array_signature(self._scf.mo_occ):
            raise RuntimeError("GW occupations changed; run GW again")
        for name in ("mo_energy", "mo_coeff"):
            if _array_signature(getattr(self, name)) != _array_signature(getattr(self.result, name)):
                raise RuntimeError("GW orbitals changed; run GW again")
        arrays = (self.result.mo_energy, self.result.mo_coeff, self.result.screening_energy,
                  self.result.qp_computed_mask, self.result.converged_mask, self._ao_factors)
        return self._source_key, id(self.result), tuple(
            None if x is None else _array_signature(x) for x in arrays)

    def get_bse_inputs(self, *, max_aux=1024, max_factor_elements=20_000_000, matrix_free=False):
        """Spin-resolved MO data sharing one AO Coulomb auxiliary metric."""
        signature = self.state_signature()
        c = self.result.mo_coeff
        if self._conventional:
            from .integrals import conventional_source
            ref = as_reference(self._scf, allow_range_separated=True)
            source = conventional_source(self._scf)
            extra = tree_storage_bytes(ref, self.result, self._scf._scf_inputs,
                                       exclude=(source, c, self.result.mo_energy, self.result.screening_energy))
            return dict(qp_energy=self.result.mo_energy, screening_energy=self.result.screening_energy,
                        mo_factors=None, mo_coeff=c, nocc=tuple(int(np.count_nonzero(o>0)) for o in self.mo_occ),
                        ao_source=dict(mo_coeff=c, **source, max_memory=self.max_memory, reserved_bytes=extra),
                        dipole_ao=getattr(ref, "dipole_integrals", None),
                        qp_computed_mask=self.result.qp_computed_mask,
                        qp_converged_mask=self.result.converged_mask,
                        screening_occupied=None, screening_virtual=None)
        naux, nmo = self._ao_factors.shape[0], c.shape[-1]
        if naux > max_aux or 2 * naux * nmo * nmo > max_factor_elements:
            raise ValueError("BSE factors exceed max_aux or max_factor_elements")
        ref = as_reference(self._scf, allow_range_separated=True)
        if any(x is None for x in (self.result.screening_energy,
                                   self.result.qp_computed_mask, self.result.converged_mask)):
            raise ValueError("GW result is missing screening or QP coverage metadata")
        # Keep only a weak reference: a live BSE consumer can share the
        # transform, but GW alone must not pin two full Qmm tensors.
        device = array_device(c)
        key = (signature, device, array_device(self._ao_factors))
        cached = self._bse_factors
        factors = cached[1]() if cached is not None and cached[0] == key else None
        if factors is None or factors.is_deleted():
            from ..ao2mo import MOIntegralProvider

            output = 2*naux*nmo*nmo*jnp.result_type(self._ao_factors, c).itemsize
            reserved = tree_storage_bytes(self.result, ref, getattr(self._scf, "_scf_inputs", None),
                                          exclude=(self._ao_factors,))
            with jax.default_device(device):
                if jnp.iscomplexobj(self._ao_factors):
                    workspace_bytes(self.max_memory, device=device,
                        resident_bytes=reserved+self._ao_factors.nbytes+2*output)
                    factors = jnp.stack([_mo_factors(self._ao_factors, coeff,
                        max_memory=self.max_memory) for coeff in c])
                else:
                    provider = MOIntegralProvider({"a": c[0], "b": c[1]}, df_factors=self._ao_factors,
                        max_memory=self.max_memory, reserved_bytes=reserved+output)
                    factors = jnp.stack(provider.request_many("Qaa", "Qbb"))
            if not isinstance(factors, jax.core.Tracer):
                self._bse_factors = (key, weakref.ref(factors))
        return dict(qp_energy=self.result.mo_energy,
            screening_energy=self.result.screening_energy,
            mo_factors=factors,
            mo_coeff=c, nocc=tuple(int(np.count_nonzero(o > 0)) for o in self.mo_occ),
            dipole_ao=getattr(ref, "dipole_integrals", None),
            qp_computed_mask=self.result.qp_computed_mask,
            qp_converged_mask=self.result.converged_mask,
            screening_occupied=None, screening_virtual=None)

    def _df_factors(self, reference):
        if self.auxbasis is not None:
            from .integrals import auxiliary_factors
            key = self._scf._scf_signature(), self.auxbasis
            if key != self._ri_key or self._ri_factors is None:
                self._ri_factors = self._ao_factors = None
                self._ri_key = None
                self._ri_factors = auxiliary_factors(self._scf, self.auxbasis,
                                                    max_memory=self.max_memory)
                self._ri_key = key
            return self._ri_factors
        factors = getattr(reference, "df_factors", None)
        if factors is not None:
            return factors
        if self.drpa_rank is not None:
            raise ValueError("drpa_rank requires RI factors from SCF or density_fit()")
        inputs = getattr(self._scf, "_scf_inputs", None)
        pair = getattr(inputs, "eri_pair_matrix", None) if inputs is not None else None
        if pair is not None:
            nao = int(np.asarray(self._scf.mo_coeff)[0].shape[0])
            return eri_pair_matrix_to_df_factors(pair, nao=nao, tol=1e-12)
        # Last resort: rebuild the packed ERI from the molecular spec (the
        # UKS facade does not cache integral inputs).
        from ..integrals import basis_from_pyscf_spec, eri_pair_matrix_packed

        mol = self._scf.mol
        basis = basis_from_pyscf_spec(
            mol.atom,
            basis=mol.basis,
            unit=mol.unit,
            charge=mol.charge,
            spin=mol.spin,
            cart=mol.cart,
        )
        pair = eri_pair_matrix_packed(basis)
        return eri_pair_matrix_to_df_factors(pair, nao=basis.nao, tol=1e-12)

    def conventional(self):
        """Use joint spin-transition screening from the original four-center source."""
        self._conventional, self.auxbasis = True, None
        self._ri_key = self._ri_factors = self._ao_factors = self._bse_factors = None
        return self

    def density_fit(self, auxbasis="def2-universal-jkfit"):
        """Use independent fixed-geometry auxiliary RI, preserving the UHF/UKS state."""
        if not isinstance(auxbasis, str) or not auxbasis.strip():
            raise ValueError("auxbasis must name an explicit auxiliary basis")
        self._conventional, self.auxbasis = False, auxbasis
        self._bse_factors = None
        self._ri_key = self._ri_factors = None
        return self

    @recorded("gw")
    def kernel(self, orbs: Sequence[int] | None = None, *, initial_guess=None, resume=None, progress_file=None,
               checkpoint_interval=None, on_cd_step=None):
        self.iteration_history = {}
        self.result, self._source_key, self.converged = None, None, False
        self._bse_factors = None
        progress = progress_options(self, resume, progress_file, checkpoint_interval)
        if self.method not in {"g0w0", "evgw", "evgw0"}:
            raise ValueError("GW method must be g0w0, evgw or evgw0")
        wac = resolve_wac(self.frequency, self.wac, self.method)
        outer = evgw_options(self, initial_guess, on_cd_step)
        if self.screening_config is not None and self.method != "g0w0":
            raise NotImplementedError("Explicit dynamic screening configuration currently requires G0W0")
        qp_solver = _validate_qp_controls(self.qp_solver, self.qp_policy, self.qp_scan,
                                          method=self.method, eta=self.eta)
        _validate_drpa_rank(self.drpa_rank, selected=not self._conventional, solver=qp_solver)
        mf = self._scf
        signature = self._source_signature()
        reference = as_reference(mf, allow_range_separated=True)
        if reference is None:
            raise RuntimeError(
                "Unrestricted GW expects the UKS unrestricted reference "
                "(mf.reference); run mf.kernel() first."
            )
        mo_energy = jnp.asarray(reference.mo_energy)
        mo_coeff = jnp.asarray(reference.mo_coeff)
        mo_occ = np.asarray(reference.mo_occ)
        if (mo_energy.ndim != 2 or mo_energy.shape[0] != 2 or mo_occ.shape != mo_energy.shape
                or mo_coeff.ndim != 3 or mo_coeff.shape[::2] != mo_energy.shape):
            raise RuntimeError("UGW requires two matching orbital, occupation and energy frames")
        nocc_a, nocc_b = np.count_nonzero(mo_occ > 0., axis=1).tolist()
        expected = np.arange(mo_energy.shape[1]) < np.array([[nocc_a], [nocc_b]])
        if not np.array_equal(mo_occ, expected):
            raise ValueError("UGW requires integer spin occupations with occupied orbitals first")
        rdm1 = jnp.asarray(reference.rdm1)
        from .integrals import conventional_source
        df_factors = None if self._conventional else self._df_factors(reference)
        source = conventional_source(mf) if self._conventional else dict(df_factors=df_factors)

        # F-h-J contains the whole starting potential, including semilocal,
        # tau-dependent and nonlocal hybrid/RSH exchange contributions.
        fock = getattr(reference, "fock_matrix", None)
        hfx = float(getattr(reference, "exact_exchange_fraction", 0.0) or 0.0)
        if fock is None and abs(hfx - 1.0) > 1e-12:
            raise ValueError("A DFT GW starting point requires actual spin Fock matrices.")
        driver = g0w0_cd_unrestricted if self.method == "g0w0" else evgw_cd_unrestricted
        potential = None
        if self.auxbasis is not None or self._conventional:
            if fock is None:
                raise NotImplementedError("Independent UGW RI needs actual converged spin Focks")
            from .integrals import starting_potential
            potential = starting_potential(mf, jnp.asarray(rdm1).sum(axis=0),
                jnp.asarray(fock), reference.h1e, max_memory=self.max_memory)
        extra = tree_storage_bytes(reference, getattr(mf, "_scf_inputs", None),
            exclude=(source, potential))
        controls = dict(max_memory=self.max_memory, reserved_bytes=extra,
                        retarded_config=self.retarded_config, v_mf_matrix=potential)
        if wac is not None:
            controls["wac"] = wac
        if self.method != "g0w0":
            controls.update(outer)
            if self.ev_solver == "adaptive" or self.frequency == "poles":
                orbs = _requested_orbitals(orbs, mo_energy.shape[1])
                driver = partial(_adaptive_driver, _compiled_uev)
        else:
            controls.update(qp_solver=qp_solver, qp_policy=self.qp_policy, qp_scan=self.qp_scan,
                            screening_config=self.screening_config)
            if self.drpa_rank is not None:
                controls["drpa_rank"] = self.drpa_rank
            from ._memory import cpu_resolvent_inputs

            nmo = mo_energy.shape[1]
            orbs = _requested_orbitals(orbs, nmo)
            controls["resolvent_expansion"] = (
                wac is None and self.drpa_rank is None and not self._conventional
                and self.screening_config is None and self.retarded_config is None
                and self.eta > 0 and nmo >= 8
                and not isinstance(qp_solver, SecularPath)
                and orbs == tuple(range(nmo)) and df_factors.shape[0] >= 16
                and not jnp.iscomplexobj(df_factors)
                and cpu_resolvent_inputs((mo_energy, mo_coeff, df_factors, fock,
                    reference.h1e, rdm1, potential), jax.config.jax_default_device))
        with jax.default_device(array_device(reference.mo_energy)):
            res = run_driver(self, driver, progress=progress,
                mo_energy=(jnp.asarray(mo_energy[0]), jnp.asarray(mo_energy[1])),
                mo_coeff=(jnp.asarray(mo_coeff[0]), jnp.asarray(mo_coeff[1])),
                nocc=(nocc_a, nocc_b),
                **source,
                fock_matrix=None if fock is None else tuple(jnp.asarray(f) for f in fock),
                hcore_matrix=None if fock is None else jnp.asarray(reference.h1e),
                density_matrix=(jnp.asarray(rdm1[0]), jnp.asarray(rdm1[1])),
                nw=self.nw,
                eta=self.eta,
                orbs=orbs,
                **controls,
            )
        self.result = res
        self.converged = res.converged
        self.mo_energy = res.mo_energy
        self.mo_coeff = res.mo_coeff
        self.mo_occ = reference.mo_occ
        self._ao_factors = df_factors
        self._source_key = signature
        return self.mo_energy

    def run(self, orbs: Sequence[int] | None = None, *, initial_guess=None, resume=None, progress_file=None,
            checkpoint_interval=None, on_cd_step=None) -> "UGW":
        """Optionally seed evGW or observe adaptive CD steps via a static callback."""
        self.kernel(orbs, initial_guess=initial_guess, resume=resume, progress_file=progress_file,
                    checkpoint_interval=checkpoint_interval, on_cd_step=on_cd_step)
        return self


__all__ = ["UGW"]
