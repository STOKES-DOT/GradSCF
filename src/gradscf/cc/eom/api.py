"""Checked eager EOM-CCSD facades; numerical work belongs to shared solvers."""

from dataclasses import fields

import jax
import numpy as np
from gradscf.io._hooks import recorded
from ..._cache import static_controls
from ..._memory import array_device, compiled_memory_mb, resolve_memory_mb, tree_storage_bytes
from ...scf.reference import _array_signature
from .types import EOMConfig, EOMPrecisionDiagnostics, EOMSubspaceResult
from .amplitudes import EOMAmplitudeSpace
from .operators import run_eom, run_eom_from_integrals


# The iterative operator closes over linearized CC equations. Trace it once
# per sector, solver and budget while keeping amplitudes and ERIs dynamic.
_prepared_davidson = jax.jit(run_eom_from_integrals,
    static_argnames=("config", "cc_config", "max_memory", "reserved_bytes"))


class _EOM:
    def __init__(self, ground, *, sector, max_memory=None, **kwargs):
        cfg = EOMConfig(sector=sector, **kwargs)
        self.ground = ground
        self.max_memory = max_memory
        self._sector = sector
        for field in fields(cfg):
            setattr(self, field.name, getattr(cfg, field.name))
        self.result = self.e = self.right_vectors = self.left_vectors = self.space = (
            None
        )
        self.converged = self.projection = self.eigenvalue_sum = None
        self._state_key = None

    @property
    def max_memory(self):
        """Original decimal-MB budget, dynamically inherited from CC by default."""
        return resolve_memory_mb(self._max_memory, self.ground)

    @max_memory.setter
    def max_memory(self, value):
        self._max_memory = None if value is None else resolve_memory_mb(value)

    def _config(self):
        if self.sector != self._sector:
            raise ValueError("Use the matching EOM sector class")
        return EOMConfig(**{f.name: getattr(self, f.name) for f in fields(EOMConfig)})

    def _source(self):
        from ..api import CC

        if not isinstance(self.ground, CC):
            raise TypeError(
                "EOM requires a GradSCF CCSD object; use run_eom for explicit arrays"
            )
        ref = self.ground._ready()
        if self.ground.method != "ccsd":
            raise ValueError("EOM-CCSD requires CCSD amplitudes")
        if not isinstance(ref.nocc, int):
            raise NotImplementedError(
                "Initial EOM-CCSD supports restricted references only"
            )
        for public, stored in (
            (self.ground.t1, self.ground.result.t1),
            (self.ground.t2, self.ground.result.t2),
        ):
            if _array_signature(public) != _array_signature(stored):
                raise RuntimeError("CC amplitudes changed; run CC kernel again")
        return ref

    def _key(self):
        self._source()
        return (
            self.ground._physical_state_key(),
            id(self.ground.result),
            self.ground._config(),
            _array_signature(self.ground.result.t1),
            _array_signature(self.ground.result.t2),
            self._config(),
            self.max_memory,
        )

    def check_source(self):
        if self._state_key is None:
            raise RuntimeError("Run EOM kernel first")
        if self._key() != self._state_key:
            raise RuntimeError("EOM source or settings changed; run kernel again")

    @recorded("eom")
    def kernel(self, *, probes=None):
        """Return legacy roots, or the invariant result in explicit subspace mode."""
        self._state_key = None
        self.result = self.e = self.right_vectors = self.left_vectors = self.space = (
            None
        )
        self.converged = self.projection = self.eigenvalue_sum = None
        cfg = self._config()
        ref = self._source()
        owned = ((self.ground._integrals, self.ground.result) if self.ground._integrals is not None
                 else (ref.h1, ref.eri, self.ground.result))
        reserved = tree_storage_bytes(self.ground.mf, ref,
            getattr(self.ground, 'lambda_result', None), exclude=owned)
        if self.ground._integrals is not None:
            ints = self.ground._integrals
            solve, budget = run_eom_from_integrals, self.max_memory
            device = array_device(getattr(ints, "fock", None))
            cc_config = self.ground._config()
            if cfg.solver == "davidson" and static_controls(cfg, cc_config):
                solve, budget = _prepared_davidson, compiled_memory_mb(budget, device)
            with jax.default_device(device):
                self.result = solve(ints, self.ground.result, config=cfg,
                    cc_config=cc_config, max_memory=budget,
                    reserved_bytes=reserved, probes=probes)
        else:
            self.result = run_eom(ref.h1, ref.eri, self.ground.result, nocc=ref.nocc,
                frozen=self.ground.frozen, config=cfg, cc_config=self.ground._config(),
                max_memory=self.max_memory, reserved_bytes=reserved, probes=probes)
        if isinstance(self.result, EOMSubspaceResult):
            self.projection = self.result.projection
            self.eigenvalue_sum = self.result.eigenvalue_sum
            self.converged = np.asarray(self.result.raw_result.converged)
            self.space = EOMAmplitudeSpace(*self.ground.t1.shape, cfg.sector)
            self._state_key = self._key()
            return self.result
        self.e = self.result.energies
        self.right_vectors, self.left_vectors = (
            self.result.right_vectors,
            self.result.left_vectors,
        )
        self.converged = np.asarray(self.result.converged)
        self.space = EOMAmplitudeSpace(*self.ground.t1.shape, cfg.sector)
        self._state_key = self._key()
        if cfg.nroots == 1:
            return self.e[0], self.right_vectors[:, 0]
        return self.e, self.right_vectors.T

    def run(self, *, probes=None):
        self.kernel(probes=probes)
        return self

    def diagnostics(
        self, *, scf_gradient_tol=None, cc_residual_tol=None, eom_residual_tol=None
    ):
        """Read fresh stored layer results; never rerun or silently tighten solvers."""
        from ...scf.facade import RKS

        self.check_source()
        cc_tol = (
            self.ground.residual_tol
            if cc_residual_tol is None
            else float(cc_residual_tol)
        )
        eom_tol = self.conv_tol if eom_residual_tol is None else float(eom_residual_tol)
        targets = (cc_tol, eom_tol) + (
            () if scf_gradient_tol is None else (float(scf_gradient_tol),)
        )
        if any(not np.isfinite(t) or t <= 0 for t in targets):
            raise ValueError("Residual targets must be finite and positive")
        source = self.ground.mf
        scf = (
            source.diagnostics(gradient_tol=scf_gradient_tol)
            if isinstance(source, RKS)
            else None
        )
        return EOMPrecisionDiagnostics(
            scf, self.ground.result,
            self.result.raw_result if isinstance(self.result, EOMSubspaceResult) else self.result,
            cc_tol, eom_tol
        )

    def amplitudes(self, root=0):
        self.check_source()
        if isinstance(self.result, EOMSubspaceResult):
            raise ValueError("Subspace response exposes invariants, not individual amplitudes")
        if not isinstance(root, int) or not 0 <= root < self.nroots:
            raise ValueError("Invalid EOM root")
        return self.space.unpack(self.right_vectors[:, root])

    def dyson(self, *, max_elements=20_000_000, max_memory=None):
        """One-spin IP/EA Dyson amplitudes and biorthogonal spectral weights."""
        from .properties import dyson_orbitals

        self.check_source()
        if isinstance(self.result, EOMSubspaceResult):
            raise ValueError("Subspace response exposes invariants, not individual Dyson orbitals")
        if self.sector not in {"ip", "ea"}:
            raise ValueError("Dyson orbitals require the IP or EA sector")
        self.ground.solve_lambda()
        reserved = tree_storage_bytes(self.ground.reference, self.ground._integrals,
            self.ground.mf,
            exclude=(self.ground.result, self.ground.lambda_result, self.result))
        return dyson_orbitals(self.ground.result, self.ground.lambda_result,
            self.result, max_elements=max_elements,
            max_memory=self.max_memory if max_memory is None else max_memory,
            reserved_bytes=reserved)


class EOMEE(_EOM):
    """Restricted singlet EOM-EE-CCSD; not an all-spin EE dispatcher."""

    def __init__(self, ground, **kwargs):
        super().__init__(ground, sector="ee", **kwargs)


class EOMIP(_EOM):
    """Restricted doublet EOM-IP-CCSD; energies E(N-1)-E(N)."""

    def __init__(self, ground, **kwargs):
        super().__init__(ground, sector="ip", **kwargs)


class EOMEA(_EOM):
    """Restricted doublet EOM-EA-CCSD; energies E(N+1)-E(N), not their negative."""

    def __init__(self, ground, **kwargs):
        super().__init__(ground, sector="ea", **kwargs)
