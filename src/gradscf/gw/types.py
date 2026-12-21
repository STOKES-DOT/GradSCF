"""Result container for GW calculations."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from ..scf._pytree import pytree_dataclass
from .qp import QPCandidates, QPAnchor
from ._graphical import GraphicalRoots
from ._arclength import ContinuationTrace
from ._adaptive import EVIterations
from ._wac import WAC


@pytree_dataclass(static_fields=("nw", "g_orbitals", "screening_occupied", "screening_virtual",
                                 "method", "drpa_rank", "wac", "frequency"))
@dataclass(frozen=True)
class GWResult:
    """Quasiparticle energies from a (G0W0/evGW/qsGW/scGW) calculation.

    Attributes
    ----------
    mo_energy:
        Quasiparticle energies, shape ``(nmo,)`` (restricted) or
        ``(2, nmo)`` (unrestricted), or ``(nk, nmo)`` (periodic restricted).
        Orbitals not included in the
        self-energy evaluation are prefilled with the mean-field values
        (unlike PySCF, which fills them with zeros).
    mo_coeff:
        Orbital coefficients (identical to the mean-field input for G0W0;
        updated for qsGW/scGW).
    converged:
        True when every requested Dyson residual meets the tolerance.
        Nonlinear molecular roots also require a valid local branch.
        This is a scalar boolean array under JAX transformations.
        For qsGW, this instead certifies the static Fock residual together
        with the undamped spectral and density updates.
    converged_mask:
        Per-orbital convergence flags. Failed iterates are diagnostics only.
        Orbitals outside the requested window are marked True.
    sigma_qp:
        Diagonal correlation self-energy at the converged QP energies
        (complex), same shape as ``mo_energy``; ``None`` when not stored.
    nw:
        Number of imaginary-axis quadrature points used.
    qp_residual:
        Dyson residual at ``mo_energy`` for the supplied G/W pole spectrum
        (Ha). Unrequested orbitals are filled with zero. ``None`` for
        methods which do not store this diagnostic.
    qp_computed_mask:
        True where a QP calculation was actually requested and performed;
        inspect converged_mask as well to require successful convergence.
        G0W0 evaluate-only calls mark all entries False. evGW fills this mask
        when its outer equations converge. None means coverage is not recorded
        by the producing driver. MF-filled levels must not be inferred from
        converged_mask or zero qp_residual alone.
    qp_weight:
        Local Z=1/(1-d Re Sigma/d omega) at the returned energy, with G/W
        spectra and residue branch fixed. Restricted CD paths provide it;
        other methods may leave it None. Unrequested levels and singular
        slopes are NaN. Inspect QP coverage/convergence as well; Z is not a
        convergence certificate or a differentiable root-selection rule.
    qp_candidates:
        Molecular nonlinear G0W0 selection diagnostics in original MO order.
        Trial energies, residuals (Ha), weights and validity append a trial
        axis to the ``mo_energy`` shape. Unrequested orbitals have NaN trials,
        false flags and selected index -1. Other drivers leave this field None.
    qp_graphical:
        Stopped finite-width grid candidates in original MO order. The
        selected slot is zero-based, or -1 for a failed or unrequested root.
        Read mo_energy and qp_weight for the corrected CD values.
    drpa_rank, drpa_used:
        Numerical rank or checked sequence, and last attempted rank per MO
        for checked runs. Unrequested MOs have rank −1. A rank alone never
        certifies convergence. The CD equation retains all requested terms.
    g_orbitals, screening_occupied, screening_virtual:
        Recorded original-MO correlation windows. For restricted periodic CD,
        these band-index windows apply at every screening/internal k point;
        qp_computed_mask separately records selected output k/band pairs.
        None denotes unrecorded metadata; explicit empty tuples mean no sums.
    wac:
        Optional CD-WAC settings. With verify=False the residual, weights
        and convergence flag refer to the fitted molecular equation.
    method:
        CD method/backend label, or None for drivers without recorded metadata.
    screening_energy:
        Actual independent-particle pole spectrum used to build W, in the
        returned orbital frame. Restricted/unrestricted CD drivers record it;
        at a converged evGW fixed point it equals mo_energy. None means the
        producing driver supplies no such static-screening provenance. This
        field does not imply differentiability of an outer self-consistency loop.
    """

    mo_energy: jnp.ndarray
    mo_coeff: jnp.ndarray
    converged: bool | jnp.ndarray
    sigma_qp: jnp.ndarray | None = None
    converged_mask: jnp.ndarray | None = None
    nw: int | None = None
    qp_residual: jnp.ndarray | None = None
    # True only for levels whose QP energies were actually computed. Legacy
    # convergence masks mark unrequested MF-filled levels True and are distinct.
    # None means the producing driver has not supplied coverage metadata.
    qp_computed_mask: jnp.ndarray | None = None
    screening_energy: jnp.ndarray | None = None

    # Local frequency derivative at the returned energy, with G and W fixed.
    # This is diagnostic, not a convergence certificate; unrequested levels are NaN.
    qp_weight: jnp.ndarray | None = None
    g_orbitals: tuple[int, ...] | None = None
    screening_occupied: tuple[int, ...] | None = None
    screening_virtual: tuple[int, ...] | None = None
    method: str | None = None

    # Fixed-G/W baselines and tested positive-slope root selection. Count zero
    # means no candidate enumeration (e.g. an outer evGW residual evaluation).
    qp_on_shell: jnp.ndarray | None = None
    qp_linearized: jnp.ndarray | None = None
    qp_candidate_count: jnp.ndarray | None = None
    qp_branch_valid: jnp.ndarray | None = None
    # Energy-dependent projected Dyson vectors in the KS frame. These columns
    # need not be mutually orthogonal and never replace the KS/BSE MO frame.
    qp_vectors: jnp.ndarray | None = None
    qp_candidates: QPCandidates | None = None
    # Stopped eta=0 spectral selection, distinct from the live finite-eta Z.
    qp_anchor: QPAnchor | None = None
    # Stopped numerical diagnostics, independent of the endpoint response.
    continuation_trace: ContinuationTrace | None = None
    ev_iterations: EVIterations | None = None
    qp_graphical: GraphicalRoots | None = None
    # Only a reduced numerical seed has a rank. CD uses all requested transitions.
    drpa_rank: int | tuple[int, ...] | None = None
    # Last rank tested per target for a checked sequence (-1 outside the window).
    drpa_used: jnp.ndarray | None = None
    wac: WAC | None = None
    # Explicit analytic evGW backend. The count excludes endpoint certification.
    frequency: str | None = None
    pole_iterations: jnp.ndarray | None = None


__all__ = ["GWResult"]
