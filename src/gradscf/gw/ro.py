"""Diagonal RO-GW for the experimental spin-adapted static response model.

All array inputs use real, orthonormal common orbitals ordered closed, open,
virtual. Pole rotations are independent of the response frame. Energies are in
Hartree. The scalar and semicanonical projections are model choices. The latter
uses the occupied/virtual block structure of CUHF (arXiv:1008.1607).
"""

from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from gradscf.io._hooks import recorded
from .._memory import (DEFAULT_MAX_MEMORY_MB, array_device, array_storage_bytes,
                       resolve_memory_mb, workspace_bytes)
from ..ao2mo.active import read_ao_representation
from ..integrals.molecular.factorization import eri_pair_matrix_to_df_factors_traceable
from ..scf._pytree import pytree_dataclass
from ..scf.autodiff import SCFDifferentiationConfig
from ._iterations import diis_history
from ._ro_poles import PoleBranches, g0w0_poles
from ._wac import resolve as resolve_wac
from ._ro_conventional import checked_eri, common_eri, static_interaction
from .evgw import evgw_cd_unrestricted
from .g0w0 import _mo_factors, g0w0_cd_unrestricted
from .outer_response import require_real, require_valid
from .screened import build_static_screening, solve_static_screening
from .types import GWResult


@pytree_dataclass(static_fields=("ncore", "nopen", "starting_point", "method", "frequency"))
@dataclass(frozen=True)
class ROGWResult:
    """Common-frame F⁰, spin QP corrections and whitened B and ε⁻¹(0).

    `rotations[s]` maps retained pole coordinates to the common response frame.
    If truncated, `response_basis` embeds that frame into the full input MOs.
    The nested GW result keeps all poles, with QP coverage marked explicitly
    by `gw.qp_computed_mask`. In the unscreened
    HF limit the pole energies have only the static correction and no GW result.
    `branches` holds optional spin-resolved pole diagnostics for the spectral
    model, independent of the AD path of the selected QP observables.
    `hcore` is the bare electronic one-body operator in the response frame.
    Conventional results have `mo_eri` and `screened_eri` in this frame and
    leave the two RI fields empty.
    """

    f0: jax.Array
    delta: jax.Array
    factors: jax.Array | None
    screened: jax.Array | None
    ncore: int
    nopen: int
    starting_point: str
    method: str
    frequency: str
    rotations: jax.Array
    e0: jax.Array
    qp_energy: jax.Array
    converged: jax.Array
    gw: GWResult | None
    response_basis: jax.Array | None = None
    branches: PoleBranches | None = None
    hcore: jax.Array | None = None
    mo_eri: jax.Array | None = None
    screened_eri: jax.Array | None = None

    @property
    def qp_hamiltonian(self):
        """Spin-resolved charged QP operators in the common spatial frame."""
        return _rotate(self.rotations, self.qp_energy)

    @property
    def response_f0(self):
        """Restore the common RO scalar Fock, including its interblock terms."""
        return self.f0 + self.delta.mean(axis=0)


def real_symmetric(a):
    """Validate real common-orbital matrices and discard roundoff asymmetry."""
    if not jnp.issubdtype(a.dtype, jnp.floating):
        raise TypeError("RO-GW/X-BSE requires real floating-point inputs")
    tol = 64 * a.shape[-1] * jnp.finfo(a.dtype).eps * jnp.maximum(1., jnp.max(jnp.abs(a)))
    valid = jnp.all(jnp.isfinite(a)) & jnp.all(jnp.abs(a - a.swapaxes(-1, -2)) <= tol)
    if not isinstance(valid, jax.core.Tracer) and not bool(valid):
        raise ValueError("Expected finite symmetric RO-GW/X-BSE inputs")
    return jnp.where(valid, 0.5 * (a + a.swapaxes(-1, -2)), jnp.nan)


def _block_poles(fock, cuts):
    bounds = (0, *cuts, fock.shape[0])
    blocks = [jnp.linalg.eigh(fock[i:j, i:j]) for i, j in zip(bounds, bounds[1:]) if i < j]
    return jnp.concatenate([e for e, _ in blocks]), jax.scipy.linalg.block_diag(
        *(u for _, u in blocks))


def _poles(spin_fock, nocc, starting_point):
    if starting_point == "scalar":
        pair = _block_poles(spin_fock.mean(axis=0), (nocc[1], nocc[0]))
        channels = (pair, pair)
    elif starting_point == "semicanonical":
        channels = tuple(_block_poles(f, (no,)) for f, no in zip(spin_fock, nocc))
    else:
        raise ValueError("starting_point must be scalar or semicanonical")
    return tuple(jnp.stack(values) for values in zip(*channels))


def _rotate(u, diagonal):
    return (u * diagonal[:, None, :]) @ u.swapaxes(1, 2)


def _hf_diagonal(hcore, factors, density, rotations, nocc, eri):
    from ..integrals.molecular.jk import build_j_from_df
    if eri is None:
        base = hcore + build_j_from_df(factors, density[0] + density[1])
        exchange = jnp.stack([jnp.einsum("Qpi,Qqi->pq", factors[:, :, :no], factors[:, :, :no])
                              for no in nocc])
    else:
        base = hcore + jnp.einsum("pqrs,rs->pq", eri, density[0]+density[1])
        exchange = jnp.einsum("prqs,xrs->xpq", eri, jnp.stack(density))
    return jnp.diagonal(rotations.swapaxes(1, 2) @ (base - exchange) @ rotations,
                        axis1=1, axis2=2)


def _static_metric(result, factors, nocc, max_aux, *, scalar_window=False):
    # W always uses the GW driver's recorded screening spectrum, including W0
    # for evGW0. Rotate only the vertices. The auxiliary metric is shared.
    if scalar_window:
        from .polarizability import rho_response_iw
        from .screened import StaticScreening

        # Both spin frames share the same poles. A single (C+O, O+V) panel
        # contains all transitions, including those outside the QP window.
        na, nb = nocc
        u, energy = result.mo_coeff[0], result.screening_energy[0]
        ov = u[:, :na].T @ factors @ u[:, nb:]
        pi = rho_response_iw(0., energy, ov[:, :, na-nb:], spin_factor=2.)
        pi += rho_response_iw(0., energy, ov[:, :nb, :], spin_factor=2.)
        gap = jnp.minimum(*(jnp.min(energy[n:]) - jnp.max(energy[:n]) for n in nocc))
        epsilon = jnp.eye(len(factors), dtype=factors.dtype) - pi
        state = StaticScreening(epsilon, gap > 1e-10, gap, cholesky=jnp.linalg.cholesky(epsilon))
    else:
        b = jax.vmap(lambda u: _mo_factors(factors, u))(result.mo_coeff)
        nmo = factors.shape[-1]
        state = build_static_screening(
            result.screening_energy, b, max_aux=max_aux,
            occupied=tuple(tuple(range(no)) for no in nocc),
            virtual=tuple(tuple(range(no, nmo)) for no in nocc))
    solved = solve_static_screening(state, jnp.eye(state.naux, dtype=factors.dtype))
    return solved.solution, solved.converged


def _ro_frequency(frequency, wac, method):
    if frequency == "poles":
        if method not in {"g0w0", "evgw", "evgw0"} or wac is not None:
            raise ValueError("frequency='poles' requires G0W0, evGW or evGW0 without CD-WAC")
        return "poles", None
    config = resolve_wac(frequency, wac, method)
    if config is not None and method == "hf":
        raise ValueError("The HF limit has no CD-WAC self-energy")
    return ("cd-wac" if config is not None else "cd"), config


def _response_window(nvir, nmo, noccupied, starting_point, method, frequency):
    if nvir is None:
        return nmo
    if (isinstance(nvir, bool) or not isinstance(nvir, Integral)
            or not 1 <= nvir <= nmo - noccupied):
        raise ValueError("nvir must be a positive count within the common virtual space")
    if (starting_point, method) != ("scalar", "g0w0") or frequency not in ("cd", "cd-wac"):
        raise ValueError("nvir requires scalar G0W0-CD with a common virtual pole frame")
    return noccupied + int(nvir)


def ro_gw_from_integrals(spin_fock, hcore, factors=None, *, eri=None, ncore, nopen,
                         starting_point="scalar", method="g0w0", frequency=None, wac=None,
                         nw=100, eta=1e-3, nvir=None, nbranches=0,
                         max_memory=DEFAULT_MAX_MEMORY_MB, max_aux=1024, **controls):
    """RO-GW in a common MO frame with true high-spin occupations.

    Supply both RO spin Focks, the bare core and either symmetric whitened
    factors (Q,p,q) or a real four-center `eri[p,q,r,s]` in chemists' order.
    Use `method="hf"` to switch off correlation and screening.
    The default `frequency="cd"` and optional `frequency="cd-wac"` use
    the spin-resolved CD drivers. G0W0 also supports the small-system
    `frequency="poles"` reference. For evGW and evGW0 the same setting
    selects analytic on-shell pole sums. Configure with `max_iter`,
    `tol`, `damping`, `initial_guess`, `ev_solver` or `diis_space`.
    Both CD drivers accept `retarded_config`. Derivatives assume isolated
    block eigenvalues, fixed occupations and a smooth converged QP branch.
    Only G0W0 with `frequency="poles"` supports `nbranches >= 2` for ranked spin
    diagnostics. A rejected QP branch still raises in this high-level driver.

    By default all QP levels enter the response. For scalar G0W0-CD,
    `nvir=k` restricts QP targets and the response to C, O and the lowest
    k eigenvectors of the scalar V block. G and W retain the full spectra.
    The response-space approximation requires a separated virtual cutoff.
    """
    spin_fock, hcore = map(jnp.asarray, (spin_fock, hcore))
    if (hcore.ndim != 2 or not hcore.size or hcore.shape[0] != hcore.shape[1]
            or spin_fock.shape != (2, *hcore.shape)):
        raise ValueError("Expected two spin Focks and a square common core matrix")
    if (eri is None) == (factors is None):
        raise ValueError("Supply exactly one of factors or eri")
    frequency, wac = _ro_frequency(frequency, wac, method)
    pole_reference = frequency == "poles" and method == "g0w0"
    if eri is not None and pole_reference:
        raise ValueError("The poles reference requires factors. Use frequency='cd' for conventional RO-GW.")
    nmo = hcore.shape[0]
    if (any(not isinstance(n, Integral) or isinstance(n, bool) for n in (ncore, nopen))
            or ncore < 0 or nopen < 0 or ncore + nopen > nmo):
        raise ValueError("Invalid RO core/open occupation counts")
    nocc = (int(ncore + nopen), int(ncore))
    stop = _response_window(nvir, nmo, nocc[0], starting_point, method, frequency)
    if not pole_reference and nbranches != 0:
        raise ValueError("nbranches requires frequency='poles' and G0W0")
    spin_fock, hcore = map(real_symmetric, (spin_fock, hcore))
    if eri is not None:
        eri = checked_eri(hcore, eri, nocc, max_memory)
    else:
        factors = jnp.asarray(factors)
        if (not isinstance(max_aux, Integral) or isinstance(max_aux, bool)
                or factors.ndim != 3 or factors.shape[1:] != hcore.shape
                or not 0 < factors.shape[0] <= max_aux):
            raise ValueError("Expected (Q,nmo,nmo) factors with 0 < Q <= max_aux")
        # Two spin vertices, dielectric, factor, RHS and solution coexist.
        available = workspace_bytes(max_memory, device=array_device(factors, spin_fock),
                                    resident_bytes=array_storage_bytes(spin_fock, hcore, factors))
        naux = factors.shape[0]
        vertices = naux * nocc[0] * (2 * nmo - nocc[1]) if stop < nmo else 2 * factors.size
        count = naux**2 if method == "hf" else vertices + 4 * naux**2
        if count * jnp.result_type(factors, spin_fock, hcore).itemsize > available:
            raise ValueError("RO-GW static screening exceeds max_memory")
        factors = real_symmetric(factors)
    e0, rotations = _poles(spin_fock, nocc, starting_point)
    if stop < nmo:
        gap = e0[0, stop] - e0[0, stop - 1]
        if isinstance(gap, jax.core.Tracer):
            require_valid(gap > 1e-8, gap, "RO-GW virtual cutoff")
        elif not float(gap) > 1e-8:
            raise ValueError("nvir splits a virtual cluster. Choose a gap above 1e-8 Ha.")
    density = tuple(jnp.diag((jnp.arange(nmo) < no).astype(e0.dtype)) for no in nocc)
    branches = None
    if method == "hf" or pole_reference:
        if controls:
            raise ValueError("The HF limit and pole reference accept no CD solver controls")
        static = _hf_diagonal(hcore, factors, density, rotations, nocc, eri)
        result = None
        if frequency == "poles":
            result = g0w0_poles(mo_energy=e0, mo_coeff=rotations, nocc=nocc,
                                 df_factors=factors, static=static, max_memory=max_memory,
                                 nbranches=nbranches)
            if nbranches:
                result, branches = result
    else:
        # Using h0 for the reference potential in CD yields the fixed Dyson
        # baseline diag(U.T @ (h + J - K_sigma) @ U), even for a KS source.
        opts = dict(mo_energy=tuple(e0), mo_coeff=tuple(rotations), nocc=nocc,
                    fock_matrix=tuple(_rotate(rotations, e0)),
                    hcore_matrix=hcore, density_matrix=density, nw=nw, eta=eta,
                    max_memory=max_memory)
        if wac is not None:
            opts["wac"] = wac
        opts["eri" if eri is not None else "df_factors"] = eri if eri is not None else factors
        if method == "g0w0":
            driver = g0w0_cd_unrestricted
            if stop < nmo:
                opts["orbs"] = tuple(range(stop))
            allowed = {"qp_solver", "qp_policy", "qp_scan", "qp_tol", "qp_initial",
                       "screening_config", "retarded_config"}
        elif method in ("evgw", "evgw0"):
            driver = evgw_cd_unrestricted
            opts.update(update_w=method == "evgw", differentiation=SCFDifferentiationConfig())
            allowed = {"max_iter", "tol", "damping", "diis_space", "initial_guess", "retarded_config",
                       "ev_solver"}
            controls.setdefault("max_iter", 50)
            if frequency == "poles":
                opts["frequency"] = frequency
                controls["diis_space"] = diis_history(
                    frequency, controls.get("ev_solver", "standard"), controls.get("diis_space"))
        else:
            raise ValueError("method must be g0w0, evgw0, evgw or hf")
        unexpected = set(controls) - allowed
        if unexpected:
            raise TypeError(f"Unsupported {method} controls {sorted(unexpected)}")
        result = driver(**opts, **controls)
    if method == "hf":
        qp = static
        screened = eri if eri is not None else jnp.eye(factors.shape[0], dtype=factors.dtype)
        valid = jnp.all(jnp.isfinite(qp))
    else:
        qp = result.mo_energy
        covered = jnp.all(result.qp_computed_mask[:, :stop] & result.converged_mask[:, :stop])
        if eri is not None:
            screened, valid = static_interaction(result, eri, nocc)
        else:
            screened, valid = _static_metric(result, factors, nocc, max_aux, scalar_window=stop < nmo)
        valid &= covered & result.converged
    f0 = spin_fock.mean(axis=0)
    basis = None
    if stop < nmo:
        # C and O stay in their original gauge. Use the selected scalar
        # eigenvectors only in V, even when the input virtuals are rotated.
        no = nocc[0]
        basis = jax.scipy.linalg.block_diag(jnp.eye(no, dtype=f0.dtype),
                                            rotations[0, no:, no:stop])
        f0 = basis.T @ f0 @ basis
        hcore = basis.T @ hcore @ basis
        if eri is not None:
            eri = common_eri(basis, dict(eri=eri), max_memory, reserved_bytes=screened.nbytes)
            screened = common_eri(basis, dict(eri=screened), max_memory, reserved_bytes=eri.nbytes)
        else:
            factors = _mo_factors(factors, basis)
        rotations = basis.T @ rotations[:, :, :stop]
        qp, e0 = qp[:, :stop], e0[:, :stop]
    delta = _rotate(rotations, qp - e0)
    valid &= jnp.all(jnp.isfinite(delta)) & jnp.all(jnp.isfinite(screened))
    if isinstance(valid, jax.core.Tracer):
        require_valid(valid, jnp.max(jnp.abs(delta)), "RO-GW")
    elif not bool(valid):
        raise ArithmeticError("RO-GW requires converged QP roots and valid static screening")
    return ROGWResult(f0, delta, factors, screened if eri is None else None, ncore, nopen,
                      starting_point, method, frequency, rotations, e0, qp, valid, result, basis,
                      branches, hcore, eri, screened if eri is not None else None)


def _common_factors(mf, c, auxbasis, max_aux, max_memory):
    if auxbasis is not None:
        from .integrals import auxiliary_factors
        factors = auxiliary_factors(mf, auxbasis, max_memory=max_memory, packed=True)
    else:
        source = read_ao_representation(mf._scf_inputs, c, max_memory=max_memory, owner=mf)
        if "direct_basis" in source:
            raise ValueError("For direct SCF, specify a GW auxbasis")
        if "df_factors" in source:
            factors = source["df_factors"]
        else:
            nao = c.shape[0]
            npair = nao * (nao + 1) // 2
            if npair > max_aux:
                raise ValueError("AO pair count exceeds max_aux. Use an explicit GW auxbasis.")
            if "eri" in source:
                i, j = np.tril_indices(nao)
                pair = source["eri"][i, j][:, i, j]
            else:
                pair = source["eri_pair_matrix"]
                if pair.ndim == 1:
                    i = jnp.arange(npair)
                    high = jnp.maximum(i[:, None], i)
                    pair = pair[high * (high + 1) // 2 + jnp.minimum(i[:, None], i)]
            factors = eri_pair_matrix_to_df_factors_traceable(pair, nao=nao, tol=1e-12)
    if factors.shape[0] > max_aux:
        raise ValueError("RI rank exceeds max_aux")
    return _mo_factors(factors, c, max_memory=max_memory)


@recorded("rogw")
def rogw(mf, *, starting_point="scalar", method="g0w0", frequency=None, wac=None, auxbasis=None,
         conventional=False, nvir=None, nbranches=0, max_aux=1024, max_memory=None, **controls):
    """Build the shared RO-GW inputs from a converged ROHF/ROKS or RHF/RKS.

    The eager facade orders common spatial columns by occupations 2/1/0.
    Set conventional=True to use bounded bare and screened four-center MO
    tensors with the CD solver or the HF limit, including for direct SCF.
    An explicit auxbasis changes the interaction used for Hartree, exchange
    and screening in the GW step only. The original RO Fock stays fixed.
    For example, `rogw(mf, nvir=8)` retains all occupied and eight scalar
    virtual poles for the QP targets and X-BSE only. Screening and internal
    Green's function sums still span all common MOs.
    For G0W0 only, `rogw(mf, frequency="poles", nbranches=3)`
    also reports the top three branch groups for each spin and orbital.
    """
    from ..scf.facade import RKS
    from ..scf.roks import ROKS

    if not isinstance(mf, (RKS, ROKS)):
        raise TypeError("RO-GW requires real common spatial orbitals from RHF/RKS or ROHF/ROKS")
    mf._check_reference_source()
    occ = np.asarray(mf.mo_occ)
    if (mf.mol.spin < 0 or not np.isin(occ, (0, 1, 2)).all()
            or np.count_nonzero(occ == 1) != mf.mol.spin):
        raise ValueError("Expected an integer, alpha-major highest-weight determinant")
    ncore = int(np.count_nonzero(occ == 2))
    nopen = int(mf.mol.spin)
    c = jnp.asarray(mf.mo_coeff)[:, np.argsort(-occ, kind="stable")]
    frequency, wac = _ro_frequency(frequency, wac, method)
    if wac is not None:
        controls["wac"] = wac
    _response_window(nvir, c.shape[1], ncore + nopen, starting_point, method, frequency)
    require_real(c)
    res = mf.scf_result
    fs = ((res.fock_matrix_alpha, res.fock_matrix_beta) if isinstance(mf, ROKS)
          else (res.fock_matrix, res.fock_matrix))
    hcore = c.T @ mf._scf_inputs.hcore @ c
    max_memory = resolve_memory_mb(max_memory, mf)
    if conventional:
        if auxbasis is not None or (frequency == "poles" and method == "g0w0"):
            raise ValueError("Conventional RO-GW excludes auxbasis and the G0W0 poles reference")
        source = read_ao_representation(mf._scf_inputs, c, max_memory=max_memory,
                                        owner=mf, allow_legacy=False)
        interaction = dict(eri=common_eri(c, source, max_memory))
    else:
        interaction = dict(factors=_common_factors(mf, c, auxbasis, max_aux, max_memory))
    return ro_gw_from_integrals(
        c.T @ jnp.stack(fs) @ c, hcore, **interaction, ncore=ncore, nopen=nopen,
        method=method, frequency=frequency, starting_point=starting_point, nvir=nvir,
        nbranches=nbranches, max_aux=max_aux, max_memory=max_memory, **controls)
