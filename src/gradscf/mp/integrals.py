"""Canonical MP blocks; frozen cores still contribute to the HF Fock and energy."""
from contextlib import nullcontext
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..integrals.molecular.host_ri import HostRIFactors
from gradscf._memory import (DEFAULT_MAX_MEMORY_MB, resolve_memory_mb, tree_storage_bytes,
                             validate_reserved_bytes, workspace_bytes)
from gradscf.ao2mo import (MOIntegralProvider, validate_integrals, validate_unrestricted_integrals,
                          frozen_indices, unrestricted_frozen_indices, transform_eri_blocks)
from gradscf.ao2mo.scf import prepare_scf_source


class MPIntegrals(NamedTuple):
    energies: tuple
    nocc: tuple
    blocks: object
    factors: object
    reference_energy: object
    canonical_error: object
    finite: object
    focks: tuple
    reference_error: object


def _active_orbitals(nmo, nocc, frozen):
    frozen = frozen_indices(nmo, nocc, frozen)
    return ([i for i in range(nocc) if i not in frozen],
            [a for a in range(nocc, nmo) if a not in frozen])


def active_indices(nmo, nocc, frozen):
    return tuple(jnp.asarray(x, dtype=jnp.int32) for x in _active_orbitals(nmo, nocc, frozen))


def canonical_error(focks):
    return jnp.max(jnp.stack([jnp.max(jnp.abs(f - jnp.diag(jnp.diag(f))), initial=0.)
                              for f in focks]))


def reference_error(focks, nocc, *, frozen=None, orbital_basis="canonical", frozen_gap_tol=1e-10):
    """Check the HF partition and fixed frozen subspaces, without choosing a gauge.

    Noncanonical occupied/virtual rotations must preserve the frozen/active
    boundary. Within each of these subspaces, Fock off-diagonal entries are
    unrestricted. Mixing an active subspace with its frozen complement is
    rejected rather than changing the MP zeroth-order Hamiltonian. Frozen
    boundaries must also preserve complete degenerate Fock eigenspaces; this
    mode does not attach response to independently supplied frozen projectors.
    """
    if orbital_basis == "canonical":
        return canonical_error(focks)
    ns = nocc if isinstance(nocc, tuple) else (nocc,)
    nmo = focks[0].shape[0]
    frozen_sets = (unrestricted_frozen_indices(nmo, ns, frozen)
                   if isinstance(nocc, tuple) else (frozen_indices(nmo, nocc, frozen),))
    errors = []
    for f, no, selected in zip(focks, ns, frozen_sets):
        errors.extend((jnp.max(jnp.abs(f[:no, no:]), initial=0.),
                       jnp.max(jnp.abs(f[no:, :no]), initial=0.)))
        for start, end in ((0, no), (no, nmo)):
            active = jnp.asarray([i for i in range(start, end) if i not in selected], dtype=jnp.int32)
            inactive = jnp.asarray([i for i in range(start, end) if i in selected], dtype=jnp.int32)
            errors.extend((jnp.max(jnp.abs(f[jnp.ix_(active, inactive)]), initial=0.),
                           jnp.max(jnp.abs(f[jnp.ix_(inactive, active)]), initial=0.)))
            if active.size and inactive.size:
                a, b = f[jnp.ix_(active, active)], f[jnp.ix_(inactive, inactive)]
                ea = jnp.linalg.eigvalsh(jax.lax.stop_gradient(.5*(a+a.T)))
                eb = jnp.linalg.eigvalsh(jax.lax.stop_gradient(.5*(b+b.T)))
                gap = jnp.min(jnp.abs(ea[:, None]-eb[None, :]))
                errors.append(jnp.where(gap > frozen_gap_tol, 0., jnp.inf))
    return jnp.max(jnp.stack(errors))


def _active_focks(focks, selections):
    return tuple(f[jnp.ix_(jnp.concatenate((o, v)), jnp.concatenate((o, v)))]
                 for f, (o, v) in zip(focks, selections))


def _reference_data(h1, eri, nocc):
    """Validated full reference frames before projecting any frozen orbitals."""
    if isinstance(nocc, tuple):
        (ha, hb), (gaa, gab, gbb) = validate_unrestricted_integrals(h1, eri)
        n = ha.shape[0]
        unrestricted_frozen_indices(n, nocc)
        na, nb = nocc
        fa = (ha + jnp.einsum("pqii->pq", gaa[:, :, :na, :na])
              - jnp.einsum("piiq->pq", gaa[:, :na, :na, :])
              + jnp.einsum("pqii->pq", gab[:, :, :nb, :nb]))
        fb = (hb + jnp.einsum("pqii->pq", gbb[:, :, :nb, :nb])
              - jnp.einsum("piiq->pq", gbb[:, :nb, :nb, :])
              + jnp.einsum("iipq->pq", gab[:na, :na]))
        energy = .5 * (jnp.trace((ha + fa)[:na, :na])
                       + jnp.trace((hb + fb)[:nb, :nb]))
        return (ha, hb), (gaa, gab, gbb), (fa, fb), energy
    else:
        h, g = validate_integrals(h1, eri)
        if isinstance(nocc, bool) or not isinstance(nocc, int) or not 0 <= nocc <= h.shape[0]:
            raise ValueError("nocc must be an integer between 0 and nmo")
        f = (h + 2 * jnp.einsum("pqii->pq", g[:, :, :nocc, :nocc])
             - jnp.einsum("piiq->pq", g[:, :nocc, :nocc, :]))
        energy = jnp.trace((h + f)[:nocc, :nocc])
        return (h,), (g,), (f,), energy


def prepare_integrals(h1, eri, *, nocc, frozen=None, nuclear_repulsion=0., frozen_gap_tol=1e-10,
                      max_memory=None, reserved_bytes=0):
    reserved = validate_reserved_bytes(reserved_bytes)
    if max_memory is not None:
        maximum = resolve_memory_mb(max_memory)
        hs, gs = (validate_unrestricted_integrals(h1, eri) if isinstance(nocc, tuple)
                  else tuple((x,) for x in validate_integrals(h1, eri)))
        ns = nocc if isinstance(nocc, tuple) else (nocc,)
        n = hs[0].shape[0]
        fr = (unrestricted_frozen_indices(n, nocc, frozen) if isinstance(nocc, tuple)
              else (frozen_indices(n, nocc, frozen),))
        counts = tuple(tuple(map(len, _active_orbitals(n, no, f))) for no, f in zip(ns, fr))
        pairs = ((0, 0),) if len(ns) == 1 else ((0, 0), (0, 1), (1, 1))
        blocks = sum(counts[a][0]*counts[a][1]*counts[b][0]*counts[b][1] for a, b in pairs)
        frames = sum(n*n+sum(c)**2+sum(c) for c in counts)
        workspace_bytes(maximum, resident_bytes=reserved+tree_storage_bytes(hs, gs, nuclear_repulsion)
            +(blocks+frames)*jnp.result_type(*hs, *gs).itemsize)
    hs, gs, focks, energy = _reference_data(h1, eri, nocc)
    energy = energy + nuclear_repulsion
    if isinstance(nocc, tuple):
        n = hs[0].shape[0]
        fr = unrestricted_frozen_indices(n, nocc, frozen)
        selections = tuple(active_indices(n, no, f) for no, f in zip(nocc, fr))
        (oa, va), (ob, vb) = selections
        gaa, gab, gbb = gs
        blocks = (gaa[jnp.ix_(oa, va, oa, va)], gab[jnp.ix_(oa, va, ob, vb)],
                  gbb[jnp.ix_(ob, vb, ob, vb)])
    else:
        h, g = hs[0], gs[0]
        selections = (active_indices(h.shape[0], nocc, frozen),)
        o, v = selections[0]
        blocks = (g[jnp.ix_(o, v, o, v)],)
    energies = tuple(jnp.diag(f)[jnp.concatenate((o, v))]
                     for f, (o, v) in zip(focks, selections))
    finite = (jnp.isfinite(energy) & jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))
               for x in (*focks, *gs)])))
    return MPIntegrals(energies, tuple(len(o) for o, _ in selections), blocks,
                       None, energy, canonical_error(focks), finite,
                       _active_focks(focks, selections),
                       reference_error(focks, nocc, frozen=frozen, orbital_basis="noncanonical",
                                       frozen_gap_tol=frozen_gap_tol))


def from_orbitals(coefficients, focks, nocc, reference_energy, *, frozen=None,
                  frozen_gap_tol=1e-10, max_memory=DEFAULT_MAX_MEMORY_MB,
                  eri=None, eri_pair_matrix=None, df_factors=None, direct_basis=None,
                  reserved_bytes=0):
    """Prepare MP2 occupied/virtual data from a real, supplied HF orbital frame.

    ``focks`` contains one restricted or two unrestricted full MO-frame Focks;
    ``reference_energy`` is the total HF energy, including nuclear repulsion.
    ``nocc`` is a static integer or (nalpha, nbeta) tuple. Frozen orbitals are
    removed only from the correlation space, preserving their Fock and energy
    contributions. No canonicalization or SCF source validation occurs here.

    Exactly one AO ERI representation is required. Native direct inputs retain
    only selected ovov blocks. Dense or packed DF input yields Qia factors. ``max_memory``
    plans all spin outputs and shared transform scratch. Caller-owned future
    amplitudes/resolvent arrays use ``reserved_bytes``; arbitrary outer AD
    and allocator residency remain separate from this known-array plan.
    """
    max_memory = resolve_memory_mb(max_memory)
    reserved = validate_reserved_bytes(reserved_bytes)
    unrestricted = isinstance(nocc, tuple)
    cs = tuple(map(jnp.asarray, coefficients)) if unrestricted else (jnp.asarray(coefficients),)
    if len(cs) != (2 if unrestricted else 1) or any(c.ndim != 2 for c in cs):
        raise ValueError("Supply one restricted or two unrestricted AO/MO coefficient matrices")
    if any(c.shape != cs[0].shape for c in cs):
        raise ValueError("Alpha and beta MO spaces must have equal dimensions")
    focks = tuple(map(jnp.asarray, focks))
    if len(focks) != len(cs) or any(f.shape != (c.shape[1], c.shape[1])
                                   for c, f in zip(cs, focks)):
        raise ValueError("Supply one full MO-frame Fock matrix for each coefficient matrix")
    reference_energy = jnp.asarray(reference_energy)
    if reference_energy.ndim != 0:
        raise ValueError("reference_energy must be scalar")
    if any(jnp.iscomplexobj(x) for x in (*cs, *focks, reference_energy)):
        raise NotImplementedError("MP requires real orbitals, Focks and reference energy")
    nmo = cs[0].shape[1]
    if unrestricted:
        ns = nocc
        fr = unrestricted_frozen_indices(nmo, ns, frozen)
    else:
        if isinstance(nocc, bool) or not isinstance(nocc, Integral) or not 0 <= nocc <= nmo:
            raise ValueError("nocc must be an integer between 0 and nmo")
        ns = (nocc,)
        fr = (frozen_indices(nmo, nocc, frozen),)
    if sum(x is not None for x in (eri, eri_pair_matrix, df_factors, direct_basis)) != 1:
        raise ValueError("Supply exactly one of eri, eri_pair_matrix, df_factors, direct_basis")
    host = isinstance(df_factors, HostRIFactors)
    if host and unrestricted:
        raise NotImplementedError("Host RI supports restricted MP2 only")
    eri, eri_pair_matrix, df_factors = (
        x if x is None or isinstance(x, HostRIFactors) else jnp.asarray(x)
        for x in (eri, eri_pair_matrix, df_factors))
    integral_dtype = (jnp.float64 if direct_basis is not None else
                      next(x.dtype for x in (eri, eri_pair_matrix, df_factors) if x is not None))
    dtype = jnp.result_type(*cs, *focks, integral_dtype)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise NotImplementedError("MP requires real integral data")
    # Denominators, accumulators and optional amplitudes must share the dtype
    # of the transformed interaction; native direct integrals are float64.
    original_focks = focks
    counts = tuple(tuple(map(len, _active_orbitals(nmo, no, f))) for no, f in zip(ns, fr))
    source = (eri, eri_pair_matrix, None if host else df_factors, direct_basis)
    frames = sum(c.shape[0]*(o+v)+(o+v)**2+(o+v) for c, (o, v) in zip(cs, counts))
    promotions = sum(f.size for f in focks if f.dtype != dtype)
    workspace_bytes(max_memory, resident_bytes=reserved+tree_storage_bytes(cs, focks, reference_energy, source)
                    +(frames+promotions)*dtype.itemsize)
    focks = tuple(f.astype(dtype) for f in focks)
    selections = tuple(active_indices(nmo, no, f) for no, f in zip(ns, fr))
    spaces = tuple(c[:, indices] for c, ov in zip(cs, selections) for indices in ov)
    energies = tuple(jnp.diag(f)[jnp.concatenate((o, v))]
                     for f, (o, v) in zip(focks, selections))
    active_focks = _active_focks(focks, selections)
    # Both transform paths charge their selected coefficient panels separately.
    frame_bytes = reserved+tree_storage_bytes(cs, original_focks, focks, reference_energy,
                                             selections, energies, active_focks)
    if df_factors is not None:
        provider = MOIntegralProvider(dict(zip("ovOV", spaces)), df_factors=df_factors,
                                      max_memory=max_memory, reserved_bytes=frame_bytes)
        requests = ("Qov", "QOV") if unrestricted else ("Qov",)
        ov_factors = provider.request_many(*requests)
        blocks = None
        # HostRIFactors validates the fixed input once before its first tile.
        finite_data = ov_factors if host else (df_factors, *ov_factors)
    else:
        pairs = ((0, 0), (0, 1), (1, 1)) if unrestricted else ((0, 0),)
        requests = tuple((2*a, 2*a+1, 2*b, 2*b+1) for a, b in pairs)
        blocks = transform_eri_blocks(spaces, requests, eri=eri, eri_pair_matrix=eri_pair_matrix,
            direct_basis=direct_basis, max_memory=max_memory, reserved_bytes=frame_bytes)
        ov_factors = None
        finite_data = (*blocks, *jax.tree.leaves(direct_basis))
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))
                              for x in (reference_energy, *cs, *focks, *finite_data)]))
    return MPIntegrals(energies, tuple(len(o) for o, _ in selections), blocks,
                       ov_factors, reference_energy, canonical_error(focks), finite,
                       active_focks, reference_error(
                           focks, nocc, frozen=frozen,
                           orbital_basis="noncanonical", frozen_gap_tol=frozen_gap_tol))


def _host_table(source):
    table = getattr(getattr(source, "_scf_inputs", None), "df_factors", None)
    return table if isinstance(table, HostRIFactors) else None


def from_scf(source, *, frozen=None, frozen_gap_tol=1e-10, max_memory=None, reserved_bytes=0):
    """Reuse current converged HF Focks and AO data without rebuilding J/K.

    This eager adapter validates the SCF source and occupations. The pure
    ``from_orbitals`` helper prepares selected correlation blocks, including
    exact native-direct inputs without a saved AO ERI tensor or pair matrix.
    UKS already owns a solved reference payload; it is read directly without
    invoking a reference builder. Legacy restricted JAX direct inputs retain
    their small-system packed AO reference path after a construction preflight.
    Fixed RHF host factors stream through AO-to-MO on the orbital device.
    The resulting occupied-virtual panel must fit the device budget.
    """
    max_memory = resolve_memory_mb(max_memory, source)
    reserved_bytes = validate_reserved_bytes(reserved_bytes)
    host = _host_table(source)
    context = jax.default_device(source.mo_coeff.device) if host is not None else nullcontext()
    with context:
        data = prepare_scf_source(source, max_memory=max_memory, reserved_bytes=reserved_bytes,
                                  allow_host_ri=host is not None)
        caller = reserved_bytes+tree_storage_bytes(source, exclude=(data.coefficients, data.focks,
                                                                   data.reference_energy, data.ao_kwargs))
        result = from_orbitals(data.coefficients, data.focks, data.nocc, data.reference_energy,
                               frozen=frozen, frozen_gap_tol=frozen_gap_tol,
                               max_memory=max_memory, reserved_bytes=caller, **data.ao_kwargs)
        if host is not None:
            # A temporary SCF source may release the weak callback owner on return.
            jax.block_until_ready(result.factors)
        return result
