"""Packed and streamed response-only fits for molecular TDDFT-ris and risp."""

from functools import partial
from math import isfinite

import jax

from .._memory import array_device, workspace_bytes
from ..integrals.basis.auxiliary import _minimal_ris_auxbasis
from ..integrals.basis.library import prepare_basis
from ..integrals.molecular.density_fitting import make_auxiliary_plan, ri_whitening_workspace_bytes
from ..integrals.plan import _validate_omega


def build_ris_factors(spec, basis, *, cart, options, integral_device, include_exchange, rsh=None):
    """Return live J and optional K fits in the parent AO representation.

    Both basis sets follow spec.coords_bohr. Shell data and range coefficients
    are static. For a range-separated hybrid K already includes its interaction
    weights. Global hybrids apply their exchange fraction in the TD action.
    """
    orbital, params = prepare_basis(spec, basis, cart=cart)

    def shells(fit):
        return _minimal_ris_auxbasis(spec.symbols, theta=options.ris_theta,
                                     fitting_basis=fit, exclude_hydrogen=options.ris_exclude_hydrogen)

    j_shells = shells(options.ris_j_fit)
    k_shells = shells(options.ris_k_fit) if include_exchange else j_shells
    same = k_shells == j_shells
    aux_j = prepare_basis(spec, j_shells, cart=cart)
    aux_k = aux_j if same else prepare_basis(spec, k_shells, cart=cart)
    if rsh is not None:
        omega, lr, sr = rsh
        omega = _validate_omega(omega)
        if (not all(map(isfinite, (lr, sr))) or omega <= 0. or min(lr, sr) < 0.
                or include_exchange != (lr != 0. or sr != 0.)):
            raise ValueError("Invalid RIS range-separated exchange coefficients.")

    # Budget packed AO pairs before dispatch. The second fit must coexist
    # with J and a mixed K can require both unwhitened interaction tables.
    pairs = orbital.nao * (orbital.nao + 1) // 2
    nj, nk = aux_j[0].nao, aux_k[0].nao
    peak = ri_whitening_workspace_bytes(nj, pairs)
    if include_exchange and (not same or rsh is not None):
        work = ri_whitening_workspace_bytes(nk, pairs)
        if rsh is not None:
            work += 8 * nk * (pairs + nk)
        peak = max(peak, 8 * nj * pairs + work)
    budget = workspace_bytes(options.max_memory, device=array_device(params.centers))
    if options.ris_storage == "stream" or (options.ris_storage == "auto" and peak > budget//2):
        from ..tddft._ris_stream import stream_fit

        shared = include_exchange and same and rsh is None
        j = stream_fit(orbital, params, aux_j, integral_device, budget,
                       options.ris_aux_chunk_size, exchange=shared)
        if not include_exchange or shared:
            return j, j if shared else None
        k = stream_fit(orbital, params, aux_k, integral_device, budget,
                       options.ris_aux_chunk_size, exchange=True, rsh=rsh)
        return j, k
    if peak > budget:
        raise ValueError("Packed RIS factors exceed the memory budget. Use auto or stream.")

    # Only topology and operator choices specialize the compiled program.
    # Keep coordinates and basis arrays live, including in the reverse pass.
    j, k = _fit(orbital, aux_j[0], aux_k[0], params, aux_j[1], aux_k[1],
                integral_device=integral_device, exchange=include_exchange, rsh=rsh)
    return j, j if same and include_exchange and rsh is None else k


@partial(jax.jit, static_argnums=(0, 1, 2),
         static_argnames=("integral_device", "exchange", "rsh"))
def _fit(orbital, top_j, top_k, params, p_j, p_k, *, integral_device, exchange, rsh):
    def plan(top, omega=0.):
        return make_auxiliary_plan(orbital, top, omega=omega, integral_device=integral_device)

    bare = plan(top_j)
    same = top_j == top_k
    if not exchange or rsh is None:
        j = bare.geometry_factors(params, p_j)
        k = None if not exchange or same else plan(top_k).geometry_factors(params, p_k)
        return j, k

    # At finite rank the interaction must be mixed before whitening.
    omega, lr, sr = rsh
    if same and sr:
        raw = bare.evaluate_geometry(params, p_j)
        j = bare._whiten_geometry(*raw, 1.e-12)
    else:
        j = bare.geometry_factors(params, p_j)
        raw = plan(top_k).evaluate_geometry(params, p_k) if sr else None
    if lr == sr:
        k = j if same else bare._whiten_geometry(*raw, 1.e-12)
        return j, sr**.5 * k
    long_range = plan(top_k, omega)
    attenuated = long_range.evaluate_geometry(params, p_k)
    mixed = (tuple(lr * x for x in attenuated) if not sr else
             tuple(sr * v + (lr - sr) * x for v, x in zip(raw, attenuated)))
    return j, long_range._whiten_geometry(*mixed, 1.e-12, omega=omega)
