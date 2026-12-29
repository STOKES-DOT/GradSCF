"""TDDFT-ris and TDA-ris for closed-shell molecular singlets.

The default uses one s auxiliary per atom. The sibling risp namespace
adds p functions on non-H atoms for Coulomb only. See Zhou, Della Sala
and Parker, J. Phys. Chem. Lett. (2023), DOI 10.1021/acs.jpclett.2c03698.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp

from . import api
from ._ris_factors import build_ris_factors
from .._memory import DEFAULT_MAX_MEMORY_MB
from ..tddft._utils import _restricted_channel
from ..tddft.response import _needs_exchange_terms, _restricted_rsh_coefficients
from ..tddft.response_options import normalize_response_kernel_options
from ..tools.spectra import HARTREE_TO_EV


def _exchange_window(reference, cutoff_ev):
    """Static rectangular K space relative to LUMO/HOMO, as in PySCF-forge."""
    if cutoff_ev is None:
        return None
    _, _, energies = _restricted_channel(reference)
    if reference.fock_matrix is not None or isinstance(energies, jax.core.Tracer):
        raise ValueError("RIS K truncation needs fixed canonical orbitals. Disable it for geometry AD.")
    n = reference.nocc
    if n is None or not 0 < n < energies.size:
        raise ValueError("RIS K truncation requires occupied and virtual orbitals.")
    occ, vir = energies[:n], energies[n:]
    cutoff = cutoff_ev / HARTREE_TO_EV
    # Only the two static counts and ordering check cross the device boundary.
    counts = (jnp.all(jnp.diff(energies) >= -1.e-12),
              jnp.sum(vir[0] - occ <= cutoff), jnp.sum(vir - occ[-1] <= cutoff))
    if isinstance(counts[0], jax.core.Tracer):
        raise ValueError("Prepare a fixed RIS exchange window outside JAX transformations.")
    ordered, no, nv = jax.device_get(counts)
    if not ordered or not no or not nv:
        raise ValueError("RIS K truncation requires sorted energies and a cutoff covering the HOMO-LUMO gap.")
    return int(no), int(nv)


def _prepare_reference(reference, spec, basis, *, cart, options, integral_device, functional):
    """Attach only the live response factors. Never modify the SCF reference."""
    rsh = _restricted_rsh_coefficients(reference)
    fraction = getattr(functional, "exact_exchange_fraction", reference.exact_exchange_fraction)
    exchange = _needs_exchange_terms(fraction) if rsh is None else any(rsh[1:])
    if not exchange and options.ris_k_cutoff_ev is not None:
        raise ValueError("An exchange cutoff requires a hybrid functional.")
    window = _exchange_window(reference, options.ris_k_cutoff_ev)
    j, k = build_ris_factors(spec, basis, cart=cart, options=options,
                             integral_device=integral_device, include_exchange=exchange, rsh=rsh)
    return replace(reference, response_df_factors_j=j, response_df_factors_k=k,
                   response_df_metadata=(options.ris_signature, rsh, window))


class _MinimalBasis:
    """The auxiliary fit changes the excited-state kernel only."""

    _mode = "ris"

    def __init__(self, mf, *, theta=0.2, k_cutoff_ev=None, exclude_hydrogen=False,
                 aux_chunk_size=256, storage="auto", **kwargs):
        if "response_kernel_options" in kwargs:
            raise TypeError("Use the RIS driver keywords or pass response_kernel_options to tdscf.TDA/TDDFT.")
        options = normalize_response_kernel_options(dict(
            two_electron_mode=self._mode, ris_theta=theta, ris_k_cutoff_ev=k_cutoff_ev,
            ris_exclude_hydrogen=exclude_hydrogen, ris_aux_chunk_size=aux_chunk_size,
            ris_storage=storage),
            default_max_memory=getattr(mf, "max_memory", DEFAULT_MAX_MEMORY_MB))
        super().__init__(mf, response_kernel_options=options, **kwargs)


class TDA(_MinimalBasis, api.TDA):
    """Tamm-Dancoff approximation with s/s minimal auxiliary fits."""


class TDDFT(_MinimalBasis, api.TDDFT):
    """Full A/B response with s/s minimal auxiliary fits."""
