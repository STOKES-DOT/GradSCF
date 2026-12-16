"""Molecular SCF diagnostics and validated, fixed-basis density warm starts."""
from dataclasses import fields, is_dataclass
import hashlib
import json

import jax
import numpy as np

from .archive import load
from ._hooks import tracing


def _canonical(value):
    if is_dataclass(value):
        return {f.name: _canonical(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical(x) for x in value]
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        a = np.asarray(value)
        return [str(a.dtype), a.shape, hashlib.sha256(a.tobytes()).hexdigest()]
    return value


def fingerprint(mf, spec):
    # Match the AO density's physical frame. Solver tolerances and placement may change.
    identity = (type(mf).__name__, spec.symbols, spec.coords_bohr, spec.charge,
                spec.spin, mf.mol.cart, mf.mol.basis)
    data = json.dumps(_canonical(identity), sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def warm_density(mf, spec):
    if not mf.chkfile:
        raise ValueError("init_guess='chkfile' requires a GradSCF checkpoint path")
    if tracing():
        raise ValueError("Load a checkpoint outside JAX transforms and pass the density as init_guess")
    state = load(mf.chkfile, arrays=("density_matrix",))
    if not state.fields.get("converged") or state.fields.get("fingerprint") != fingerprint(mf, spec):
        raise ValueError("SCF checkpoint fingerprint or convergence mismatch")
    density = state.density_matrix
    if not np.isfinite(density).all():
        raise ValueError("Non-finite checkpoint density")
    return density


def history(mf):
    if mf.last_record is not None:
        return mf.last_record.history
    raw = getattr(mf.scf_result, "history", None)
    if raw is None:
        return {}
    entries = {name: value for name, value in raw._asdict().items()
               if name != "iterates" and value is not None}
    values = {name: np.asarray(value)[:int(mf.cycles)] for name, value in jax.device_get(entries).items()}
    if len(values["energy_change"]):
        values["energy_change"] = values["energy_change"].copy()
        values["energy_change"][0] = np.nan  # No previous physical cycle.
    return values


def collect(mf, level):
    result = mf.scf_result
    if result is None or mf.e_tot is None:
        raise ValueError("Run SCF before saving a result")
    spec = mf._spec()
    data = dict(total_energy=mf.e_tot, converged=mf.converged, cycles=mf.cycles,
                xc=mf.xc if isinstance(mf.xc, str) else type(mf.xc).__name__,
                jk_backend=mf.jk_backend, grids_level=mf.grids_level,
                execution_device=mf.execution_device, dtype=str(mf.mo_coeff.dtype),
                atoms=" ".join(spec.symbols), charge=spec.charge, spin=spec.spin,
                cart=mf.mol.cart, basis=mf.mol.basis if isinstance(mf.mol.basis, str) else "custom",
                conv_tol=mf.conv_tol, conv_tol_grad=mf.conv_tol_grad,
                conv_tol_density=mf.conv_tol_density)
    device = getattr(mf.mo_coeff, "device", None)
    if hasattr(device, "platform"):
        data["orbital_device"] = device.platform
    if isinstance(mf.auxbasis, str):
        data["auxbasis"] = mf.auxbasis
    if mf.jk_backend == "direct" or mf.only_dfj:
        data["direct_scf_tol"] = mf.direct_scf_tol
    for name in ("electronic_energy", "nuclear_repulsion", "xc_energy", "dispersion_energy",
                 "exact_exchange_fraction", "range_separated_coefficients", "orbital_gradient_norm",
                 "advance_evaluations", "fresh_evaluations"):
        value = getattr(result, name, None)
        if value is not None:
            data[name] = value
    arrays, extra = {}, {}
    if level in ("restart", "full"):
        data["fingerprint"] = fingerprint(mf, spec)
        arrays.update(coords_bohr=spec.coords_bohr, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ,
                      mo_energy=mf.mo_energy)
        if hasattr(result, "density_matrix_alpha"):
            arrays["density_matrix"] = (result.density_matrix_alpha, result.density_matrix_beta)
        else:
            arrays["density_matrix"] = result.density_matrix
        if level == "full":
            for name in ("fock_matrix", "fock_matrix_alpha", "fock_matrix_beta",
                         "overlap_matrix", "hcore_matrix"):
                if hasattr(result, name):
                    extra[name] = getattr(result, name)
    return type(mf).__name__, data, arrays, extra
