"""Molecular SCF diagnostics and validated, fixed-basis density warm starts."""
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

from . import progress
from .archive import load
from ._hooks import tracing


def fingerprint(mf, spec):
    # Match the AO density's physical frame. Solver tolerances and placement may change.
    identity = (type(mf).__name__, spec.symbols, spec.coords_bohr, spec.charge,
                spec.spin, mf.mol.cart, mf.mol.basis)
    return progress.fingerprint(*identity)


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


@dataclass(frozen=True)
class _DensityWriter:
    path: Path
    identity: str
    offset: int
    interval: int

    def _save(self, step, density, rms, gradient):
        progress.write_progress(
            self.path, method="SCF-density", identity=self.identity, step=int(step),
            arrays={"density_matrix": np.asarray(density)},
            fields={"density_rms": float(rms), "gradient_norm": float(gradient)})

    def __call__(self, cycle, density, metrics, final):
        # Gate on the device before transferring a matrix. Only this I/O
        # branch receives detached values. No data returns to the SCF solve.
        step = cycle + self.offset

        def save(_):
            args = jax.tree.map(jax.lax.stop_gradient,
                                (step, density, metrics.density_rms, metrics.gradient))
            jax.experimental.io_callback(self._save, None, *args, ordered=True)

        jax.lax.cond(final | (step % self.interval == 0), save, lambda _: None, None)


def density_progress(mf, spec, config, resume, progress_file, interval):
    """Recover a density seed only. The new solve rebuilds Fock and DIIS."""
    interval = progress.checked_interval(mf, None, resume, progress_file, interval)
    identity = progress.fingerprint(
        "restricted-density-v1", fingerprint(mf, spec), spec.charges, config.xc_spec,
        mf.grids_level, mf.grid_screen_tol, config.jk_backend, config.auxbasis,
        config.only_dfj, config.df_tol, config.df_max_rank, config.direct_scf_tol,
        jax.config.x64_enabled)
    density, offset = None, 0
    if resume is not None:
        state = progress.read_progress(resume, method="SCF-density", identity=identity)
        offset = state.fields["step"]
        density = state.arrays.get("density_matrix")
        dtype = np.float64 if jax.config.x64_enabled else np.float32
        if (density is None or density.dtype != dtype or density.ndim != 2
                or density.shape[0] != density.shape[1] or not np.isfinite(density).all()):
            raise ValueError("Invalid restricted SCF progress density")
        density = jax.device_put(density, mf._response_device())
    writer = None
    if progress_file is not None:
        path = Path(progress_file).resolve()
        if path.exists() and (resume is None or Path(resume).resolve() != path):
            raise ValueError("Use a new progress_file or resume the existing progress_file")
        writer = _DensityWriter(path, identity, offset, interval)
    return density, writer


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
                jk_backend=str(mf.jk_backend), grids_level=mf.grids_level,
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
