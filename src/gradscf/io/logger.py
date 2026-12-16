"""Text formatting and strict JSON for scalar diagnostics. Energies are in Hartree."""
from math import isfinite
import json

import numpy as np


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, complex):
        return {"real": _json_value(value.real), "imag": _json_value(value.imag)}
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def encode(data):
    return json.dumps(_json_value(data), allow_nan=False)


def _format(value):
    if value is None:
        return "--"
    if isinstance(value, (float, np.floating)):
        return f"{value:.12g}"
    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=10, threshold=24, max_line_width=110)
    return str(value)


def summary(method, fields):
    order = ("reference_energy", "base_correlation_energy", "base_total_energy",
             "e2_same_spin", "e2_opposite_spin", "e2", "e3", "corrections",
             "connected_component", "singles_component", "triples_correction",
             "correlation_energy", "total_energy", "cis_energies", "cis_d_correction",
             "excitation_energies")
    fields = fields.copy()
    fields.pop("fingerprint", None)
    if "corrections" in fields and fields.get("order", 0) in (2, 3):
        fields.pop("corrections")  # E2 and E3 are already shown individually.
    keys = [name for name in order if name in fields]
    lines = [f"{method}   |   energies in Ha" if keys else method]
    for key in keys + [k for k in fields if k not in keys]:
        value = fields[key]
        display = f"{value:.12f}" if key in order and isinstance(value, float) else _format(value)
        lines.append(f"  {key:<30} {display}")
    return "\n".join(lines)


def cycle_line(row):
    header = "Cycle         Energy / Ha            |dE|       RMS(dD)       |g|\n" if row["cycle"] == 1 else ""
    values = [row.get(k) for k in ("energy", "energy_change", "density_rms", "gradient")]
    return header + f"{row['cycle']:5d} " + " ".join(
        f"{_format(v):>22}" if i == 0 else ("          --" if v is None else f"{v:12.4e}")
        for i, v in enumerate(values))


def iteration_line(row, columns):
    metrics = "  ".join(f"{key}={_format(row[key])}" for key in columns)
    return f"[{row['key']}] {row['method']} cycle {row['cycle']:4d}  {metrics}"


def training_line(fields):
    names = ("loss", "energy_mae", "gradient_step", "grad_norm", "scf_cycles", "update_accepted")
    return f"Step {fields['step']}  " + "  ".join(
        f"{k}={_format(fields[k])}" for k in names if fields.get(k) is not None)
