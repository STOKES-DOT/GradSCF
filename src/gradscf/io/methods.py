"""Adapters read completed results without triggering lazy electronic properties."""
from . import posthf, scf


def _select(result, names):
    return {key: value for key in names.split() if (value := getattr(result, key, None)) is not None}


def collect(family, obj, level, output=None):
    restart = level in ("restart", "full")
    arrays, extra = {}, {}
    if family == "scf":
        return scf.collect(obj, level)
    if family in ("rogw", "xbse"):
        result = output
    elif family in ("td", "bse", "gw", "pbc_scf", "pbc_td", "ofdft"):
        result = getattr(obj, "result", None)
    else:
        return posthf.collect(family, obj, level, output)
    name = type(obj).__name__
    if family == "ofdft":
        data = _select(result, "total_energy chemical_potential electron_number grid_electron_number "
                       "residual_norm converged iterations")
        data.update({k + "_energy": v for k, v in result.components._asdict().items()})
        if restart:
            arrays = _select(result, "coefficients amplitude")
        if level == "full":
            extra = _select(result, "density")
    elif family == "pbc_scf":
        name = "PBC " + name
        data = _select(result, "total_energy converged cycles free_energy entropy chemical_potential")
        if restart:
            arrays = _select(result, "mo_coeff_spin mo_energy_spin mo_occ_spin density_spin")
    elif family == "pbc_td":
        name = "PBC " + name
        data = dict(excitation_energies=obj.e, converged=obj.converged)
        if restart:
            arrays = {f"amplitudes_{i}": a for i, a in enumerate(obj.xy) if a is not None}
    elif family in ("td", "bse"):
        data = _select(result, "excitation_energies posthoc_correction converged root_converged residual_norms stable "
                       "response_valid screening_valid min_screening_gap singlet amplitude_response "
                       "stability_certified stability_margins stability_residual_norms")
        if restart:
            arrays = _select(result, "amplitudes x_amplitudes y_amplitudes amplitudes_alpha "
                             "amplitudes_beta x_amplitudes_alpha x_amplitudes_beta "
                             "y_amplitudes_alpha y_amplitudes_beta")
    elif family == "xbse":
        name = "X-BSE"
        data = _select(result, "reference_root reference_shift reference_weight missing_weight reference_valid")
        for spin, sector in result.sectors.items():
            prefix = f"spin2_{spin}_"
            data[prefix + "energies"] = sector.e
            for key, value in _select(sector.roots, "converged residual_norms response_valid").items():
                data[prefix + key] = value
            if restart and sector.roots.vectors is not None:
                arrays[prefix + "vectors"] = sector.roots.vectors
    else:
        data = _select(result, "converged method n_iter nw beta chemical_potential correlation_energy "
                       "total_energy fixed_point_residual particle_number_error starting_point frequency")
        if family == "gw" and hasattr(obj, "method"):
            data.setdefault("method", obj.method)
        if family == "rogw":
            name = "RO-GW"
            data["qp_energy"] = result.qp_energy
            result = result.gw
        elif result.mo_energy is not None:
            data["qp_energy"] = result.mo_energy
        data.update(_select(result, "qp_computed_mask converged_mask qp_residual qp_weight qp_branch_valid"))
        if restart:
            arrays = _select(result, "mo_coeff screening_energy density_matrix")
        if level == "full":
            extra = _select(result, "sigma_qp self_energy_iw green_iw fock_mo sigma_moment")
    return name, data, arrays, extra
