"""Read completed molecular post-HF results without evaluating properties."""


def _select(result, *names):
    return {key: getattr(result, key) for key in names}


def _amplitudes(**blocks):
    """Keep unrestricted spin blocks separate, even when dimensions coincide."""
    arrays = {}
    for name, value in blocks.items():
        if isinstance(value, tuple):
            spins = ("a", "b") if len(value) == 2 else ("aa", "ab", "bb")
            arrays.update((f"{name}_{s}", a) for s, a in zip(spins, value, strict=True))
        elif value is not None:
            arrays[name] = value
    return arrays


def _cc_name(obj):
    return ("U" if isinstance(obj.reference.nocc, tuple) else "") + obj.method.upper()


def _active_energies(fields, source):
    # An explicit integral Hamiltonian has no implicit HF reference. A KS total
    # is also unsuitable for computing a wavefunction correlation energy.
    if str(getattr(source, "xc", "")).lower() == "hf" and source.e_tot is not None:
        fields["reference_energy"] = source.e_tot
        if fields["total_energy"] is not None:
            fields["correlation_energy"] = fields["total_energy"] - source.e_tot


def collect(family, obj, level, output=None):
    """Return the method name, compact report and selected existing tensors."""
    result = obj.result
    restart = level in ("restart", "full")
    arrays, extra = {}, {}
    if family == "mp":
        name = f"{'U' if obj._unrestricted else ''}MP{obj.order}"
        fields = _select(result, "reference_energy", "correlation_energy", "total_energy",
                         "corrections", "e2", "min_abs_denominator", "canonical_error",
                         "residual_norm", "valid")
        # The spin components partition E2 only. E3 is a zero placeholder for MP2.
        fields.update(order=obj.order, e2_same_spin=result.same_spin_energy,
                      e2_opposite_spin=result.opposite_spin_energy)
        if obj.order >= 3:
            fields["e3"] = result.e3
        if level == "full":
            extra = _amplitudes(t2=result.t2)
            extra["wavefunction_coefficients"] = result.wavefunction_coefficients
    elif family == "cc":
        name = _cc_name(obj)
        fields = _select(result, "reference_energy", "correlation_energy", "total_energy",
                         "iterations", "energy_change", "residual_norm", "converged",
                         "min_abs_denominator")
        if restart:
            fields["fingerprint"] = obj.restart_fingerprint()
            arrays = _amplitudes(t1=result.t1, t2=result.t2)
    elif family == "cc_lambda":
        name = _cc_name(obj) + " Lambda"
        fields = _select(obj.lambda_result, "residual_norm", "converged")
        if restart:
            arrays = _amplitudes(l1=obj.l1, l2=obj.l2)
    elif family == "cc_triples":
        from ..cc.triples import TRIPLES_VARIANTS

        name = TRIPLES_VARIANTS[int(output.variant_id)].upper()
        if isinstance(obj.reference.nocc, tuple):
            name = "U" + name
        fields = _select(output, "connected_component", "singles_component",
                         "min_abs_denominator", "cc_residual_norm", "canonical_error", "valid")
        fields.update(reference_energy=result.reference_energy,
                      base_correlation_energy=result.correlation_energy,
                      base_total_energy=result.total_energy,
                      triples_correction=output.energy,
                      correlation_energy=result.correlation_energy + output.energy,
                      total_energy=result.total_energy + output.energy)
    elif family == "eom":
        name = f"EOM-{obj.sector.upper()}-CCSD"
        raw = getattr(result, "raw_result", result)
        fields = _select(raw, "converged", "residual_norms", "left_residual_norms",
                         "iterations", "restarts", "ground_valid")
        fields.update(sector=obj.sector, response_valid=result.response_valid)
        if result.energies is None:
            fields.update(_select(result, "eigenvalue_sum", "boundary_gap"))
            if level == "full":
                extra["projection"] = result.projection
        else:
            # IP and EA are signed E(N +/- 1) - E(N), not optical gaps.
            key = "excitation_energies" if obj.sector == "ee" else "energy_differences"
            fields[key] = result.energies
            if restart:
                arrays = _select(result, "right_vectors", "left_vectors")
    elif family == "ci":
        name = type(obj).__name__
        fields = _select(result, "reference_energy", "residual_norms", "converged")
        fields.update(total_energy=obj.e_tot, correlation_energy=obj.e_corr,
                      nroots=obj.nroots, determinant_count=obj.space.size,
                      max_excitation=obj.max_excitation, excitation_ranks=obj.excitation_ranks)
        if restart:
            arrays["ci_coeff"] = result.coefficients
    elif family in ("cis", "cis_d"):
        cis = obj.cis_result if family == "cis_d" else result
        name = "UCIS" if isinstance(cis.amplitudes, tuple) else "CIS"
        fields = dict(excitation_energies=result.excitation_energies, nroots=obj.nroots,
                      singlet=getattr(cis, "singlet", None), residual_norms=cis.residual_norms,
                      converged=cis.converged)
        if family == "cis_d":
            name = "CIS(D)"
            fields.update(cis_energies=result.cis_energies, cis_d_correction=result.corrections,
                          min_abs_denominators=result.min_abs_denominators, valid=result.valid)
        if restart:
            arrays = _amplitudes(amplitudes=cis.amplitudes)
    elif family == "fci":
        name = "FCI"
        fields = _select(result, "residual_norms", "converged", "response_valid", "energy_sum")
        fields.update(total_energy=obj.e_tot, core_energy=result.ecore, nroots=obj.nroots,
                      determinant_count=obj.space.size, norb=obj.space.norb, nelec=obj.space.nelec)
        _active_energies(fields, getattr(obj, "source", None))
        if restart:
            arrays["ci_coeff"] = result.coefficients
            if level == "full":
                extra["projection"] = result.projection
    elif family == "mc":
        name = type(obj).__name__
        fields = _select(result, "total_energy", "active_energy", "ci_residual", "converged",
                         "gap", "iterations", "response_valid")
        fields.update(spin2=obj.spin2, ncas=obj.ncas, nelecas=obj.nelecas,
                      csf_count=result.space.graph.dimension)
        _active_energies(fields, obj.mf)
        if restart:
            from .scf import fingerprint
            fields["fingerprint"] = fingerprint(obj.mf, obj.mf._spec())
            arrays = _select(result, "mo_coeff", "ci_coeff", "core", "active")
            if level == "full":
                extra["orbital_gradient"] = result.orbital_gradient
    else:
        raise ValueError(f"Unsupported post-HF record family {family!r}")
    return (name, {k: v for k, v in fields.items() if v is not None},
            {k: v for k, v in arrays.items() if v is not None},
            {k: v for k, v in extra.items() if v is not None})
