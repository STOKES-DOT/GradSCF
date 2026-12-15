from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from gradscf.scf.inputs.types import GeometryGradPolicy, validate_df_omega
from ..data.molecule import MoleculeSpec, parse_molecule_spec
from ..dft.xc import hybrid_coeff, parse_xc, xc_type
from ..integrals.basis.cartesian import DEFAULT_GRID_MAX_L
from gradscf.dft.hfx import _local_hfx_features_from_basis_dm
from gradscf.dft.pt2 import (
    _local_pt2_feature_and_fock_response_from_restricted_orbitals,
    _local_pt2_feature_from_unrestricted_orbitals,
)
from .core import _contains_jax_tracer, _host_float_unless_traced
from gradscf.scf.inputs.assembly import build_rks_integral_inputs, build_uks_integral_inputs
from .molecules import QuadratureGrid, RestrictedMolecule, UnrestrictedMolecule
from .rks import RKSConfig, run_rks_from_integrals
from .uks import UKSConfig, run_uks_from_integrals
from .rsh import local_xc_spec, rsh_preset


def _host_array(value: Any, dtype: Any | None = None) -> np.ndarray:
    return np.asarray(value if isinstance(value, np.ndarray) else jax.device_get(value), dtype=dtype)


def _validate_reference_grid_options(config, *, cart, compute_local_hfx_features):
    if config.grid_screen_tol > 0 and xc_type(local_xc_spec(config.xc_spec)) != "HF":
        raise NotImplementedError(
            "Response export for screened XC is not implemented; use grid_screen_tol=0.")
    if compute_local_hfx_features and getattr(config.execution_plan, "strict_gpu", False):
        raise NotImplementedError("Strict GPU cannot evaluate local HFX Rinv features")
    if compute_local_hfx_features and not cart:
        raise NotImplementedError("Local HFX reference features require Cartesian AOs.")


def _restricted_reference_array_packaging(
    *,
    mo_coeff: Any,
    mo_occ: Any,
    mo_energy: Any,
    half_dm: Any,
    h1e: Any,
    atom_coords: Any,
    atom_charges: Any,
    overlap: Any,
    df_factors: Any | None,
    dtype: Any,
    device_arrays: bool = False,
) -> dict[str, Any]:
    convert = jnp.asarray if device_arrays else _host_array
    stack = jnp.stack if device_arrays else np.stack
    mo_coeff_arr = convert(mo_coeff, dtype)
    mo_occ_arr = convert(mo_occ, dtype)
    mo_energy_arr = convert(mo_energy, dtype)
    half_dm_arr = convert(half_dm, dtype)
    return {
        "mo_coeff": stack([mo_coeff_arr, mo_coeff_arr], axis=0),
        "mo_occ": stack([mo_occ_arr, mo_occ_arr], axis=0),
        "mo_energy": stack([mo_energy_arr, mo_energy_arr], axis=0),
        "rdm1": stack([half_dm_arr, half_dm_arr], axis=0),
        "h1e": convert(h1e, dtype),
        "atom_coords": convert(atom_coords, dtype),
        "atom_charges": convert(atom_charges, dtype),
        "overlap_matrix": convert(overlap, dtype),
        "df_factors": None if df_factors is None else convert(df_factors, dtype),
    }


def _empty_rep_tensor_like(overlap: Any, *, device_arrays: bool = False):
    zeros = jnp.zeros if device_arrays else np.zeros
    return zeros((0, 0, 0, 0), dtype=overlap.dtype)


def _response_needs_laplacian(config, requested):
    return (xc_type(local_xc_spec(config.xc_spec)) == "MGGA"
            if requested is None else requested)


def _missing_response_grid(inputs, needs_ao_laplacian):
    return inputs.grid_ao is None and (
        inputs.grid_weights.size == 0
        or (needs_ao_laplacian and inputs.ao_laplacian is None)
    )


def complete_restricted_response_inputs(inputs, spec, basis, *, cart=True,
        require_grid=False, config=None, grids_level=0, max_l=DEFAULT_GRID_MAX_L, needs_ao_laplacian=None):
    """Lazily complete reference data without replacing spatial SCF inputs.

    Ordinary HF energies need no quadrature. Reference/feature consumers can
    request the existing dense/streamed grid representation after SCF, retaining
    S/H/ERI, RI factors, direct providers and the solved orbital state.
    """
    from ..integrals import prepare_basis, make_plan
    from ..integrals.backends.native.jk import NativeDirectBasis
    from ..integrals.grids.blocks import AOGrid

    cfg = RKSConfig(xc_spec="hf") if config is None else config
    laplacian = require_grid and _response_needs_laplacian(cfg, needs_ao_laplacian)
    direct = inputs.direct_basis
    topology = parameters = None
    replan_streamed = laplacian and type(inputs.grid_ao) is AOGrid
    if require_grid and (_missing_response_grid(inputs, laplacian) or replan_streamed):
        from .inputs import assembly
        from .._memory import tree_storage_bytes

        ao_transform = inputs.ao_transform
        if not cart and ao_transform is None and inputs.overlap.shape[0] != inputs.basis.nao:
            from ..integrals.basis import cartesian_to_spherical

            if type(direct) is NativeDirectBasis:
                topology = direct.plan.topology
            else:
                topology, parameters = prepare_basis(spec, basis, cart=False)
            ao_transform = cartesian_to_spherical(topology)
        names = ("overlap", "hcore", "eri", "eri_pair_matrix", "df_factors", "df_factors_lr",
                 "direct_basis", "dipole_integrals", "init_density",
                 "init_density_alpha", "init_density_beta", "init_mo_coeff",
                 "init_mo_coeff_alpha", "init_mo_coeff_beta")
        resident = tree_storage_bytes(*(getattr(inputs, name, None) for name in names))
        grid_options = dict(needs_ao_laplacian=laplacian,
            grid_block_size=cfg.grid_block_size, grid_max_memory=cfg.grid_max_memory,
            max_memory=cfg.max_memory, scf_max_cycle=cfg.max_cycle,
            scf_history_matrices=6 if hasattr(inputs, "nalpha") else 2,
            fixed_workspace_bytes=resident)
        if inputs.grid_weights.size == 0:
            context = assembly._prepare_basis_grid_context(
                spec=spec, basis=basis, max_l=max_l, grids_level=grids_level,
                needs_grid=True, ao_transform=ao_transform, **grid_options)
            ao, derivative, lap = assembly._grid_ao_payload(context, needs_ao_laplacian=laplacian)
            inputs = replace(inputs, coords=context.coords, grid_weights=context.grid_weights,
                ao=ao, ao_deriv1=derivative, ao_laplacian=lap, grid_ao=context.grid_ao,
                ao_transform=ao_transform)
        else:
            from .inputs.grid import _dense_ao_payload, _streamed_grid

            previous = inputs.grid_ao if replan_streamed else None
            provider = _streamed_grid(inputs.basis, inputs.coords, inputs.grid_weights,
                _keep_streamed=replan_streamed, _existing_provider=previous,
                _resident_arrays=(inputs.ao, inputs.ao_deriv1), ao_transform=ao_transform,
                **grid_options)
            if replan_streamed:
                if provider is not None and provider is not previous:
                    inputs = replace(inputs, grid_ao=provider)
            elif provider is None:
                _, _, laplacian_ao = _dense_ao_payload(
                    inputs.basis, inputs.coords, needs_ao_laplacian=True,
                    evaluate=assembly.evaluate_cartesian_ao_with_derivatives,
                    ao_transform=ao_transform)
                inputs = replace(inputs, ao_laplacian=laplacian_ao)
            else:
                nao = inputs.overlap.shape[0]
                inputs = replace(inputs, grid_ao=provider,
                    ao=jnp.zeros((0, nao), dtype=inputs.ao.dtype),
                    ao_deriv1=jnp.zeros((4, 0, nao), dtype=inputs.ao_deriv1.dtype))
    if inputs.dipole_integrals is not None:
        return inputs
    if getattr(cfg.execution_plan, "strict_gpu", False):
        from ..integrals.backends.native.one_electron import one_electron
        if type(direct) is NativeDirectBasis:
            plan, parameters = direct.plan, direct.parameters
        else:
            if topology is None:
                topology, parameters = prepare_basis(spec, basis, cart=cart)
            plan = make_plan(topology)
        return replace(inputs, dipole_integrals=one_electron(plan, parameters, include_dipole=True)[3])
    if type(direct) is NativeDirectBasis:
        return replace(inputs, dipole_integrals=direct.plan.evaluate("dipole", direct.parameters))
    if topology is None:
        topology, parameters = prepare_basis(spec, basis, cart=cart)
    dipole = make_plan(topology).evaluate('dipole',parameters)
    return replace(inputs,dipole_integrals=dipole)


def _build_restricted_reference(
    *,
    atom: Any,
    basis: Any,
    xc_spec: str = "pbe",
    unit: str = "Angstrom",
    charge: int = 0,
    spin: int = 0,
    cart: bool = True,
    grids_level: int = 0,
    max_l: int = DEFAULT_GRID_MAX_L,
    rks_config: RKSConfig | None = None,
    grid_ao_backend: Literal["jax"] = "jax",
    integral_backend: str = "libcint",
    libcint_geometry_grad_policy: GeometryGradPolicy = "analytic",
    energy_target: float | None = None,
    compute_local_hfx_features: bool = False,
    compute_local_hfx_aux: bool = False,
    compute_local_pt2_features: bool = False,
    hfx_omega_values: tuple[float, ...] = (0.0, 0.4),
    hfx_chunk_size: int = 512,
    include_dipole_integrals: bool = True,
    init_guess: Any = "hcore",
    chkfile: str | None = None,
    init_guess_sap_basis: Any | None = None,
    init_guess_chkfile_project: bool | None = None,
    verbose: int = 0,
    scf_inputs: Any | None = None,
    scf_result: Any | None = None,
    needs_ao_laplacian: bool | None = None,
    device_arrays: bool = False,
    **mol_kwargs: Any,
) -> RestrictedMolecule:
    """Build a restricted strict-JAX RKS reference directly from molecule specs."""

    if scf_result is not None and scf_inputs is None:
        raise ValueError('A cached SCF result requires the inputs from the same calculation.')

    xc_spec_resolved = str(xc_spec)
    parse_xc(local_xc_spec(xc_spec_resolved))
    cfg = RKSConfig(xc_spec=xc_spec_resolved) if rks_config is None else rks_config
    if cfg.xc_spec != xc_spec_resolved:
        cfg = replace(cfg, xc_spec=xc_spec_resolved)
    _validate_reference_grid_options(cfg, cart=cart,
        compute_local_hfx_features=compute_local_hfx_features)

    rsh = rsh_preset(xc_spec_resolved)
    exact_exchange_fraction = (rsh.default_sr_hf_fraction if rsh is not None
                               else float(hybrid_coeff(xc_spec_resolved)))
    if scf_inputs is None:
        scf_inputs = build_rks_integral_inputs(
            atom=atom,
            basis=basis,
            config=cfg,
            xc_spec=xc_spec_resolved,
            unit=unit,
            charge=charge,
            spin=spin,
            cart=cart,
            grids_level=grids_level,
            max_l=max_l,
            grid_ao_backend=grid_ao_backend,
            integral_backend=integral_backend,
            libcint_geometry_grad_policy=libcint_geometry_grad_policy,
            include_dipole_integrals=include_dipole_integrals,
            init_guess=init_guess,
            chkfile=chkfile,
            init_guess_sap_basis=init_guess_sap_basis,
            init_guess_chkfile_project=init_guess_chkfile_project,
            verbose=verbose,
            **mol_kwargs,
        )
    laplacian = _response_needs_laplacian(cfg, needs_ao_laplacian)
    if scf_inputs.dipole_integrals is None or _missing_response_grid(scf_inputs, laplacian):
        spec = atom if isinstance(atom,MoleculeSpec) else parse_molecule_spec(atom,unit=unit,charge=charge,spin=spin)
        scf_inputs = complete_restricted_response_inputs(scf_inputs,spec,basis,cart=cart,
            require_grid=True,config=cfg,grids_level=grids_level,max_l=max_l,needs_ao_laplacian=laplacian)
    if scf_inputs.grid_ao is not None and (compute_local_hfx_features or compute_local_pt2_features):
        raise NotImplementedError(
            "Legacy local HFX/PT2 feature caches require dense grid AO data; "
            "use grid_block_size=-1 for these explicit feature requests.")
    basis_cart = scf_inputs.basis
    s = scf_inputs.overlap
    h1e = scf_inputs.hcore
    eri = scf_inputs.eri
    eri_pair_matrix = scf_inputs.eri_pair_matrix
    df_factors = scf_inputs.df_factors
    coords = scf_inputs.coords
    weights = scf_inputs.grid_weights
    ao = scf_inputs.ao
    ao_deriv1 = scf_inputs.ao_deriv1
    ao_laplacian = scf_inputs.ao_laplacian
    dipole_integrals = scf_inputs.dipole_integrals
    if scf_inputs.geometry_is_traced:
        raise NotImplementedError(
            "Explicit traceable SCF execution has been removed. "
            "Use implicit differential SCF instead."
        )
    nelectron = scf_inputs.nelectron
    if scf_result is not None and hasattr(scf_inputs, "df_omega"):
        validate_df_omega(scf_inputs, cfg)
    rks = scf_result
    if rks is None:
        rks = run_rks_from_integrals(**scf_inputs.as_rks_kwargs(config=cfg), config=cfg)
    if not rks.converged:
        if not (
            jnp.all(jnp.isfinite(rks.mo_coeff))
            and jnp.all(jnp.isfinite(rks.mo_energy))
            and jnp.all(jnp.isfinite(rks.density_matrix))
        ):
            raise RuntimeError(
                "Pure JAX RKS from molecule specs did not converge to a finite solution."
            )

    convert = jnp.asarray if device_arrays else _host_array
    dm_total = convert(rks.density_matrix)
    half_dm = dm_total * 0.5
    mo_coeff = convert(rks.mo_coeff)
    mo_occ = convert(rks.mo_occ) * 0.5
    mo_energy = convert(rks.mo_energy)
    hfx_local = None
    hfx_nu = None
    hfx_fxx = None
    pt2_local = None
    pt2_fock_response = None
    reference_eri_pair_matrix = None
    reference_direct_basis = None
    if compute_local_hfx_features:
        hfx_result = _local_hfx_features_from_basis_dm(
            basis_cart,
            ao,
            (half_dm, half_dm),
            coords,
            omega_values=tuple(float(omega) for omega in hfx_omega_values),
            chunk_size=hfx_chunk_size,
            return_nu=bool(compute_local_hfx_aux),
            return_fxx=True,
        )
        if compute_local_hfx_aux:
            hfx_local, hfx_nu, hfx_fxx = hfx_result
        else:
            hfx_local, hfx_fxx = hfx_result
    mf_energy = (
        _host_float_unless_traced(rks.total_energy)
        if energy_target is None
        else _host_float_unless_traced(energy_target)
    )
    count_nonzero = jnp.count_nonzero if device_arrays else np.count_nonzero
    nocc = int(count_nonzero(mo_occ > 0.5e-8))
    if cfg.jk_backend == "df":
        if df_factors is None:
            raise RuntimeError("DF backend requested but df_factors were not constructed.")
        rep_tensor = _empty_rep_tensor_like(s, device_arrays=device_arrays)
    elif cfg.jk_backend == "direct" and not compute_local_pt2_features and callable(
        getattr(scf_inputs.direct_basis, "get_jk", None)
    ):
        reference_direct_basis = scf_inputs.direct_basis
        rep_tensor = _empty_rep_tensor_like(s, device_arrays=device_arrays)
    else:
        if eri is None and eri_pair_matrix is None:
            if cfg.jk_backend == "direct":
                eri_pair_matrix = scf_inputs.response_eri_pair_matrix()
            else:
                raise RuntimeError("Full ERI backend requested but exact ERI data is missing.")
        if eri_pair_matrix is not None:
            reference_eri_pair_matrix = convert(eri_pair_matrix, s.dtype)
            rep_tensor = _empty_rep_tensor_like(s, device_arrays=device_arrays)
        else:
            rep_tensor = jnp.asarray(eri)

    if compute_local_pt2_features:
        pt2_local, pt2_fock_response = (
            _local_pt2_feature_and_fock_response_from_restricted_orbitals(
                ao,
                mo_coeff,
                mo_occ,
                mo_energy,
                rep_tensor=rep_tensor,
                eri_pair_matrix=eri_pair_matrix,
                df_factors=df_factors,
                nocc=nocc,
                density_floor=cfg.density_floor,
            )
        )

    reference_arrays = _restricted_reference_array_packaging(
        mo_coeff=mo_coeff,
        mo_occ=mo_occ,
        mo_energy=mo_energy,
        half_dm=half_dm,
        h1e=h1e,
        atom_coords=basis_cart.atom_coords,
        atom_charges=basis_cart.atom_charges,
        overlap=s,
        df_factors=df_factors,
        dtype=s.dtype,
        device_arrays=device_arrays,
    )
    return RestrictedMolecule(
        ao=ao,
        grid_ao=scf_inputs.grid_ao,
        max_memory=cfg.max_memory,
        grid=QuadratureGrid(weights=weights, coords=coords),
        dipole_integrals=dipole_integrals,
        rep_tensor=rep_tensor,
        mo_coeff=reference_arrays["mo_coeff"],
        mo_occ=reference_arrays["mo_occ"],
        mo_energy=reference_arrays["mo_energy"],
        rdm1=reference_arrays["rdm1"],
        h1e=reference_arrays["h1e"],
        nuclear_repulsion=_host_float_unless_traced(rks.nuclear_repulsion),
        atom_coords=reference_arrays["atom_coords"],
        atom_charges=reference_arrays["atom_charges"],
        overlap_matrix=reference_arrays["overlap_matrix"],
        ao_deriv1=ao_deriv1,
        ao_laplacian=ao_laplacian,
        mf_energy=mf_energy,
        exact_exchange_fraction=exact_exchange_fraction,
        nocc=nocc,
        hfx_omega_values=(
            jnp.asarray(hfx_omega_values, dtype=reference_arrays["mo_coeff"].dtype)
            if compute_local_hfx_features
            else None
        ),
        hfx_local=hfx_local,
        hfx_fxx=hfx_fxx,
        hfx_nu=hfx_nu,
        pt2_local=pt2_local,
        pt2_fock_response=pt2_fock_response,
        df_factors=reference_arrays["df_factors"],
        eri_pair_matrix=reference_eri_pair_matrix,
        direct_basis=reference_direct_basis,
        scf_converged=bool(rks.converged),
        scf_cycles=int(rks.cycles),
        eri_lr=getattr(scf_inputs, "eri_lr", None),
        df_factors_lr=getattr(scf_inputs, "df_factors_lr", None),
        df_omega=getattr(scf_inputs, "df_omega", None),
        dispersion_energy=getattr(scf_inputs, "dispersion_energy", None),
        range_separated_coefficients=getattr(rks, "range_separated_coefficients", None),
        xc_density_floor=cfg.density_floor,
        xc_spec=xc_spec_resolved,
    )


def build_restricted_reference_from_facade(
    spec: MoleculeSpec,
    *,
    mol: Any,
    xc: str,
    grids_level: int,
    max_l: int,
    integral_backend: str,
    geometry_grad_policy: str,
    grid_ao_backend: str,
    rks_config: RKSConfig,
    init_guess: Any,
    chkfile: str | None,
    sap_basis: Any | None,
    init_guess_chkfile_project: bool | None,
    compute_local_hfx_features: bool,
    compute_local_hfx_aux: bool,
    hfx_omega_values: tuple[float, ...],
    hfx_chunk_size: int,
    include_dipole_integrals: bool,
    geometry_is_traced: bool,
    reference_builder: Any,
    scf_inputs: Any | None = None,
    scf_result: Any | None = None,
    needs_ao_laplacian: bool | None = None,
    device_arrays: bool = False,
) -> Any:
    if geometry_is_traced:
        raise NotImplementedError(
            "Explicit traceable SCF execution has been removed. "
            "Use implicit differential SCF instead."
        )
    return reference_builder(
        atom=spec,
        basis=mol.basis,
        xc_spec=xc,
        unit=mol.unit,
        charge=mol.charge,
        spin=mol.spin,
        cart=mol.cart,
        grids_level=grids_level,
        max_l=max_l,
        rks_config=rks_config,
        grid_ao_backend=grid_ao_backend,
        integral_backend=integral_backend,
        libcint_geometry_grad_policy=geometry_grad_policy,
        init_guess=init_guess,
        chkfile=chkfile,
        init_guess_sap_basis=sap_basis,
        init_guess_chkfile_project=init_guess_chkfile_project,
        compute_local_hfx_features=compute_local_hfx_features,
        compute_local_hfx_aux=compute_local_hfx_aux,
        hfx_omega_values=hfx_omega_values,
        hfx_chunk_size=hfx_chunk_size,
        include_dipole_integrals=include_dipole_integrals,
        verbose=mol.verbose,
        needs_ao_laplacian=needs_ao_laplacian,
        device_arrays=device_arrays,
        **({"scf_inputs": scf_inputs, "scf_result": scf_result} if scf_inputs is not None else {}),
    )


def build_restricted_scf_result_from_facade(
    spec: MoleculeSpec,
    *,
    mol: Any,
    xc: str,
    grids_level: int,
    max_l: int,
    integral_backend: str,
    geometry_grad_policy: str,
    grid_ao_backend: str,
    rks_config: RKSConfig,
    init_guess: Any,
    chkfile: str | None,
    sap_basis: Any | None,
    init_guess_chkfile_project: bool | None,
    geometry_is_traced: bool,
    build_inputs_fn: Any,
    run_rks_fn: Any,
    return_inputs: bool = False,
) -> Any:
    if geometry_is_traced:
        raise NotImplementedError(
            "Explicit traceable SCF execution has been removed. "
            "Use implicit differential SCF instead."
        )
    scf_inputs = build_inputs_fn(
        atom=spec,
        basis=mol.basis,
        config=rks_config,
        xc_spec=xc,
        unit=mol.unit,
        charge=mol.charge,
        spin=mol.spin,
        cart=mol.cart,
        grids_level=grids_level,
        max_l=max_l,
        grid_ao_backend=grid_ao_backend,
        integral_backend=integral_backend,
        libcint_geometry_grad_policy=geometry_grad_policy,
        init_guess=init_guess,
        chkfile=chkfile,
        init_guess_sap_basis=sap_basis,
        init_guess_chkfile_project=init_guess_chkfile_project,
        include_dipole_integrals=False,
        include_ao_laplacian=False,
        verbose=mol.verbose,
    )
    result = run_rks_fn(**scf_inputs.as_rks_kwargs(config=rks_config), config=rks_config)
    return (result, scf_inputs) if return_inputs else result


def _validate_unrestricted_reference_result(result):
    traceable = _contains_jax_tracer(result.total_energy)
    if not traceable and not result.converged:
        orbitals = (result.mo_coeff_alpha, result.mo_coeff_beta,
                    result.mo_energy_alpha, result.mo_energy_beta,
                    result.density_matrix_alpha, result.density_matrix_beta)
        if not all(jnp.all(jnp.isfinite(array)) for array in orbitals):
            raise RuntimeError(
                "Pure JAX UKS from molecule specs did not converge to a finite solution."
            )
    return traceable


def _build_unrestricted_reference(
    *,
    atom: Any,
    basis: Any,
    xc_spec: str = "pbe",
    unit: str = "Angstrom",
    charge: int = 0,
    spin: int = 1,
    cart: bool = True,
    grids_level: int = 0,
    max_l: int = DEFAULT_GRID_MAX_L,
    uks_config: UKSConfig | None = None,
    grid_ao_backend: Literal["jax"] = "jax",
    integral_backend: str = "libcint",
    libcint_geometry_grad_policy: GeometryGradPolicy = "error",
    energy_target: float | None = None,
    compute_local_hfx_features: bool = False,
    compute_local_hfx_aux: bool = False,
    compute_local_pt2_features: bool = False,
    hfx_omega_values: tuple[float, ...] = (0.0, 0.4),
    hfx_chunk_size: int = 512,
    init_guess: Any = "hcore",
    chkfile: str | None = None,
    init_guess_sap_basis: Any | None = None,
    init_guess_chkfile_project: bool | None = None,
    verbose: int = 0,
    scf_inputs: Any | None = None,
    scf_result: Any | None = None,
    needs_ao_laplacian: bool | None = None,
    orbital_arrays: tuple[Any, Any, Any] | None = None,
    **mol_kwargs: Any,
) -> UnrestrictedMolecule:
    """Build an unrestricted strict-JAX UKS reference directly from molecule specs."""

    if scf_result is not None and scf_inputs is None:
        raise ValueError('A cached SCF result requires the inputs from the same calculation.')

    xc_spec_resolved = str(xc_spec)
    parse_xc(local_xc_spec(xc_spec_resolved))
    cfg = UKSConfig(xc_spec=xc_spec_resolved) if uks_config is None else uks_config
    if cfg.xc_spec != xc_spec_resolved:
        cfg = replace(cfg, xc_spec=xc_spec_resolved)
    _validate_reference_grid_options(cfg, cart=cart,
        compute_local_hfx_features=compute_local_hfx_features)

    if scf_inputs is None:
        scf_inputs = build_uks_integral_inputs(
            atom=atom,
            basis=basis,
            config=cfg,
            xc_spec=xc_spec_resolved,
            unit=unit,
            charge=charge,
            spin=spin,
            cart=cart,
            grids_level=grids_level,
            max_l=max_l,
            grid_ao_backend=grid_ao_backend,
            integral_backend=integral_backend,
            libcint_geometry_grad_policy=libcint_geometry_grad_policy,
            init_guess=init_guess,
            chkfile=chkfile,
            init_guess_sap_basis=init_guess_sap_basis,
            init_guess_chkfile_project=init_guess_chkfile_project,
            verbose=verbose,
            **mol_kwargs,
        )
    laplacian = _response_needs_laplacian(cfg, needs_ao_laplacian)
    if scf_inputs.dipole_integrals is None or _missing_response_grid(scf_inputs, laplacian):
        spec = atom if isinstance(atom,MoleculeSpec) else parse_molecule_spec(atom,unit=unit,charge=charge,spin=spin)
        scf_inputs = complete_restricted_response_inputs(scf_inputs,spec,basis,cart=cart,
            require_grid=True,config=cfg,grids_level=grids_level,max_l=max_l,needs_ao_laplacian=laplacian)
    if scf_inputs.grid_ao is not None and (compute_local_hfx_features or compute_local_pt2_features):
        raise NotImplementedError(
            "Legacy local HFX/PT2 feature caches require dense grid AO data; "
            "use grid_block_size=-1 for these explicit feature requests.")
    basis_cart = scf_inputs.basis
    s = scf_inputs.overlap
    h1e = scf_inputs.hcore
    eri = scf_inputs.eri
    direct_basis = getattr(scf_inputs, "direct_basis", None)
    coords = scf_inputs.coords
    weights = scf_inputs.grid_weights
    ao = scf_inputs.ao
    ao_deriv1 = scf_inputs.ao_deriv1
    ao_laplacian = scf_inputs.ao_laplacian
    dipole_integrals = scf_inputs.dipole_integrals

    if scf_result is not None and hasattr(scf_inputs, "df_omega"):
        validate_df_omega(scf_inputs, cfg)
    uks = scf_result
    if uks is None:
        uks = run_uks_from_integrals(**scf_inputs.as_uks_kwargs(config=cfg), config=cfg)
    uks_is_traceable = _validate_unrestricted_reference_result(uks)

    if orbital_arrays is None:
        orbital_arrays = tuple(jnp.stack([getattr(uks, name + "_alpha"),
                                         getattr(uks, name + "_beta")])
                               for name in ("mo_coeff", "mo_occ", "mo_energy"))
    mo_coeff, mo_occ, mo_energy = orbital_arrays

    hfx_local = None
    hfx_nu = None
    hfx_fxx = None
    pt2_local = None
    pt2_fock_response = None
    if compute_local_hfx_features:
        hfx_result = _local_hfx_features_from_basis_dm(
            basis_cart,
            ao,
            (uks.density_matrix_alpha, uks.density_matrix_beta),
            coords,
            omega_values=tuple(float(omega) for omega in hfx_omega_values),
            chunk_size=hfx_chunk_size,
            return_nu=bool(compute_local_hfx_aux),
            return_fxx=True,
        )
        if compute_local_hfx_aux:
            hfx_local, hfx_nu, hfx_fxx = hfx_result
        else:
            hfx_local, hfx_fxx = hfx_result
    if compute_local_pt2_features:
        if direct_basis is not None:
            # This explicit feature request requires orbital integrals. The
            # default direct reference retains only its spatial AO action.
            eri = direct_basis.response_eri_pair_matrix()
        pt2_local, pt2_fock_response = _local_pt2_feature_from_unrestricted_orbitals(
            ao,
            mo_coeff,
            mo_occ,
            mo_energy,
            rep_tensor=jnp.asarray(eri) if eri.ndim==4 else None,
            eri_pair_matrix=jnp.asarray(eri) if eri.ndim==2 else None,
            df_factors=scf_inputs.df_factors,
            density_floor=cfg.density_floor,
            return_fock_response=True,
        )

    mf_energy = (
        _host_float_unless_traced(uks.total_energy)
        if energy_target is None
        else _host_float_unless_traced(energy_target)
    )
    nocc_alpha = int(np.count_nonzero(np.asarray(uks.mo_occ_alpha) > 1e-8))
    nocc_beta = int(np.count_nonzero(np.asarray(uks.mo_occ_beta) > 1e-8))
    return UnrestrictedMolecule(
        ao=ao,
        grid_ao=scf_inputs.grid_ao,
        max_memory=cfg.max_memory,
        grid=QuadratureGrid(weights=weights, coords=coords),
        dipole_integrals=dipole_integrals,
        rep_tensor=jnp.asarray(eri),
        mo_coeff=mo_coeff,
        mo_occ=mo_occ,
        mo_energy=mo_energy,
        rdm1=jnp.stack([uks.density_matrix_alpha, uks.density_matrix_beta], axis=0),
        fock_matrix=jnp.stack([uks.fock_matrix_alpha, uks.fock_matrix_beta], axis=0),
        h1e=jnp.asarray(h1e),
        nuclear_repulsion=_host_float_unless_traced(uks.nuclear_repulsion),
        atom_coords=jnp.asarray(basis_cart.atom_coords),
        atom_charges=jnp.asarray(basis_cart.atom_charges),
        overlap_matrix=jnp.asarray(s),
        ao_deriv1=ao_deriv1,
        ao_laplacian=ao_laplacian,
        mf_energy=mf_energy,
        exact_exchange_fraction=float(uks.exact_exchange_fraction),
        nocc_alpha=nocc_alpha,
        nocc_beta=nocc_beta,
        hfx_omega_values=(
            jnp.asarray(hfx_omega_values, dtype=jnp.asarray(uks.mo_coeff_alpha).dtype)
            if compute_local_hfx_features
            else None
        ),
        hfx_local=hfx_local,
        hfx_fxx=hfx_fxx,
        hfx_nu=hfx_nu,
        pt2_local=pt2_local,
        pt2_fock_response=pt2_fock_response,
        df_factors=scf_inputs.df_factors,
        scf_converged=bool(uks.converged) if not uks_is_traceable else None,
        scf_cycles=int(uks.cycles) if not uks_is_traceable else None,
        eri_lr=getattr(scf_inputs, "eri_lr", None),
        df_factors_lr=getattr(scf_inputs, "df_factors_lr", None),
        df_omega=getattr(scf_inputs, "df_omega", None),
        dispersion_energy=getattr(scf_inputs, "dispersion_energy", None),
        range_separated_coefficients=getattr(uks, "range_separated_coefficients", None),
        xc_spec=xc_spec_resolved,
        direct_basis=direct_basis,
    )


def build_unrestricted_reference_from_facade(
    spec: MoleculeSpec,
    *,
    mol: Any,
    xc: str,
    grids_level: int,
    max_l: int,
    integral_backend: str,
    geometry_grad_policy: str,
    grid_ao_backend: str,
    uks_config: UKSConfig,
    init_guess: Any,
    chkfile: str | None,
    sap_basis: Any | None,
    init_guess_chkfile_project: bool | None,
    compute_local_hfx_features: bool = False,
    compute_local_hfx_aux: bool = False,
    compute_local_pt2_features: bool = False,
    hfx_omega_values: tuple[float, ...] = (0.0, 0.4),
    hfx_chunk_size: int = 512,
    reference_builder: Any | None = None,
    scf_inputs: Any | None = None,
    scf_result: Any | None = None,
    needs_ao_laplacian: bool | None = None,
    orbital_arrays: tuple[Any, Any, Any] | None = None,
) -> Any:
    if reference_builder is None:
        raise ValueError("reference_builder must be provided for unrestricted facade references.")
    return reference_builder(
        atom=spec,
        basis=mol.basis,
        xc_spec=xc,
        unit=mol.unit,
        charge=mol.charge,
        spin=mol.spin,
        cart=mol.cart,
        grids_level=grids_level,
        max_l=max_l,
        uks_config=uks_config,
        grid_ao_backend=grid_ao_backend,
        integral_backend=integral_backend,
        libcint_geometry_grad_policy=geometry_grad_policy,
        compute_local_hfx_features=compute_local_hfx_features,
        compute_local_hfx_aux=compute_local_hfx_aux,
        compute_local_pt2_features=compute_local_pt2_features,
        hfx_omega_values=hfx_omega_values,
        hfx_chunk_size=hfx_chunk_size,
        init_guess=init_guess,
        chkfile=chkfile,
        init_guess_sap_basis=sap_basis,
        init_guess_chkfile_project=init_guess_chkfile_project,
        verbose=mol.verbose,
        needs_ao_laplacian=needs_ao_laplacian,
        orbital_arrays=orbital_arrays,
        **({"scf_inputs": scf_inputs, "scf_result": scf_result} if scf_inputs is not None else {}),
    )


def build_unrestricted_scf_result_from_facade(
    spec: MoleculeSpec,
    *,
    mol: Any,
    xc: str,
    grids_level: int,
    max_l: int,
    integral_backend: str,
    geometry_grad_policy: str,
    grid_ao_backend: str,
    uks_config: UKSConfig,
    init_guess: Any,
    chkfile: str | None,
    sap_basis: Any | None,
    init_guess_chkfile_project: bool | None,
    return_inputs: bool = False,
) -> Any:
    """Prepare the energy inputs and solved UKS state without exporting a grid reference."""
    scf_inputs = build_uks_integral_inputs(
        atom=spec, basis=mol.basis, config=uks_config, xc_spec=xc,
        unit=mol.unit, charge=mol.charge, spin=mol.spin, cart=mol.cart,
        grids_level=grids_level, max_l=max_l, grid_ao_backend=grid_ao_backend,
        integral_backend=integral_backend, libcint_geometry_grad_policy=geometry_grad_policy,
        init_guess=init_guess, chkfile=chkfile, init_guess_sap_basis=sap_basis,
        init_guess_chkfile_project=init_guess_chkfile_project, verbose=mol.verbose,
        include_dipole_integrals=False, include_ao_laplacian=False)
    result = run_uks_from_integrals(**scf_inputs.as_uks_kwargs(config=uks_config), config=uks_config)
    return (result, scf_inputs) if return_inputs else result


__all__ = [
    "_restricted_reference_array_packaging",
    "build_restricted_reference_from_facade",
    "build_restricted_scf_result_from_facade",
    "build_unrestricted_reference_from_facade",
    "build_unrestricted_scf_result_from_facade",
    "_build_restricted_reference",
    "_build_unrestricted_reference",
]
