"""Standalone integral/grid assembly for restricted and unrestricted SCF."""
from __future__ import annotations

from dataclasses import replace
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np

from gradscf._memory import DEFAULT_MAX_MEMORY_MB, tree_storage_bytes, workspace_bytes
from gradscf.integrals.basis import basis_from_molecule_spec, cartesian_to_spherical, prepare_basis
from gradscf.integrals.basis.cartesian import DEFAULT_GRID_MAX_L
from gradscf.integrals.plan import make_plan
from gradscf.io._hooks import end_stage
from gradscf.integrals.grids import build_molecular_grid_from_spec
from gradscf.integrals.grids.ao import evaluate_cartesian_ao, evaluate_cartesian_ao_with_derivatives
from gradscf.scf.inputs.types import RKSIntegralInputs, UKSIntegralInputs
from gradscf.scf.core import _unrestricted_spin_electron_counts
from gradscf.scf.inputs import grid as _grid
from gradscf.data.molecule import MoleculeSpec, parse_molecule_spec
from gradscf.dft.xc import parse_recipe, parse_xc, xc_type
from gradscf.scf.rsh import local_xc_spec, rsh_preset


def _resolve_config(config, xc_spec, config_type):
    name = str(xc_spec if xc_spec is not None else (config.xc_spec if config is not None else "pbe"))
    parse_xc(local_xc_spec(name))
    cfg = config_type(xc_spec=name) if config is None else config
    return (replace(cfg, xc_spec=name) if cfg.xc_spec != name else cfg), name


def _prepare_basis_grid_context(**kwargs):
    return _grid._prepare_basis_grid_context(
        **kwargs, basis_from_molecule_spec=basis_from_molecule_spec,
        build_molecular_grid_from_spec=build_molecular_grid_from_spec,
        evaluate_cartesian_ao_with_derivatives=evaluate_cartesian_ao_with_derivatives)


def _grid_ao_payload(context, **kwargs):
    return _grid._grid_ao_payload(context, **kwargs,
        evaluate_cartesian_ao_with_derivatives=evaluate_cartesian_ao_with_derivatives)


def _eri_workspace_bytes(nao, cfg, *, mode, rsh, geometry_is_traced,
                         itemsize=8, auxiliary_nao=None):
    """Forecast known integral/factor arrays from dimensions, not values."""
    npair = nao * (nao + 1) // 2
    if auxiliary_nao is not None:
        # Metric and its factorization, raw/whitened three-center arrays,
        # and the unpacked factors can coexist. The retained rank is not yet
        # known, so use the complete auxiliary dimension without truncating it.
        return itemsize * (2*auxiliary_nao**2 + 2*auxiliary_nao*npair
                           + auxiliary_nao*nao**2)
    if rsh is not None:
        return 2 * nao**4 * itemsize
    required = npair**2 * itemsize
    if cfg.jk_backend == "df":
        rank_cap = getattr(cfg, "df_max_rank", None)
        rank = min(npair, int(rank_cap)) if rank_cap is not None and int(rank_cap) > 0 else npair
        # A rank cap limits factor outputs, but spectral factorization still
        # constructs the symmetric pair matrix and its full eigenvectors.
        required += itemsize * (2*npair**2 + npair + rank*(npair + nao**2))
    return required


def _grid_work_bytes(context, cfg, needs_ao_laplacian, scf_history_matrices):
    bundle = context.grid_ao_bundle
    arrays = () if bundle is None else (bundle.ao, bundle.ao_deriv1, bundle.ao_laplacian)
    resident = _grid._grid_resident_bytes(context.basis, context.coords,
        context.grid_weights, context.ao_transform, *arrays, scf_max_cycle=cfg.max_cycle,
        scf_history_matrices=scf_history_matrices)
    provider = context.grid_ao
    ao_workspace = (0 if provider is None else provider.block_size *
                    _grid.ao_point_bytes(provider, deriv=2 if needs_ao_laplacian else 1))
    return resident, ao_workspace


def _check_eri_memory(context, cfg, *, mode, rsh, needs_ao_laplacian,
                       scf_history_matrices, required_bytes=None):
    """Reject a known oversized integral representation before evaluating it."""
    if required_bytes is None:
        if cfg.jk_backend == "direct":
            return
        required_bytes = _eri_workspace_bytes(context.nao, cfg, mode=mode, rsh=rsh,
            geometry_is_traced=context.geometry_is_traced,
            itemsize=max(8, np.dtype(context.coords.dtype).itemsize))
    resident, ao_workspace = _grid_work_bytes(context, cfg, needs_ao_laplacian, scf_history_matrices)
    available = workspace_bytes(getattr(cfg, "max_memory", DEFAULT_MAX_MEMORY_MB),
        resident_bytes=resident, device=_grid._grid_device(context.coords))
    if required_bytes + ao_workspace > available:
        remedy = ("reduce direct_scf_workers or increase max_memory."
                  if cfg.jk_backend == "direct" else "use jk_backend='direct' or increase max_memory.")
        raise ValueError(
            f"The integral representation/workspace needs at least {required_bytes / 1e6:.1f} MB, "
            f"plus {ao_workspace / 1e6:.1f} MB of AO workspace, exceeding "
            f"the remaining max_memory budget ({available / 1e6:.1f} MB); {remedy}"
        )


def _budgeted_direct_basis(provider, cfg, context, *, needs_ao_laplacian,
                           scf_history_matrices, extra_resident_bytes=0):
    from gradscf.integrals.backends.native.workspace import bind_jk_workspace
    resident, ao_workspace = _grid_work_bytes(context, cfg,
        needs_ao_laplacian, scf_history_matrices)
    policy = getattr(cfg, "execution_plan", None)
    if policy is not None and policy.mode == "hybrid":
        return bind_jk_workspace(provider, workers=cfg.direct_scf_workers,
            max_memory=policy.max_memory, resident_bytes=0, cutoff=cfg.direct_scf_tol)
    if policy is not None and policy.strict_gpu:
        return provider
    return bind_jk_workspace(provider, workers=cfg.direct_scf_workers,
        max_memory=cfg.max_memory, resident_bytes=resident+ao_workspace+extra_resident_bytes,
        cutoff=cfg.direct_scf_tol)


def _build_common(*, atom, basis, cfg, xc_spec, unit, charge, spin, cart,
                  grids_level, max_l, grid_ao_backend, integral_backend,
                  geometry_grad_policy, include_dipole, chkfile, sap_basis,
                  chkfile_project, mol_kwargs, init_guess, make_initial_guess,
                  scf_history_matrices=2, include_ao_laplacian=None):
    mode = str(integral_backend).lower()
    if mode != "libcint":
        raise ValueError("Only the libcint integral interface is supported; remove the old integral_backend option.")
    policy = getattr(cfg, "execution_plan", None)
    integral_device = policy.integral_device if policy is not None else "auto"
    if policy is not None:
        policy.check_scf(cfg, init_guess)
    rsh = rsh_preset(xc_spec)
    recipe = parse_recipe(xc_spec)
    original_chg = recipe.dispersion is not None and rsh is not None and rsh.name == "wb97x-d"
    recipe.require_complete_support(provided=("dispersion",) if original_chg else ())
    if recipe.needs_laplacian:
        raise NotImplementedError("This molecular XC assembly requires an implemented density-Laplacian operator.")
    only_dfj = bool(getattr(cfg, "only_dfj", False))
    auxiliary = getattr(cfg, "auxbasis", None)
    if only_dfj and cfg.jk_backend != "df":
        raise ValueError("only_dfj requires jk_backend='df'.")
    if only_dfj and auxiliary is None:
        raise ValueError("RI-J/direct-K requires an explicit auxiliary basis.")
    df_omega = None
    if rsh is not None and cfg.jk_backend == "df" and not only_dfj:
        if auxiliary is None or (isinstance(auxiliary, str) and not auxiliary.strip()):
            raise NotImplementedError(
                "Range-separated RI exchange requires an explicit auxiliary basis or full/direct J/K.")
        df_omega = float(rsh.default_omega)
    if grid_ao_backend != "jax":
        raise ValueError("Only grid_ao_backend='jax' is supported")
    if geometry_grad_policy not in {"analytic", "error"}:
        raise ValueError("Geometry gradients must be analytic or explicitly disabled; zero derivatives are not supported.")
    if chkfile is not None or sap_basis is not None or chkfile_project is not None:
        raise NotImplementedError("External checkpoint/SAP guess options were removed; supply an initial density matrix")
    if mol_kwargs:
        raise TypeError(f"Unsupported molecular options: {', '.join(sorted(mol_kwargs))}")
    spec = atom if isinstance(atom, MoleculeSpec) else parse_molecule_spec(atom, unit=unit, charge=charge, spin=spin)
    xc_kind = xc_type(local_xc_spec(xc_spec))
    laplacian = xc_kind == "MGGA" if include_ao_laplacian is None else include_ao_laplacian
    needs_grid = xc_kind != "HF"
    fixed_workspace = 0
    # Forecast native/RI storage before committing the remaining budget to grids.
    top, params = prepare_basis(spec, basis, cart=cart)
    plan = make_plan(top)
    # Cartesian and real spherical s/p columns coincide in libcint order.
    ao_transform = (cartesian_to_spherical(top)
                    if needs_grid and not cart and max(top.angular_momenta) > 1 else None)
    if ao_transform is not None and getattr(cfg, "grid_screen_tol", 0.) > 0:
        raise NotImplementedError("Local AO screening requires Cartesian AOs; use grid_screen_tol=0.")
    geometry_is_traced = any(isinstance(value, jax.core.Tracer)
        for value in jax.tree_util.tree_leaves(spec.coords_bohr))
    auxiliary_nao = None
    if cfg.jk_backend == "df" and auxiliary is not None:
        aux_top, aux_params = prepare_basis(spec, auxiliary, cart=cart)
        auxiliary_nao = aux_top.nao
    # Plan the grid and RI together. A large AO cache must not crowd out
    # device-resident RI factors or force an avoidable transfer per SCF step.
    layout = "device"
    if df_omega is not None and policy is None:
        from ..execution import ExecutionPlan
        policy = ExecutionPlan(max_memory=cfg.max_memory, integral_storage=layout)
    managed_ri = auxiliary_nao is not None and policy is not None and (
        df_omega is not None or policy.compute_device == "gpu" or policy.integral_storage != "auto")
    if integral_device == "gpu":
        from gradscf.integrals._native import register_integrals
        if max(top.angular_momenta) > 4:
            raise NotImplementedError("Strict GPU one-electron kernels support s through g")
        if needs_grid:
            from gradscf.integrals._native import register_ao_grid, register_becke_grid
            if "cuda" not in register_ao_grid() or "cuda" not in register_becke_grid():
                raise RuntimeError("Strict GPU DFT requires the CUDA AO and Becke grid library")
        if (cfg.jk_backend == "direct" or only_dfj) and not hasattr(
                register_integrals(), "GradSCFLibintXJKCUDAV4"):
            raise RuntimeError("Strict direct J/K requires the CUDA v4 native library")
    host_rows = None
    if managed_ri:
        spinor = hasattr(cfg, "collinear")
        allow_host = not spinor and not geometry_is_traced
        itemsize = 16 if spinor else 8
        channels = 2 if scf_history_matrices > 2 and not spinor else 1
        if policy.mode == "hybrid":
            host_available = workspace_bytes(policy.max_memory, device="cpu")
            pairs = top.nao*(top.nao+1)//2
            if df_omega is not None:
                # The first packed table can still be live on the host while
                # preparing the second (or transferring the first to GPU).
                host_available -= 8*auxiliary_nao*pairs
            if geometry_is_traced:
                if 8*(3*auxiliary_nao**2 + 3*auxiliary_nao*pairs) > host_available:
                    raise ValueError("CPU RI preparation exceeds the host max_memory budget")
            else:
                from gradscf.integrals.molecular.host_ri import host_ri_rows
                host_rows = host_ri_rows(top.nao, aux_top, host_available)
        ri_options = dict(allow_host=allow_host, itemsize=itemsize, spin_channels=channels,
                          range_separated=df_omega is not None,
                          with_k=not only_dfj and (df_omega is not None or
                                                   abs(recipe.exact_exchange.full_range) > 1.e-14))
        costs = policy.ri_costs(top.nao, auxiliary_nao, **ri_options)
    elif cfg.jk_backend == "df":
        fixed_workspace = _eri_workspace_bytes(top.nao, cfg, mode=mode, rsh=rsh,
            geometry_is_traced=geometry_is_traced, auxiliary_nao=auxiliary_nao)
    needs_direct = cfg.jk_backend == "direct" or only_dfj
    direct_work = 0
    if needs_direct:
        from gradscf.integrals.backends.native.jk import NativeDirectBasis, native_jk_workspace_bytes

        if integral_device == "gpu":
            from gradscf.integrals.backends.native.autodiff.libintx_jk import cuda_jk_workspace_bytes
            direct_work = cuda_jk_workspace_bytes(top, cfg.direct_scf_tol)
        else:
            estimate = native_jk_workspace_bytes(NativeDirectBasis(plan, None),
                                                 cfg.direct_scf_workers, cfg.direct_scf_tol)
            if estimate is None:
                raise ValueError("Native J/K workspace requires a complete basis topology.")
            direct_work = 3 * estimate
            if policy is not None and policy.mode == "hybrid":
                if direct_work > workspace_bytes(policy.max_memory, device="cpu"):
                    raise ValueError("CPU direct J/K exceeds the host max_memory budget")
                direct_work = 8*top.nao**2*3
        fixed_workspace += direct_work
    elif cfg.jk_backend != "df":
        fixed_workspace = _eri_workspace_bytes(top.nao, cfg, mode=mode, rsh=rsh,
            geometry_is_traced=geometry_is_traced, auxiliary_nao=auxiliary_nao)
    if managed_ri:
        fixed_workspace = tuple(cost + direct_work for cost in costs.values())
    end_stage("basis_plan", params, ao_transform, aux_params if auxiliary_nao is not None else None)
    context = _prepare_basis_grid_context(spec=spec, basis=basis, max_l=max_l,
        grids_level=grids_level,
        needs_ao_laplacian=laplacian, needs_grid=needs_grid,
        grid_block_size=getattr(cfg, "grid_block_size", -1),
        grid_max_memory=getattr(cfg, "grid_max_memory", None),
        max_memory=getattr(cfg, "max_memory", DEFAULT_MAX_MEMORY_MB),
        scf_max_cycle=cfg.max_cycle, scf_history_matrices=scf_history_matrices,
        fixed_workspace_bytes=fixed_workspace,
        force_streamed=getattr(cfg, 'grid_screen_tol', 0.) > 0,
        ao_transform=ao_transform, nao=top.nao)
    if needs_grid:
        bundle = context.grid_ao_bundle
        end_stage("grid_and_ao", context.coords, context.grid_weights,
                  (bundle.ao, bundle.ao_deriv1, bundle.ao_laplacian) if bundle is not None else None)
    if context.geometry_is_traced and geometry_grad_policy == "error":
        raise NotImplementedError("Geometry gradients are disabled by geometry_grad_policy='error'")
    if managed_ri:
        resident, ao_work = _grid_work_bytes(context, cfg, laplacian, scf_history_matrices)
        remaining = workspace_bytes(cfg.max_memory, device=_grid._grid_device(context.coords),
                                    resident_bytes=resident + ao_work + direct_work)
        layout, ri_work = policy.ri_layout(top.nao, auxiliary_nao, remaining, **ri_options)
        fixed_workspace = direct_work + ri_work
    _check_eri_memory(context, cfg, mode=mode, rsh=rsh,
                      needs_ao_laplacian=laplacian,
                      scf_history_matrices=scf_history_matrices,
                      required_bytes=fixed_workspace)
    eri_lr = dispersion_energy = None
    if original_chg:
        from gradscf.dft.dispersion import wb97xd_dispersion_energy
        dispersion_energy = wb97xd_dispersion_energy(spec.symbols, spec.coords_bohr)
    # The direct action and one-electron calls consume the same live JAX operands.
    direct_inputs = None
    if integral_device == "gpu":
        from gradscf.integrals.backends.native.one_electron import one_electron
        from gradscf.integrals.backends.native.packing import direct_and_one_electron
        env = None
        if needs_direct:
            direct_inputs, env = direct_and_one_electron(plan, params)
        s, kinetic, nuclear, dipole = one_electron(
            plan, params, include_dipole=include_dipole, _env=env)
    else:
        if needs_direct:
            direct_inputs = plan._direct_inputs(params)
        s, kinetic, nuclear, dipole = plan.evaluate_scf_one_electron(
            params, include_dipole=include_dipole, _inputs=direct_inputs,
        )
    h = kinetic + nuclear
    del kinetic, nuclear
    end_stage("one_electron", s, h, dipole, dispersion_energy)
    full_eri = pair = factors = factors_lr = None
    if cfg.jk_backend == 'df' and auxiliary is not None:
        from gradscf.integrals.molecular.density_fitting import make_auxiliary_plan, unpack_factors
        if layout == "host" and host_rows is None:
            raise NotImplementedError("Host RI requires fixed hybrid inputs")

        def fit(ri):
            if host_rows is not None:
                from gradscf.integrals.molecular.host_ri import HostRIFactors
                packed = ri.host_factors(params, aux_params, lindep=cfg.df_tol, max_rows=host_rows)
                if layout == "host":
                    return HostRIFactors(packed, top.nao, _owned=True)
                table = jax.device_put(packed, s.device)
            else:
                evaluate = ri.geometry_factors if geometry_is_traced else ri.factors
                table = evaluate(params, aux_params, lindep=cfg.df_tol)
            if layout == "device":
                table = unpack_factors(table, top.nao)
            if policy is not None and policy.mode != "auto" and not isinstance(table, jax.core.Tracer):
                table = jax.device_put(table, table.device)
            return table

        placement = {} if integral_device == "auto" else dict(integral_device=integral_device)
        lr_plan = (None if df_omega is None else
                   make_auxiliary_plan(top, aux_top, omega=df_omega, **placement))
        factors = fit(make_auxiliary_plan(top, aux_top, **placement))
        if lr_plan is not None:
            factors_lr = fit(lr_plan)
        del aux_params
    elif cfg.jk_backend != 'direct':
        if rsh is not None:
            # The static shell window has a differentiable CPU bridge. Bare
            # uncompressed ERIs have only a CPU FFI registration.
            window = (0, len(plan.bas))*4 if policy is not None and policy.mode == "hybrid" else None
            full_eri = plan.evaluate("eri", params, shell_slice=window)
            eri_lr = plan.evaluate("eri", params, omega=rsh.default_omega, shell_slice=window)
        else:
            pair = plan.evaluate('eri', params, aosym='s4')
    if cfg.jk_backend == "df" and factors is None:
        from gradscf.integrals.molecular.factorization import eri_pair_matrix_to_df_factors, eri_pair_matrix_to_df_factors_traceable
        factorize = eri_pair_matrix_to_df_factors_traceable if context.geometry_is_traced else eri_pair_matrix_to_df_factors
        factors = factorize(pair, nao=s.shape[0], tol=cfg.df_tol, max_rank=cfg.df_max_rank)
    if cfg.jk_backend != "direct":
        end_stage("two_electron", full_eri, pair, factors, factors_lr, eri_lr)
    ao, ao_deriv1, ao_laplacian = _grid_ao_payload(context, needs_ao_laplacian=laplacian)
    if needs_grid:
        end_stage("ao_payload", ao, ao_deriv1, ao_laplacian)
    guess_resident = 0
    if isinstance(init_guess, str) and init_guess.lower() == 'atom':
        guess_resident = tree_storage_bytes(
            spec, context, s, h, full_eri, pair, factors, factors_lr, dipole, ao, ao_deriv1,
            ao_laplacian, eri_lr, dispersion_energy, params, direct_inputs,
        )
    initial = make_initial_guess(init_guess=init_guess, dtype=h.dtype, spec=spec,
                               basis=basis, max_memory=cfg.max_memory, resident_bytes=guess_resident,
                               cart=cart)
    direct = None
    if needs_direct:
        direct = _budgeted_direct_basis(
            NativeDirectBasis(plan, params, integral_device=integral_device,
                              _prepared=(plan, params, direct_inputs)),
            cfg, context, needs_ao_laplacian=laplacian,
            scf_history_matrices=scf_history_matrices, extra_resident_bytes=tree_storage_bytes(factors),
        )
    charge = int(spec.charge)
    common = dict(basis=context.basis, overlap=s, hcore=h, df_factors=factors,
        df_factors_lr=factors_lr, df_omega=df_omega,
        direct_basis=direct, nuclear_repulsion=spec.nuclear_repulsion,
        coords=context.coords, grid_weights=context.grid_weights,
        ao=ao, ao_deriv1=ao_deriv1, ao_laplacian=ao_laplacian, dipole_integrals=dipole,
        molecule_charge=charge, geometry_is_traced=context.geometry_is_traced,
        integral_backend=mode, grid_ao_backend="jax", grid_ao=context.grid_ao, ao_transform=ao_transform,
        eri_lr=eri_lr, dispersion_energy=dispersion_energy)
    end_stage("initial_guess", common["nuclear_repulsion"], getattr(initial, "__dict__", {}))
    return common, int(sum(top.nuclear_charges)) - charge, int(spec.spin), full_eri, pair, initial


def build_rks_integral_inputs(*, atom, basis, config=None, xc_spec=None,
    unit="Angstrom", charge=0, spin=0, cart=True, grids_level=0, max_l=DEFAULT_GRID_MAX_L,
    grid_ao_backend="jax", integral_backend="libcint", libcint_geometry_grad_policy="analytic",
    include_dipole_integrals=True, include_ao_laplacian=None, init_guess="hcore", chkfile=None,
    init_guess_sap_basis=None, init_guess_chkfile_project=None, verbose=0, **mol_kwargs):
    from gradscf.scf.rks import RKSConfig
    from gradscf.scf.init_guess import restricted_initial_guess
    cfg, name = _resolve_config(config, xc_spec, RKSConfig)
    actual_spin = atom.spin if isinstance(atom, MoleculeSpec) else spin
    if actual_spin != 0:
        raise NotImplementedError("Restricted inputs require a closed-shell system")
    common, nelectron, _, eri, pair, initial = _build_common(
        atom=atom,basis=basis,cfg=cfg,xc_spec=name,unit=unit,charge=charge,spin=spin,
        cart=cart,grids_level=grids_level,max_l=max_l,grid_ao_backend=grid_ao_backend,
        integral_backend=integral_backend,geometry_grad_policy=libcint_geometry_grad_policy,
        include_dipole=include_dipole_integrals,
        chkfile=chkfile,sap_basis=init_guess_sap_basis,chkfile_project=init_guess_chkfile_project,
        mol_kwargs=mol_kwargs, include_ao_laplacian=include_ao_laplacian,
        init_guess=init_guess, make_initial_guess=restricted_initial_guess)
    return RKSIntegralInputs(**common, eri=eri if common["eri_lr"] is not None else None,
        eri_pair_matrix=pair if cfg.jk_backend == "full" else None,
        nelectron=nelectron, init_density=initial.density)


def build_uks_integral_inputs(*, atom, basis, config=None, xc_spec=None,
    unit="Angstrom", charge=0, spin=1, cart=True, grids_level=0, max_l=DEFAULT_GRID_MAX_L,
    grid_ao_backend="jax", integral_backend="libcint", libcint_geometry_grad_policy="analytic",
    include_dipole_integrals=True, include_ao_laplacian=None,
    init_guess="hcore", chkfile=None, init_guess_sap_basis=None,
    init_guess_chkfile_project=None, verbose=0, scf_history_matrices=6, **mol_kwargs):
    from gradscf.scf.uks import UKSConfig
    from gradscf.scf.init_guess import unrestricted_initial_guess
    cfg, name = _resolve_config(config, xc_spec, UKSConfig)
    common, total, spin, eri, pair, initial = _build_common(
        atom=atom,basis=basis,cfg=cfg,xc_spec=name,unit=unit,charge=charge,spin=spin,
        cart=cart,grids_level=grids_level,max_l=max_l,grid_ao_backend=grid_ao_backend,
        integral_backend=integral_backend,geometry_grad_policy=libcint_geometry_grad_policy,
        include_dipole=include_dipole_integrals,chkfile=chkfile,sap_basis=init_guess_sap_basis,
        chkfile_project=init_guess_chkfile_project,mol_kwargs=mol_kwargs,
        scf_history_matrices=scf_history_matrices,include_ao_laplacian=include_ao_laplacian,
        init_guess=init_guess,make_initial_guess=unrestricted_initial_guess)
    nalpha, nbeta = _unrestricted_spin_electron_counts(total, spin)
    if common["direct_basis"] is not None or cfg.jk_backend == "df":
        eri = jnp.zeros((0, 0, 0, 0), dtype=common["hcore"].dtype)
    elif common["eri_lr"] is None:
        eri = pair
    return UKSIntegralInputs(**common, eri=eri, nalpha=nalpha, nbeta=nbeta, total_electrons=total,
        init_density_alpha=initial.density_alpha, init_density_beta=initial.density_beta)

__all__ = ["RKSIntegralInputs", "UKSIntegralInputs", "build_rks_integral_inputs", "build_uks_integral_inputs"]
