from __future__ import annotations

import json
from typing import Any

import jax.numpy as jnp
import numpy as np

from gradscf._memory import DEFAULT_MAX_MEMORY_MB
from gradscf.scf.molecules import QuadratureGrid, RestrictedMolecule, UnrestrictedMolecule


_ARRAY_FIELDS = (
    "ao",
    "dipole_integrals",
    "rep_tensor",
    "mo_coeff",
    "mo_occ",
    "mo_energy",
    "rdm1",
    "h1e",
    "atom_coords",
    "atom_charges",
    "overlap_matrix",
    "ao_deriv1",
    "ao_laplacian",
    "hfx_omega_values",
    "hfx_local",
    "hfx_fxx",
    "hfx_nu",
    "pt2_local",
    "pt2_fock_response",
    "scf_initial_density",
    "df_factors",
    "response_df_factors_j",
    "response_df_factors_k",
    "eri_pair_matrix",
    "eri_ovov",
    "eri_ovvo",
    "eri_oovv",
)


_BASIS_TOPOLOGY_FIELDS = (
    "angular_momenta", "primitive_counts", "contraction_counts", "nuclear_charges",
)


def _validate_grid_ao(provider: Any, grid: QuadratureGrid) -> None:
    from gradscf.integrals.grids.blocks import AOGrid

    if type(provider) is not AOGrid:
        raise TypeError(f"Unsupported AO grid provider type: {type(provider).__name__}.")
    for field in ("coords", "weights"):
        value = getattr(grid, field)
        if value is None or not np.array_equal(np.asarray(getattr(provider, field)), np.asarray(value)):
            raise ValueError(f"AO grid provider {field} must match the molecule grid before caching.")


def _replace_grid_ao(group: Any, provider: Any) -> None:
    if "grid_ao" in group:
        del group["grid_ao"]
    if provider is None:
        return
    target = group.create_group("grid_ao")
    target.attrs["kind"] = "cartesian"
    target.attrs["block_size"] = int(provider.block_size)
    target.attrs["adaptive"] = bool(provider.adaptive)
    target.attrs["nprims"] = np.asarray(provider.nprims, dtype=np.int64)
    target.attrs["angulars"] = np.asarray(provider.angulars, dtype=np.int64).reshape(provider.nao, 3)
    for field in ("centers", "exponents", "coefficients"):
        _write_array(target, field, getattr(provider, field))


def _read_grid_ao(group: Any, grid: QuadratureGrid, *, array_backend: str) -> Any:
    from gradscf.integrals.grids.blocks import AOGrid

    kind = str(group.attrs.get("kind", ""))
    if kind != "cartesian":
        raise ValueError(f"Unsupported AO grid provider kind: {kind!r}.")
    return AOGrid(
        coords=grid.coords, weights=grid.weights,
        **{field: _read_array(group, field, array_backend=array_backend)
           for field in ("centers", "exponents", "coefficients")},
        nprims=tuple(int(value) for value in group.attrs["nprims"]),
        angulars=tuple(tuple(int(value) for value in row) for row in group.attrs["angulars"]),
        block_size=int(group.attrs["block_size"]),
        adaptive=bool(group.attrs.get("adaptive", False)),
    )


def _validate_direct_basis(provider: Any) -> None:
    from gradscf.integrals.backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis

    if type(provider) is NativeDirectBasis:
        return
    if type(provider) is ProjectedNativeDirectBasis:
        _validate_direct_basis(provider.primitive_basis)
        return
    raise TypeError(f"Unsupported direct basis provider type: {type(provider).__name__}.")


def _write_direct_basis(group: Any, provider: Any) -> None:
    from gradscf.integrals.backends.native.jk import ProjectedNativeDirectBasis

    if type(provider) is ProjectedNativeDirectBasis:
        group.attrs["kind"] = "projected_native"
        _write_array(group, "transform", provider.transform)
        _write_direct_basis(group.create_group("primitive_basis"), provider.primitive_basis)
        return
    group.attrs["kind"] = "native"
    group.attrs["backend"] = provider.plan.backend
    group.attrs["integral_device"] = provider.integral_device
    topology_group = group.create_group("topology")
    topology_group.attrs["cart"] = bool(provider.plan.topology.cart)
    for field in _BASIS_TOPOLOGY_FIELDS:
        _write_array(topology_group, field, np.asarray(getattr(provider.plan.topology, field), dtype=np.int64))
    parameters_group = group.create_group("parameters")
    for field in ("exponents", "coefficients"):
        shells_group = parameters_group.create_group(field)
        for index, value in enumerate(getattr(provider.parameters, field)):
            _write_array(shells_group, str(index), value)
    for field in ("centers", "nuclear_coords"):
        _write_array(parameters_group, field, getattr(provider.parameters, field))


def _read_direct_basis(group: Any, *, array_backend: str) -> Any:
    from gradscf.integrals import make_plan
    from gradscf.integrals.basis import BasisTopology, BasisParameters
    from gradscf.integrals.basis.types import check_parameter_shapes
    from gradscf.integrals.backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis

    kind = str(group.attrs.get("kind", ""))
    if kind == "projected_native":
        return ProjectedNativeDirectBasis(
            _read_direct_basis(group["primitive_basis"], array_backend=array_backend),
            _read_array(group, "transform", array_backend=array_backend),
        )
    if kind != "native":
        raise ValueError(f"Unsupported direct basis provider kind: {kind!r}.")
    topology_group = group["topology"]
    topology = BasisTopology(
        **{field: tuple(int(value) for value in topology_group[field][()])
           for field in _BASIS_TOPOLOGY_FIELDS},
        cart=bool(topology_group.attrs["cart"]),
    )
    parameters_group = group["parameters"]
    parameters = BasisParameters(
        **{field: tuple(_read_array(parameters_group[field], str(index), array_backend=array_backend)
                        for index in range(len(topology.angular_momenta)))
           for field in ("exponents", "coefficients")},
        centers=_read_array(parameters_group, "centers", array_backend=array_backend),
        nuclear_coords=_read_array(parameters_group, "nuclear_coords", array_backend=array_backend),
    )
    check_parameter_shapes(topology, parameters)
    return NativeDirectBasis(make_plan(topology, backend=str(group.attrs["backend"])), parameters,
                             integral_device=str(group.attrs.get("integral_device", "auto")))


def _write_array(group: Any, name: str, value: Any) -> None:
    if value is None:
        return
    array = np.asarray(value)
    if name in group:
        del group[name]
    group.create_dataset(name, data=array, compression="gzip", compression_opts=1)


def _write_hfx_nu(group: Any, molecule: RestrictedMolecule | UnrestrictedMolecule) -> None:
    hfx_nu = getattr(molecule, "hfx_nu", None)
    if hfx_nu is not None:
        _write_array(group, "hfx_nu", hfx_nu)
        return

    hfx_nu_api = getattr(molecule, "hfx_nu_api", None)
    grid_chunk = getattr(hfx_nu_api, "grid_chunk", None)
    shape = getattr(hfx_nu_api, "shape", None)
    if hfx_nu_api is None or not callable(grid_chunk) or shape is None:
        return
    shape = tuple(int(dim) for dim in shape)
    if len(shape) != 4:
        raise ValueError(
            "HFX nu API must expose shape (n_omega, ngrids, nao, nao), "
            f"got {shape}."
        )
    if "hfx_nu" in group:
        del group["hfx_nu"]
    ngrid = int(shape[1])
    chunk_size = max(1, int(getattr(hfx_nu_api, "chunk_size", 512)))
    first_stop = min(chunk_size, ngrid)
    first_chunk = (
        np.asarray(grid_chunk(0, first_stop))
        if first_stop > 0
        else np.zeros((shape[0], 0, shape[2], shape[3]), dtype=np.float64)
    )
    bytes_per_grid = max(
        1,
        int(shape[0]) * int(shape[2]) * int(shape[3]) * int(first_chunk.dtype.itemsize),
    )
    target_chunk_bytes = 4 * 1024 * 1024
    hdf5_grid_chunk = max(
        1,
        min(first_stop, max(1, target_chunk_bytes // bytes_per_grid)),
    )
    chunks = (
        (shape[0], hdf5_grid_chunk, shape[2], shape[3])
        if first_stop > 0
        else None
    )
    dataset = group.create_dataset(
        "hfx_nu",
        shape=shape,
        dtype=first_chunk.dtype,
        chunks=chunks,
        compression="gzip",
        compression_opts=1,
    )
    if first_stop > 0:
        dataset[:, 0:first_stop] = first_chunk
    for start in range(first_stop, ngrid, chunk_size):
        stop = min(start + chunk_size, ngrid)
        dataset[:, start:stop] = np.asarray(grid_chunk(start, stop))


def _read_array(group: Any, name: str, *, array_backend: str = "jax") -> Any | None:
    if name not in group:
        return None
    array = group[name][()]
    if array_backend == "host":
        return np.asarray(array)
    if array_backend == "jax":
        return jnp.asarray(array)
    raise ValueError(f"Unsupported array_backend {array_backend!r}.")


def _clear_unused_integral_arrays(group: Any, molecule: Any) -> None:
    for field in (
        "eri_pair_matrix", "df_factors", "response_df_factors_j", "response_df_factors_k",
        "eri_ovov", "eri_ovvo", "eri_oovv",
    ):
        if getattr(molecule, field, None) is None and field in group:
            del group[field]


def _replace_direct_basis(group: Any, provider: Any) -> None:
    if "direct_basis" in group:
        del group["direct_basis"]
    if provider is not None:
        _write_direct_basis(group.create_group("direct_basis"), provider)


def write_restricted_molecule(group: Any, molecule: RestrictedMolecule) -> None:
    """Write a restricted molecule's large numerical inputs to an HDF5 group."""

    from gradscf.tddft._ris_stream import StreamedFit
    if isinstance(molecule.response_df_factors_j, StreamedFit):
        raise ValueError("Save the parent reference and rebuild the live RIS stream after loading.")
    # Reject unknown providers before mutating an existing cache group.
    provider = molecule.direct_basis
    if provider is not None:
        _validate_direct_basis(provider)
    grid_provider = getattr(molecule, "grid_ao", None)
    if grid_provider is not None:
        _validate_grid_ao(grid_provider, molecule.grid)
    group.attrs["nuclear_repulsion"] = float(molecule.nuclear_repulsion)
    group.attrs["exact_exchange_fraction"] = float(molecule.exact_exchange_fraction)
    group.attrs["max_memory"] = float(molecule.max_memory)
    if molecule.mf_energy is not None:
        group.attrs["mf_energy"] = float(molecule.mf_energy)
    if molecule.nocc is not None:
        group.attrs["nocc"] = int(molecule.nocc)
    if molecule.scf_converged is not None:
        group.attrs["scf_converged"] = bool(molecule.scf_converged)
    if molecule.runtime_scf_backend is not None:
        group.attrs["runtime_scf_backend"] = str(molecule.runtime_scf_backend)
    if molecule.response_df_metadata is not None:
        group.attrs["response_df_metadata"] = json.dumps(molecule.response_df_metadata)
    elif "response_df_metadata" in group.attrs:
        del group.attrs["response_df_metadata"]

    grid_group = group.require_group("grid")
    _write_array(grid_group, "weights", molecule.grid.weights)
    _write_array(grid_group, "coords", molecule.grid.coords)
    # A rewritten reference must not reload integral arrays from its old mode.
    _clear_unused_integral_arrays(group, molecule)
    for field in _ARRAY_FIELDS:
        if field == "hfx_nu":
            continue
        _write_array(group, field, getattr(molecule, field))
    _write_hfx_nu(group, molecule)
    _replace_direct_basis(group, provider)
    _replace_grid_ao(group, grid_provider)


def write_unrestricted_molecule(group: Any, molecule: UnrestrictedMolecule) -> None:
    """Write an unrestricted molecule's large numerical inputs to an HDF5 group."""

    provider = molecule.direct_basis
    if provider is not None:
        _validate_direct_basis(provider)
    grid_provider = getattr(molecule, "grid_ao", None)
    if grid_provider is not None:
        _validate_grid_ao(grid_provider, molecule.grid)
    group.attrs["nuclear_repulsion"] = float(molecule.nuclear_repulsion)
    group.attrs["exact_exchange_fraction"] = float(molecule.exact_exchange_fraction)
    group.attrs["max_memory"] = float(molecule.max_memory)
    if molecule.mf_energy is not None:
        group.attrs["mf_energy"] = float(molecule.mf_energy)
    if molecule.nocc_alpha is not None:
        group.attrs["nocc_alpha"] = int(molecule.nocc_alpha)
    if molecule.nocc_beta is not None:
        group.attrs["nocc_beta"] = int(molecule.nocc_beta)
    if molecule.runtime_scf_backend is not None:
        group.attrs["runtime_scf_backend"] = str(molecule.runtime_scf_backend)

    grid_group = group.require_group("grid")
    _write_array(grid_group, "weights", molecule.grid.weights)
    _write_array(grid_group, "coords", molecule.grid.coords)
    _clear_unused_integral_arrays(group, molecule)
    for field in _ARRAY_FIELDS:
        if field == "hfx_nu":
            continue
        if hasattr(molecule, field):
            _write_array(group, field, getattr(molecule, field))
    _write_hfx_nu(group, molecule)
    _replace_direct_basis(group, provider)
    _replace_grid_ao(group, grid_provider)


def read_restricted_molecule(
    group: Any,
    *,
    array_backend: str = "jax",
    hfx_nu_storage: str = "array",
    hfx_nu_chunk_size: int = 512,
) -> RestrictedMolecule:
    """Read a restricted molecule saved by :func:`write_restricted_molecule`."""

    grid_group = group["grid"]
    grid = QuadratureGrid(
        weights=_read_array(grid_group, "weights", array_backend=array_backend),
        coords=_read_array(grid_group, "coords", array_backend=array_backend),
    )
    kwargs = {}
    for field in _ARRAY_FIELDS:
        if field == "hfx_nu" and hfx_nu_storage == "chunked":
            kwargs[field] = None
        else:
            kwargs[field] = _read_array(group, field, array_backend=array_backend)
    hfx_nu_api = None
    if hfx_nu_storage == "chunked" and "hfx_nu" in group:
        from gradscf.dft.hfx import ChunkedHFXNu

        hfx_nu_api = ChunkedHFXNu.from_hdf5_dataset(
            str(group.file.filename),
            str(group["hfx_nu"].name),
            chunk_size=int(hfx_nu_chunk_size),
        )
    elif hfx_nu_storage != "array":
        raise ValueError(f"Unsupported hfx_nu_storage={hfx_nu_storage!r}.")
    metadata = json.loads(str(group.attrs.get("response_df_metadata", "null")))
    # Restore the immutable fit signature, optional RSH coefficients and
    # exchange window. Legacy response metadata dictionaries stay unchanged.
    if (isinstance(metadata, list) and len(metadata) == 3 and isinstance(metadata[0], list)
            and metadata[0][:1] in (["ris"], ["risp"])):
        metadata = tuple(tuple(x) if x is not None else None for x in metadata)
    return RestrictedMolecule(
        max_memory=float(group.attrs.get("max_memory", DEFAULT_MAX_MEMORY_MB)),
        ao=kwargs.pop("ao"),
        grid=grid,
        dipole_integrals=kwargs.pop("dipole_integrals"),
        rep_tensor=kwargs.pop("rep_tensor"),
        mo_coeff=kwargs.pop("mo_coeff"),
        mo_occ=kwargs.pop("mo_occ"),
        mo_energy=kwargs.pop("mo_energy"),
        rdm1=kwargs.pop("rdm1"),
        h1e=kwargs.pop("h1e"),
        nuclear_repulsion=float(group.attrs["nuclear_repulsion"]),
        mf_energy=(
            float(group.attrs["mf_energy"])
            if "mf_energy" in group.attrs
            else None
        ),
        exact_exchange_fraction=float(group.attrs.get("exact_exchange_fraction", 0.0)),
        nocc=(int(group.attrs["nocc"]) if "nocc" in group.attrs else None),
        scf_converged=(
            bool(group.attrs["scf_converged"])
            if "scf_converged" in group.attrs
            else None
        ),
        runtime_scf_backend=(
            str(group.attrs["runtime_scf_backend"])
            if "runtime_scf_backend" in group.attrs
            else None
        ),
        response_df_metadata=metadata,
        hfx_nu_api=hfx_nu_api,
        direct_basis=(
            _read_direct_basis(group["direct_basis"], array_backend=array_backend)
            if "direct_basis" in group else None
        ),
        grid_ao=(_read_grid_ao(group["grid_ao"], grid, array_backend=array_backend)
                 if "grid_ao" in group else None),
        **kwargs,
    )


def read_unrestricted_molecule(
    group: Any,
    *,
    array_backend: str = "jax",
    hfx_nu_storage: str = "array",
    hfx_nu_chunk_size: int = 512,
) -> UnrestrictedMolecule:
    """Read an unrestricted molecule saved by :func:`write_unrestricted_molecule`."""

    grid_group = group["grid"]
    grid = QuadratureGrid(
        weights=_read_array(grid_group, "weights", array_backend=array_backend),
        coords=_read_array(grid_group, "coords", array_backend=array_backend),
    )
    kwargs = {}
    for field in _ARRAY_FIELDS:
        if field == "hfx_nu" and hfx_nu_storage == "chunked":
            kwargs[field] = None
        else:
            kwargs[field] = _read_array(group, field, array_backend=array_backend)
    hfx_nu_api = None
    if hfx_nu_storage == "chunked" and "hfx_nu" in group:
        from gradscf.dft.hfx import ChunkedHFXNu

        hfx_nu_api = ChunkedHFXNu.from_hdf5_dataset(
            str(group.file.filename),
            str(group["hfx_nu"].name),
            chunk_size=int(hfx_nu_chunk_size),
        )
    elif hfx_nu_storage != "array":
        raise ValueError(f"Unsupported hfx_nu_storage={hfx_nu_storage!r}.")
    return UnrestrictedMolecule(
        max_memory=float(group.attrs.get("max_memory", DEFAULT_MAX_MEMORY_MB)),
        ao=kwargs.pop("ao"),
        grid=grid,
        dipole_integrals=kwargs.pop("dipole_integrals"),
        rep_tensor=kwargs.pop("rep_tensor"),
        mo_coeff=kwargs.pop("mo_coeff"),
        mo_occ=kwargs.pop("mo_occ"),
        mo_energy=kwargs.pop("mo_energy"),
        rdm1=kwargs.pop("rdm1"),
        h1e=kwargs.pop("h1e"),
        nuclear_repulsion=float(group.attrs["nuclear_repulsion"]),
        mf_energy=(
            float(group.attrs["mf_energy"])
            if "mf_energy" in group.attrs
            else None
        ),
        exact_exchange_fraction=float(group.attrs.get("exact_exchange_fraction", 0.0)),
        nocc_alpha=(int(group.attrs["nocc_alpha"]) if "nocc_alpha" in group.attrs else None),
        nocc_beta=(int(group.attrs["nocc_beta"]) if "nocc_beta" in group.attrs else None),
        direct_basis=(
            _read_direct_basis(group["direct_basis"], array_backend=array_backend)
            if "direct_basis" in group else None
        ),
        grid_ao=(_read_grid_ao(group["grid_ao"], grid, array_backend=array_backend)
                 if "grid_ao" in group else None),
        runtime_scf_backend=(
            str(group.attrs["runtime_scf_backend"])
            if "runtime_scf_backend" in group.attrs
            else None
        ),
        atom_coords=kwargs.pop("atom_coords"),
        atom_charges=kwargs.pop("atom_charges"),
        overlap_matrix=kwargs.pop("overlap_matrix"),
        ao_deriv1=kwargs.pop("ao_deriv1"),
        ao_laplacian=kwargs.pop("ao_laplacian"),
        hfx_omega_values=kwargs.pop("hfx_omega_values"),
        hfx_local=kwargs.pop("hfx_local"),
        hfx_fxx=kwargs.pop("hfx_fxx"),
        hfx_nu=kwargs.pop("hfx_nu"),
        hfx_nu_api=hfx_nu_api,
        pt2_local=kwargs.pop("pt2_local"),
        pt2_fock_response=kwargs.pop("pt2_fock_response"),
        scf_initial_density=kwargs.pop("scf_initial_density"),
        df_factors=kwargs.pop("df_factors"),
    )


__all__ = [
    "read_restricted_molecule",
    "read_unrestricted_molecule",
    "write_restricted_molecule",
    "write_unrestricted_molecule",
]
