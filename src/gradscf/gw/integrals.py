"""Selected molecular GW vertices; AO2MO algorithms remain in gradscf.ao2mo."""
import jax.numpy as jnp
import jax
import numpy as np

from .._memory import DEFAULT_MAX_MEMORY_MB, array_storage_bytes
from ..ao2mo.df import project_ri_windows, transform_df_factors


def _auxiliary_plan(mean_field, auxiliary_basis):
    from .. import integrals

    spec, cart = mean_field._spec(), mean_field.mol.cart
    orbital, parameters = integrals.prepare_basis(spec, mean_field.mol.basis, cart=cart)
    auxiliary, aux_parameters = integrals.prepare_basis(spec, auxiliary_basis, cart=cart)
    return integrals.make_auxiliary_plan(orbital, auxiliary), parameters, aux_parameters


def auxiliary_factors(mean_field, auxiliary_basis, *, max_memory, packed=False):
    """Independent, fixed-geometry libcint RI; never rerun/change the SCF.

    Bound simultaneous owners before generating the packed 3c tensor.
    Prefer the orbital device when its RI backend and workspace permit it.
    """
    from .._memory import tree_storage_bytes, workspace_bytes, array_device
    from ..integrals.molecular.density_fitting import _ri_device, unpack_factors
    resident = tree_storage_bytes(getattr(mean_field, "_scf_inputs", None),
        getattr(mean_field, "scf_result", None), getattr(mean_field, "reference", None))
    device = array_device(mean_field.mo_energy)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        plan, parameters, ap = _auxiliary_plan(mean_field, auxiliary_basis)
    n, p = plan.orbital.nao, plan.auxiliary.nao
    npair = n*(n+1)//2
    unpack_workspace = 0 if packed else 2*p*n*n
    minimum = 8*(5*p*npair+unpack_workspace+8*p*p)
    preparation = cpu
    if device is not None and device.platform != "cpu":
        destination = workspace_bytes(max_memory, resident_bytes=resident, device=device)
        if 8*p*(npair if packed else n*n) > destination:
            raise ValueError("RI factors exceed the destination-device memory budget before transfer")
        if minimum <= destination:
            preparation = _ri_device(device, plan)
    available = workspace_bytes(max_memory, resident_bytes=resident, device=cpu)
    if (minimum if preparation == cpu else 8*8*p*p) > available:
        raise ValueError("Known RI preparation workspace exceeds max_memory; full packed 3c data cannot fit")
    with jax.default_device(preparation):
        parameters, ap = jax.device_put((parameters, ap), preparation)
        factors = plan.factors(parameters, ap)
        if not packed:
            factors = unpack_factors(factors, n)
    return factors if device is None else jax.device_put(factors, device)


def starting_potential(mean_field, density, fock, hcore, *, max_memory):
    """F-h-J from the ACTUAL SCF representation, independently of GW fitting."""
    from ..integrals.molecular.jk import build_j_from_df, build_jk_from_packed
    source = getattr(mean_field, "_scf_inputs", None)
    if source is None:
        source = mean_field.reference
    factors = getattr(source, "df_factors", None)
    direct = getattr(source, "direct_basis", None)
    pair = getattr(source, "eri_pair_matrix", None)
    eri = getattr(source, "eri", None)
    if eri is None:
        eri = getattr(source, "rep_tensor", None)
    if factors is not None:
        coulomb = build_j_from_df(factors, density)
    elif direct is not None:
        from ..integrals.backends.native.jk import _selected_jk
        coulomb, _ = _selected_jk(direct, density, with_k=False,
            screening_threshold=getattr(mean_field, "direct_scf_tol", 0.),
            workers=getattr(mean_field, "direct_scf_workers", 1))
    elif pair is not None:
        coulomb, _ = build_jk_from_packed(pair, density, with_k=False, max_memory=max_memory)
    elif eri is not None and eri.ndim in (1, 2):
        coulomb, _ = build_jk_from_packed(eri, density, with_k=False, max_memory=max_memory)
    elif eri is not None and eri.ndim == 4:
        coulomb = jnp.einsum("pqrs,rs->pq", eri, density, precision="highest")
    else:
        raise RuntimeError("The SCF reference does not expose its actual Coulomb action")
    return jnp.asarray(fock)-jnp.asarray(hcore)-coulomb


def prepare_selected_factors(factors, coefficients, *, nocc, orbs, g_orbitals,
                             screening_occupied, screening_virtual,
                             max_memory=DEFAULT_MAX_MEMORY_MB, reserved_bytes=0):
    """Prepare distinct ordered vertices without the full Qmn array.

    Windows are validated original-MO indices from the driver. Raw AO factors
    need not be symmetric, so the two vertices are transformed independently.
    Each AO2MO call reserves already prepared outputs under the same budget.
    """
    coefficients = jnp.asarray(coefficients)
    output = {}
    reservation = reserved_bytes+array_storage_bytes(coefficients)
    def transform(left, right):
        c_left = coefficients[:, jnp.asarray(left, dtype=jnp.int32)]
        c_right = coefficients[:, jnp.asarray(right, dtype=jnp.int32)]
        return transform_df_factors(factors, c_left, c_right,
            max_memory=max_memory,
            reserved_bytes=reservation+array_storage_bytes(*output.values()))
    output["b_ov"] = transform(screening_occupied, screening_virtual)
    output["b_pm"] = transform(orbs, g_orbitals)
    if factors.ndim == 2:
        # Packing certifies AO symmetry. Reuse the same ordered vertex for
        # the transpose and for exchange if G covers the occupied orbitals.
        output["b_mp"] = output["b_pm"]
        positions = {orbital: index for index, orbital in enumerate(g_orbitals)}
        occupied = tuple(range(nocc))
        left = (output["b_pm"][:, :, jnp.asarray([positions[i] for i in occupied], dtype=jnp.int32)]
                if all(i in positions for i in occupied) else transform(orbs, occupied))
        output["exchange"] = -jnp.einsum("Qpi,Qpi->p", left, left, precision="highest")
        return output

    output["b_mp"] = transform(g_orbitals, orbs).transpose(0, 2, 1)
    # Bare exchange uses ALL reference occupied orbitals, independently of
    # the G/W correlation windows. Its output is only the requested diagonal.
    occupied = tuple(range(nocc))
    left = transform(orbs, occupied)
    right = transform_df_factors(factors,
        coefficients[:, :nocc], coefficients[:, jnp.asarray(orbs, dtype=jnp.int32)],
        max_memory=max_memory, reserved_bytes=reservation+
        array_storage_bytes(*output.values(), left)).transpose(0, 2, 1)
    output["exchange"] = -jnp.einsum("Qpi,Qpi->p", left, right, precision="highest")
    return output


def prepare_restricted(factors, coefficients, energy, *, nocc, orbs, g_orbitals,
                       screening_occupied, screening_virtual, nw, fock, hcore,
                       density, v_mf=None, max_memory=DEFAULT_MAX_MEMORY_MB,
                       reserved_bytes=0, screening_config=None, retarded_config=None):
    """Call-local fixed-orbital data, with all numerical AD dependencies live."""
    from ._memory import plan_gw
    from ..integrals.molecular.jk import build_j_from_df
    reserved = reserved_bytes+array_storage_bytes(energy, fock, hcore, density, v_mf)
    plan = plan_gw(factors, coefficients, nocc=nocc, n_targets=len(orbs),
        n_g=len(g_orbitals), screening_shape=(len(screening_occupied), len(screening_virtual)),
        nw=nw, max_memory=max_memory, reserved_bytes=reserved, screening_config=screening_config,
        retarded_config=retarded_config)
    vertices = prepare_selected_factors(factors, coefficients, nocc=nocc, orbs=orbs,
        g_orbitals=g_orbitals, screening_occupied=screening_occupied,
        screening_virtual=screening_virtual, max_memory=max_memory, reserved_bytes=reserved)
    if v_mf is None:
        v_mf = jnp.asarray(fock)-jnp.asarray(hcore)-build_j_from_df(factors, density)
    elif v_mf.shape != fock.shape:
        raise ValueError("v_mf_matrix must match the AO Fock matrix")
    targets = coefficients[:, jnp.asarray(orbs)]
    delta = vertices["exchange"]-jnp.einsum("mp,mn,np->p", targets, v_mf, targets, precision="highest")
    return dict(vertices=vertices, plan=plan,
                delta_v=jnp.zeros_like(energy).at[jnp.asarray(orbs)].set(delta))


def _projection_columns(device, nao, occupied, targets):
    """Bound the atomic updates per 3c pair and avoid expanding full MO spaces."""
    from ..integrals.backends.native.density_fitting import cuda_projection_available

    columns = tuple(dict.fromkeys((*occupied, *targets)))
    if (device.platform == "gpu" and 0 < len(columns) <= min(32, nao//2)
            and cuda_projection_available()):
        return columns
    return ()


def prepare_streamed_restricted(auxiliary_plan, parameters, aux_parameters, coefficients, energy, *,
                                nocc, orbs, g_orbitals, screening_occupied, screening_virtual,
                                nw, v_mf, max_memory=DEFAULT_MAX_MEMORY_MB, reserved_bytes=0,
                                screening_config=None, retarded_config=None):
    """Project native value blocks before applying the complete Coulomb metric.

    This eager preparation uses the actual SCF potential supplied by the
    caller. Project each raw AO tile on its generation device. Only selected
    MO panels are staged for host whitening with the complete metric.
    """
    from .._memory import array_device, workspace_bytes
    from ..integrals.molecular.density_fitting import _ri_device
    from ._memory import plan_gw

    coefficients, energy, v_mf = map(jnp.asarray, (coefficients, energy, v_mf))
    if any(jnp.iscomplexobj(x) for x in (coefficients, energy, v_mf)):
        raise NotImplementedError("Native streamed RI preparation requires real orbital data")
    coefficients, energy = coefficients.astype(jnp.float64), energy.astype(jnp.float64)
    nao, raw_aux = auxiliary_plan.orbital.nao, auxiliary_plan.auxiliary.nao
    if coefficients.shape[0] != nao or v_mf.shape != (nao, nao):
        raise ValueError("Streamed GW requires coefficients and an actual SCF potential in the supplied AO basis")
    if any(isinstance(x, jax.core.Tracer) for x in (coefficients, energy, v_mf)):
        raise NotImplementedError("Native streamed RI preparation is eager with fixed integrals and orbitals")

    # Bare exchange also needs any reference occupied orbitals outside G.
    extended_g = tuple(dict.fromkeys((*g_orbitals, *range(nocc))))
    positions = {index: offset for offset, index in enumerate(extended_g)}
    nq, no, nv = len(orbs), len(screening_occupied), len(screening_virtual)
    ov_size = no*nv
    width = ov_size + nq*len(extended_g)
    npair = nao*(nao+1)//2
    cpu = jax.devices("cpu")[0]
    destination = array_device(coefficients)
    reserved = reserved_bytes + array_storage_bytes(energy, v_mf)
    # Host metric factorization, raw/white selected arrays, their finite
    # checks and the coefficient panels may coexist during preparation.
    resident = (reserved + array_storage_bytes(coefficients)
                + 8*(8*raw_aux**2 + 3*raw_aux*width + 4*nao**2))
    available = workspace_bytes(max_memory, resident_bytes=resident, device=cpu)
    per_row = 8*(2*npair + 3*nao**2 + 2*nao*max(no, nv, nq, len(extended_g)) + 2*width)
    largest_shell = max(auxiliary_plan._auxiliary_shell_widths())
    preparation = _ri_device(destination, auxiliary_plan)
    columns = _projection_columns(preparation, nao, screening_occupied, orbs)
    tile_limit = 64
    if preparation != cpu:
        # The raw and whitened MO panels stay on the host. Charge only
        # the metric and coefficient panels against the device tile budget.
        panels = reserved + array_storage_bytes(coefficients) + 8*(8*raw_aux**2 + 4*nao**2)
        space = workspace_bytes(max_memory, device=preparation)
        # A shared half transform, two gathers and both ordered output panels.
        tile_bytes = 8*(3*nao*len(columns) + 3*width) if columns else per_row
        if space < panels + largest_shell*tile_bytes:
            preparation, columns = cpu, ()
        else:
            available = min(available, space-panels)
            # Spend at most the previous 64-row workspace on a wider tile.
            if columns:
                tile_limit = max(64, min(512, 64*per_row//tile_bytes))
            per_row = tile_bytes
    max_rows = min(max(tile_limit, largest_shell), available//per_row)
    if max_rows < largest_shell:
        raise ValueError("Streamed RI workspace exceeds the memory budget for one auxiliary shell")

    with jax.default_device(preparation):
        parameters, aux_parameters = jax.device_put((parameters, aux_parameters), preparation)
        c = jax.device_put(coefficients, preparation)

        def panel(indices):
            return c[:, jnp.asarray(indices, dtype=jnp.int32)]

        left = panel(columns) if columns else None
        metric, blocks = auxiliary_plan.metric_and_blocks(
            parameters, aux_parameters, max_rows=max_rows, left=left)
        execution = plan_gw(None, coefficients, naux=metric.matrix.shape[0], nocc=nocc,
            n_targets=nq, n_g=len(g_orbitals), screening_shape=(no, nv), nw=nw,
            max_memory=max_memory, reserved_bytes=reserved, screening_config=screening_config,
            retarded_config=retarded_config)
        lookup = {orb: i for i, orb in enumerate(columns)}

        def window(rows, cols):
            selected = (jnp.asarray([lookup[i] for i in rows], dtype=jnp.int32)
                        if columns else panel(rows))
            return selected, panel(cols)

        windows = (window(screening_occupied, screening_virtual), window(orbs, extended_g))
        raw = np.empty((raw_aux, width), dtype=np.float64)
        offset = 0
        for block in blocks:
            end = offset + block.shape[0]
            # Conversion synchronizes before the producer can allocate its next tile.
            raw[offset:end] = np.asarray(project_ri_windows(block, windows))
            offset = end
            del block
        white = metric.whiten(raw)
        del raw, metric

    rank = white.shape[0]
    ov = white[:, :ov_size].reshape(rank, no, nv)
    extended = white[:, ov_size:].reshape(rank, nq, len(extended_g))
    b_g = extended[:, :, [positions[i] for i in g_orbitals]]
    b_occ = extended[:, :, [positions[i] for i in range(nocc)]]
    exchange = -np.einsum("Qpi,Qpi->p", b_occ, b_occ)
    b_ov, b_pm, exchange = jax.device_put((ov, b_g, exchange), destination)
    targets = coefficients[:, jnp.asarray(orbs, dtype=jnp.int32)]
    delta = exchange - jnp.einsum("mp,mn,np->p", targets, v_mf, targets, precision="highest")
    return dict(vertices=dict(b_ov=b_ov, b_pm=b_pm, b_mp=b_pm, exchange=exchange),
                plan=execution, delta_v=jnp.zeros_like(energy).at[jnp.asarray(orbs)].set(delta))


@jax.jit
def screen_restricted(preparation, screen_pairs, frequencies, *, iw_time_grid=None):
    """Energy-dependent W preparation; W0 may be reused only within one call."""
    if iw_time_grid is not None:
        from .imaginary_time import screen_restricted_imaginary_time
        from .outer_response import require_valid

        if frequencies.shape != (iw_time_grid.frequencies.size+1,):
            raise ValueError("Imaginary-time fit must use the same CD frequency grid")
        difference = jnp.max(jnp.abs(frequencies[1:]-iw_time_grid.frequencies))
        require_valid((difference == 0.) & (frequencies[0] == 0.), difference,
                      "imaginary-time CD frequency grid")
        return screen_restricted_imaginary_time(preparation, screen_pairs, iw_time_grid)

    from .screened import screened_w_selected
    from .polarizability import rho_response_iw
    vertices, plan = preparation["vertices"], preparation["plan"]
    ov = vertices["b_ov"]
    return screened_w_selected(vertices["b_mp"],
        lambda w: rho_response_iw(w, screen_pairs, ov, spin_factor=4.),
        frequencies, plan, channels=((screen_pairs, ov, 4.),))
