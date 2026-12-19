"""Selected molecular GW vertices; AO2MO algorithms remain in gradscf.ao2mo."""
import jax.numpy as jnp
import jax
import numpy as np

from .._memory import DEFAULT_MAX_MEMORY_MB, array_storage_bytes
from ..ao2mo import MOIntegralProvider
from ..ao2mo.df import project_ri_windows


def _integral_device(mean_field):
    return getattr(getattr(mean_field, "execution_plan", None), "integral_device", "auto")


def _auxiliary_plan(mean_field, auxiliary_basis):
    from .. import integrals

    spec, cart = mean_field._spec(), mean_field.mol.cart
    orbital, parameters = integrals.prepare_basis(spec, mean_field.mol.basis, cart=cart)
    auxiliary, aux_parameters = integrals.prepare_basis(spec, auxiliary_basis, cart=cart)
    plan = integrals.make_auxiliary_plan(orbital, auxiliary, integral_device=_integral_device(mean_field))
    return plan, parameters, aux_parameters


def auxiliary_factors(mean_field, auxiliary_basis, *, max_memory, packed=False):
    """Independent, fixed-geometry libcint RI; never rerun/change the SCF.

    Bound simultaneous owners before generating the packed 3c tensor.
    Auto placement prefers the orbital device when its RI backend and
    workspace permit it. A strict GPU source requires full-rank CUDA RI.
    """
    from .._memory import tree_storage_bytes, workspace_bytes, array_device
    from ..integrals.molecular.density_fitting import _ri_device, unpack_factors
    resident = tree_storage_bytes(getattr(mean_field, "_scf_inputs", None),
        getattr(mean_field, "scf_result", None), getattr(mean_field, "reference", None))
    device = array_device(mean_field.mo_energy)
    strict = _integral_device(mean_field) == "gpu"
    if strict and getattr(device, "platform", None) != "gpu":
        raise RuntimeError("Strict GPU GW requires GPU-resident reference orbitals.")
    cpu = None if strict else jax.devices("cpu")[0]
    preparation = device if strict else cpu
    with jax.default_device(preparation):
        plan, parameters, ap = _auxiliary_plan(mean_field, auxiliary_basis)
    n, p = plan.orbital.nao, plan.auxiliary.nao
    npair = n*(n+1)//2
    unpack_workspace = 0 if packed else 2*p*n*n
    minimum = 8*(5*p*npair+unpack_workspace+8*p*p)
    hybrid = plan.integral_device == "cpu" and getattr(device, "platform", None) == "gpu"
    unpack_after_transfer = False
    if device is not None and device.platform != "cpu":
        destination = workspace_bytes(max_memory, resident_bytes=resident, device=device)
        if 8*p*(npair if packed else n*n) > destination:
            raise ValueError("RI factors exceed the destination-device memory budget before transfer")
        if minimum <= destination:
            preparation = _ri_device(device, plan)
        elif strict:
            raise ValueError("Strict GPU RI preparation exceeds the destination-device memory budget.")
        # Send only the triangle when the GPU can expand it. The host
        # whitening path is still usable when only the final array fits.
        unpack_after_transfer = hybrid and not packed and 8*(p*npair + unpack_workspace) <= destination
    if not strict:
        host_limit = getattr(mean_field.execution_plan, "max_memory", max_memory) if hybrid else max_memory
        available = workspace_bytes(host_limit, resident_bytes=resident, device=cpu)
        needed = minimum - (8*unpack_workspace if unpack_after_transfer else 0)
        if (needed if preparation == cpu else 8*8*p*p) > available:
            raise ValueError("Known RI preparation workspace exceeds max_memory; full packed 3c data cannot fit")
    with jax.default_device(preparation):
        parameters, ap = jax.device_put((parameters, ap), preparation)
        factors = plan.factors(parameters, ap)
        if not packed and not unpack_after_transfer:
            factors = unpack_factors(factors, n)
    if device is None:
        return factors
    factors = jax.device_put(factors, device)
    if unpack_after_transfer:
        with jax.default_device(device):
            return unpack_factors(factors, n)
    return factors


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
    """Share ordered G, W and bare exchange vertices in one AO2MO pass."""
    coefficients = jnp.asarray(coefficients)
    packed = factors.ndim == 2
    # Exchange includes all occupied orbitals even if the Green window does not.
    occupied = tuple(range(nocc))
    extended = tuple(dict.fromkeys((*g_orbitals, *occupied)))
    square = set(extended) == set(orbs)
    if square:
        extended = tuple(orbs)
    p = {i: k for k, i in enumerate(orbs)}
    m = {i: k for k, i in enumerate(extended)}

    def panel(indices):
        if tuple(indices) == tuple(range(coefficients.shape[1])):
            return coefficients
        return coefficients[:, jnp.asarray(indices, dtype=jnp.int32)]

    def indices(space, subset):
        return jnp.asarray([space[i] for i in subset], dtype=jnp.int32)

    spaces = {"p": panel(orbs)}
    requests = ["Qpp"] if square else ["Qpm"]
    if not square:
        spaces["m"] = panel(extended)
        if not packed:
            requests.append("Qmp")
    from_pm = p.keys() >= set(screening_occupied) and m.keys() >= set(screening_virtual)
    from_mp = p.keys() >= set(screening_virtual)  # m always includes every occupied orbital
    if not (from_pm or from_mp):
        spaces.update(o=panel(screening_occupied), v=panel(screening_virtual))
        requests.append("Qov")
    if all(c is not coefficients for c in spaces.values()):
        reserved_bytes += array_storage_bytes(coefficients)
    provider = MOIntegralProvider(spaces, df_factors=factors, max_memory=max_memory,
                                  reserved_bytes=reserved_bytes)
    blocks = provider.request_many(*requests)
    pm = blocks[0]
    # Dense raw factors are ordered. Only a packed source certifies symmetry.
    mp = pm if packed else (pm if square else blocks[1]).swapaxes(1, 2)
    if from_pm:
        ov = pm[:, indices(p, screening_occupied)[:, None], indices(m, screening_virtual)]
    elif from_mp:
        ov = mp[:, indices(p, screening_virtual), indices(m, screening_occupied)[:, None]]
    else:
        ov = blocks[-1]
    occ = indices(m, occupied)
    left = pm[:, :, occ]
    exchange = -jnp.einsum("Qpi,Qpi->p", left, left if packed else mp[:, :, occ], precision="highest")
    if tuple(g_orbitals) != extended:
        green = indices(m, g_orbitals)
        pm = pm[:, :, green]
        mp = pm if packed else mp[:, :, green]
    return dict(b_ov=ov, b_pm=pm, b_mp=mp, exchange=exchange)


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

    if auxiliary_plan.integral_device == "gpu":
        raise NotImplementedError("Strict GPU GW cannot use streamed RI with host whitening.")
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


def conventional_source(mean_field):
    """Reuse the real SCF Coulomb source without a pair eigendecomposition."""
    from dataclasses import replace
    inputs = mean_field._scf_inputs
    for name in ("direct_basis", "eri_pair_matrix", "eri"):
        value = getattr(inputs, name, None)
        if value is not None and (name == "direct_basis" or np.size(value)):
            if name == "eri" and np.ndim(value) == 2:
                return {"eri_pair_matrix": value}
            if name != "direct_basis" and np.ndim(value) == 1:
                # Rebind the exact native source instead of expanding s8 here.
                continue
            return {name: value}
    mol = getattr(mean_field, "mol", None)
    route = _integral_device(mean_field)
    if not getattr(mol, "cart", True):
        from ..integrals import make_plan, prepare_basis
        from ..integrals.backends.native.jk import NativeDirectBasis

        topology, parameters = prepare_basis(mean_field._spec(), mol.basis, cart=mol.cart)
        return {"direct_basis": NativeDirectBasis(make_plan(topology), parameters,
                                                  integral_device=route)}
    # Keep learned contraction/exponent values and their AO normalization;
    # a named molecular basis need not describe the actual SCF basis.
    from ..integrals.libcint import bind_cartesian
    basis = getattr(inputs, "basis", None)
    if basis is None:
        raise RuntimeError("Conventional GW requires the actual AO basis or a native/packed Coulomb source")
    provider = bind_cartesian(basis).direct()
    primitive = replace(provider.primitive_basis, integral_device=route)
    return {"direct_basis": replace(provider, primitive_basis=primitive)}
