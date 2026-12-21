"""Four-center collinear GW on a joint alpha/beta transition space."""
import jax
import jax.numpy as jnp

from .._memory import tree_storage_bytes, workspace_bytes, array_device
from ..ao2mo import transform_eri_blocks
from .conventional import _coulomb, _transition_plan
from .freq import scaled_legendre_grid


def transition_coefficients(coeffs, nocc):
    """Ordered (occupied, virtual) columns including zero-size spin sectors."""
    return tuple((c[:, :n], c[:, n:]) for c, n in zip(coeffs, nocc, strict=True))


def transition_gaps(spectra, nocc):
    """Spin-conserving transition energies, alpha then beta, occupied major."""
    return jnp.concatenate([(e[None, n:]-e[:n, None]).reshape(-1)
                            for e, n in zip(spectra, nocc, strict=True)])


def _blocks(spaces, pairs, source, max_memory, reserved):
    return transform_eri_blocks(spaces, pairs, **source, max_memory=max_memory,
                                reserved_bytes=reserved)


def prepare(inputs, source, *, fock, hcore, density, v_mf, max_memory,
            reserved_bytes, config, retarded_config):
    """Reuse restricted CD by folding the spin multiplicity into each vertex.

    In the restricted kernel D_R = 2 D_spin. Supplying V_TT / 2 and
    V_T,pq / sqrt(2) leaves V_pq,T (I - D_spin V_TT)^-1 D_spin V_T,rs
    unchanged. Bare exchange always uses the actual occupied spin orbitals.
    """
    coeffs, counts = inputs["mo_coeff"], inputs["nocc"]
    energies, orbs, nw = inputs["mo_energy"], inputs["orbs"], inputs["nw"]
    n = energies[0].size
    p = len(orbs)
    if any(jnp.iscomplexobj(x) for x in jax.tree.leaves(source)):
        raise NotImplementedError("Conventional UGW requires real AO integrals")
    if any(c.shape != (coeffs[0].shape[0], n) for c in coeffs):
        raise ValueError("Both UGW frames must have the same AO and MO dimensions")
    if v_mf is None and fock is None and density is None:
        raise ValueError("UGW needs spin Fock matrices or HF spin densities")
    if fock is not None and v_mf is None and (density is None or hcore is None):
        raise ValueError("A spin Fock requires density and hcore, or the reference potential")
    ov = transition_coefficients(coeffs, counts)
    active = [(o, v) for o, v in ov if o.shape[1] and v.shape[1]]
    t = sum(o.shape[1]*v.shape[1] for o, v in active)
    c = coeffs[0]
    reserve = reserved_bytes+tree_storage_bytes(inputs, density, fock, hcore, v_mf)
    resident = (reserve+tree_storage_bytes(source)
                + 8*(4*t*t+12*p*t*n+4*(0 if nw is None else nw+1)*p*n+8*c.shape[0]**2+8*n))
    plan = _transition_plan(c, t, 2*p*n, nw, max_memory, resident, config, retarded_config)
    matrices = []
    vertices = []
    targets = [m[:, jnp.asarray(orbs)] for m in coeffs]
    # Each active spin contributes charge transitions to *both* external
    # channels, including an entirely empty or full external channel.
    for o, v in active:
        spaces = [o, v, *coeffs, *targets]
        requests = [(0, 1, 2, 4), (0, 1, 3, 5)]
        if tuple(orbs) != tuple(range(n)):
            for a, b in active:
                k = len(spaces)
                spaces.extend((a, b))
                requests.append((0, 1, k, k+1))
        raw = _blocks(tuple(spaces), tuple(requests), source, max_memory,
                      reserve+tree_storage_bytes(matrices, vertices))
        m = o.shape[1]*v.shape[1]
        pairs = tuple(x.reshape(m, n, p) for x in raw[:2])
        vertices.append(jnp.concatenate(pairs, axis=-1))
        if len(raw) > 2:
            blocks = [x.reshape(m, -1) for x in raw[2:]]
        else:
            blocks = [x[:, :no, no:].reshape(m, -1)
                      for x, no in zip(pairs, counts) if 0 < no < n]
        matrices.append(jnp.concatenate(blocks, axis=1))
    if active:
        matrix = .5*jnp.concatenate(matrices)
        right = jnp.concatenate(vertices).transpose(2, 0, 1)/jnp.sqrt(2.)
    else:
        matrix = jnp.zeros((0, 0), c.dtype)
        right = jnp.zeros((2*p, 0, n), c.dtype)
    if v_mf is None and fock is not None:
        total = jnp.asarray(density).sum(axis=0)
        hartree = _coulomb(source, total, max_memory,
                           reserved_bytes=reserve+tree_storage_bytes(matrix, right))
        v_mf = jnp.asarray(fock)-hcore-hartree
    if v_mf is None:
        # HF subtraction uses the supplied density. Its response can differ
        # from the occupied projector even when the two primal values agree.
        d = jnp.asarray(density)
        if source.get("direct_basis") is not None:
            basis = source["direct_basis"]
            k = jnp.stack([basis.get_jk(dm, with_j=False, screening_threshold=0.)[1] for dm in d])
        elif source.get("eri_pair_matrix") is not None:
            from ..integrals.molecular.jk import build_jk_from_packed
            available = workspace_bytes(max_memory, resident_bytes=resident, device=array_device(c))
            _, k = build_jk_from_packed(source["eri_pair_matrix"], d, with_j=False,
                                        max_memory=min(64., available/1.e6))
        else:
            k = jnp.einsum("prsq,ars->apq", source["eri"], d, precision="highest")
        v_mf = -k
    corrections = []
    for s, ((occupied, _), cp) in enumerate(zip(ov, targets)):
        shift = -jnp.einsum("mp,mn,np->p", cp, v_mf[s], cp)
        if counts[s]:
            exchange, = _blocks((cp, occupied), ((0, 1, 1, 0),), source, max_memory,
                                reserve+tree_storage_bytes(matrix, right, v_mf))
            shift -= jnp.einsum("piip->p", exchange)
        corrections.append(jnp.zeros_like(energies[s]).at[jnp.asarray(orbs)].set(shift))
    # True chemists' Coulomb integrals are symmetric under pair interchange.
    return dict(plan=plan, matrix=matrix, right=right, left_i=right, left_r=right,
                delta_v=tuple(corrections), grid=None if nw is None else scaled_legendre_grid(nw))
