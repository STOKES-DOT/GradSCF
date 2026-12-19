"""Four-center qsGW in the current occupied–virtual transition space.

V is the bare (ia|jb) block. Only (ia|pq) is transformed at each orbital
update. At imaginary frequency the screened correlation action is

    (I-DV)^-1 D R = -[V + diag((gap²+w²)/(4 gap))]^-1 R.

This symmetric form allows all pole rows to share one Cholesky factor.
The real axis uses the original transition equation and CD broadening.
"""
from dataclasses import replace

import jax
import jax.numpy as jnp

from .._memory import array_device, array_storage_bytes, workspace_bytes
from ..ao2mo import transform_eri_block
from ..integrals.molecular.jk import build_jk_from_packed
from ..solvers import LinearSolverConfig
from ._memory import plan_qsgw
from .conventional import _retarded_weights, _transition_solve, retarded_action
from .outer_response import require_valid


def transition_plan(coeff, nocc, *, nw, max_memory, resident, screening_config, retarded_config):
    """Budget OV vertices and the same tiled mode-A sweeps as the RI path."""
    n = coeff.shape[1]
    t = nocc*(n-nocc)
    vertex = jax.ShapeDtypeStruct((t, n, n), coeff.dtype)
    ov = jax.ShapeDtypeStruct((t, nocc, n-nocc), coeff.dtype)
    if screening_config is not None and not isinstance(screening_config, LinearSolverConfig):
        raise TypeError("Four-center qsGW requires a LinearSolverConfig")
    config = screening_config or LinearSolverConfig(
        method="gmres" if t > 256 else "direct", rtol=1.e-11, atol=1.e-13, restart=40)
    if config.method == "direct" and 2*t > config.max_dense:
        raise ValueError("Four-center qsGW exceeds max_dense, use GMRES screening")
    plan = plan_qsgw(vertex, ov, nw=nw, max_memory=max_memory, reserved_bytes=resident,
                     screening_config=None if config.method == "direct" else config,
                     retarded_config=retarded_config)
    workspace_bytes(max_memory, resident_bytes=plan.resident_bytes+plan.working_bytes,
                    device=array_device(coeff))
    return replace(plan, screening_config=plan.screening_config or config)


def _native_batch(basis, available):
    """Fit up to eight native transition densities under the current budget."""
    from ..integrals.backends.native.jk import native_jk_workspace_bytes
    staging = 0
    per_density = 8*5*basis.nao**2
    while hasattr(basis, "primitive_basis"):
        staging += 8*4*basis.transform.size
        basis = basis.primitive_basis
        per_density += 8*6*basis.nao**2
    scratch = native_jk_workspace_bytes(basis, 1, 0.)
    if scratch is None or scratch+staging+per_density > available:
        raise ValueError("Native qsGW J/K workspace exceeds the memory budget")
    return min(8, (available-staging-scratch)//per_density)


def vertices(source, c, nocc, *, max_memory, resident, response):
    """Transform only the ordered OV panel in the current MO frame."""
    t = nocc*(c.shape[1]-nocc)
    basis = source["direct_basis"]
    if basis is not None and response:
        # Custom-root JVPs can materialize basis tangents. The native J
        # primitive supports those along with orbital and geometry response.
        # (ia|pq) = C_p.T J[sym(C_i C_a.T)] C_q, in bounded OV tiles.
        available = workspace_bytes(max_memory, resident_bytes=resident+3*t*c.shape[1]**2*8,
                                    device=array_device(c))
        batch = min(t, _native_batch(basis, available))
        nv = c.shape[1]-nocc

        @jax.checkpoint
        def row(index):
            i, a = jnp.divmod(index, nv)
            density = jnp.outer(c[:, i], c[:, nocc+a])
            j, _ = basis.get_jk(.5*(density+density.T), with_k=False, screening_threshold=0.)
            return c.T @ j @ c
        return jax.lax.map(row, jnp.arange(t), batch_size=batch)
    source_bytes = array_storage_bytes(*jax.tree.leaves(source))
    b = transform_eri_block((c[:, :nocc], c[:, nocc:], c, c), **source,
                            max_memory=max_memory, reserved_bytes=resident-source_bytes)
    return b.reshape(t, c.shape[1], c.shape[1])


def hf_potential(source, coeff, density, *, max_memory, resident):
    """Project exact AO J − K/2 onto the fixed orthonormal frame."""
    d = coeff @ density @ coeff.T
    available = workspace_bytes(max_memory, resident_bytes=resident, device=array_device(coeff))
    if source["direct_basis"] is not None:
        basis = source["direct_basis"]
        _native_batch(basis, available)
        j, k = basis.get_jk(d, screening_threshold=0.)
    elif source["eri_pair_matrix"] is not None:
        j, k = build_jk_from_packed(source["eri_pair_matrix"], d,
                                    max_memory=min(64., available/1.e6))
    else:
        j = jnp.einsum("pqrs,rs->pq", source["eri"], d, precision="highest")
        k = jnp.einsum("prsq,rs->pq", source["eri"], d, precision="highest")
    return coeff.T @ (j-.5*k) @ coeff


def transition_data(energy, b, nocc):
    """Project roundoff on the physical pair-exchange symmetry of (ia|jb)."""
    gap = (energy[nocc:][None, :]-energy[:nocc, None]).reshape(-1)
    v = b[:, :nocc, nocc:].reshape(gap.size, gap.size)
    defect = jnp.max(jnp.abs(v-v.T))
    threshold = 64*energy.size*jnp.finfo(v.dtype).eps*jnp.maximum(1., jnp.max(jnp.abs(v)))
    require_valid(defect <= threshold, defect, "qsGW four-center OV symmetry")
    return dict(gap=gap, matrix=.5*(v+v.T))


def real_action(frequency, rhs, transition, eta, plan):
    """Apply (I-DV)^-1 D for an own-pole or single off-diagonal endpoint."""
    cfg = plan.real_axis_config or plan.screening_config
    if cfg.method == "direct" or plan.retarded_batch_size:
        return retarded_action(frequency[None], rhs[None], transition, eta, cfg)[0]
    d = _retarded_weights(frequency, transition["gap"], eta)
    return _transition_solve(transition["matrix"], d, rhs, cfg).solution
