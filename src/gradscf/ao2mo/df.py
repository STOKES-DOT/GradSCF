"""Selected three-index DF factors with bounded auxiliary workspaces."""
import jax
import jax.numpy as jnp

from gradscf._memory import (DEFAULT_MAX_MEMORY_MB, array_device, array_storage_bytes,
                             validate_memory_mb, validate_reserved_bytes, workspace_bytes)


@jax.jit
def project_ri_windows(block, windows):
    """Finish ordered MO windows of a packed or left-projected 3c tile.

    For projected input each left panel is an index array into a shared
    set of columns. For packed input it contains the actual coefficients.
    """
    if block.ndim == 2:
        from gradscf.integrals.molecular.density_fitting import unpack_factors
        dense = unpack_factors(block, windows[0][0].shape[0])

    panels = []
    for left, right in windows:
        if block.ndim == 2:
            panel = jnp.einsum("Qij,ip,ja->Qpa", dense, left, right, precision="highest")
        else:
            panel = jnp.einsum("Qpj,ja->Qpa", block[:, left], right, precision="highest")
        panels.append(panel.reshape(block.shape[0], -1))
    return jnp.concatenate(panels, axis=1)


def _factor_block_size(factors, left, right, max_memory, reserved_bytes):
    dtype = jnp.result_type(factors, left, right)
    q, nao = factors.shape[0], left.shape[0]
    nl, nr = left.shape[1], right.shape[1]
    resident = reserved_bytes+array_storage_bytes(factors, left, right)+2*q*nl*nr*dtype.itemsize
    available = workspace_bytes(max_memory, resident_bytes=resident,
                                device=array_device(factors, left, right))
    if not q or not nl or not nr:
        return 0
    # Promoted auxiliary slice, both possible half-transform layouts and
    # immutable output updates. The original AO factors remain caller-owned.
    per_aux = (nao*nao+2*nao*max(nl, nr)+3*nl*nr)*dtype.itemsize
    max_block = q
    if factors.ndim == 2:
        # The packed slice and two intermediate AO scatter buffers can
        # coexist with the promoted dense tile.
        per_aux += (factors.shape[1]+2*nao*nao)*factors.dtype.itemsize
        max_block = min(q, 64)
    if available < per_aux:
        raise ValueError('Minimum DF factor workspace exceeds the memory budget')
    return min(max_block, available//per_aux)


def transform_df_factors(factors, left, right, *, max_memory=DEFAULT_MAX_MEMORY_MB,
                          reserved_bytes=0):
    """Return B[Q,i,a] without a four-index output or a padded AO-factor copy.

    Accept dense (Q,nao,nao) or symmetric lower-triangular packed (Q,npair)
    factors in NumPy tril_indices order. Dense factors retain their ordering.
    Packed factors expand one auxiliary tile at a time. The complete requested
    Qia output is mandatory; only the auxiliary contraction workspace is tiled.
    Checkpointing recomputes block intermediates in AD. The necessary input
    cotangent and arbitrary outer AD/allocator storage remain outside this plan.
    """
    maximum, reserved = validate_memory_mb(max_memory), validate_reserved_bytes(reserved_bytes)
    factors, left, right = map(jnp.asarray, (factors, left, right))
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError('Supply two coefficient matrices in the same AO basis')
    nao = left.shape[0]
    packed = factors.ndim == 2
    expected = (nao*(nao+1)//2,) if packed else (nao, nao)
    if factors.shape[1:] != expected:
        raise ValueError('Supply dense or lower-triangular packed AO factors matching the coefficient matrices')
    if any(jnp.iscomplexobj(a) for a in (factors, left, right)):
        raise NotImplementedError('DF transformations require real arrays')
    block = _factor_block_size(factors, left, right, maximum, reserved)
    output = jnp.zeros((factors.shape[0], left.shape[1], right.shape[1]),
                       jnp.result_type(factors, left, right))
    if not block:
        return output
    def contract(value):
        if packed:
            from gradscf.integrals.molecular.density_fitting import unpack_factors
            value = unpack_factors(value, nao)
        return jnp.einsum('Qpq,pi,qa->Qia', value, left, right, precision='highest')
    def step(index, value):
        start = index*block
        source = jax.lax.dynamic_slice_in_dim(factors, start, block, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(value, contract(source), start, axis=0)
    full, remainder = divmod(factors.shape[0], block)
    output = jax.lax.fori_loop(0, full, jax.checkpoint(step, prevent_cse=False), output)
    if remainder:
        output = output.at[full*block:].set(jax.checkpoint(contract)(factors[full*block:]))
    return output
