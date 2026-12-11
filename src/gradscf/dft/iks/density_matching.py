"""Grid-density objective in a fixed real local-potential representation.

This is squared-density inversion, not the Wu-Yang potential functional or
RI/DF integral approximation. AD supplies both the state response and its HVP.
"""
import jax
import jax.numpy as jnp

from gradscf._memory import workspace_bytes


def grid_density_loss(grid, orthogonalizer, target, *, rank, max_memory, resident_bytes,
                      weight_exponents=(0.,)):
    """Prepare weighted objectives and unweighted spin errors on one AO grid."""
    n, g = grid.nao, grid.ngrids
    width = min(512, g)
    if not g:
        raise ValueError('Density matching requires a nonempty quadrature')
    size = orthogonalizer.dtype.itemsize
    nspin = target.shape[0]
    estimate = (4*g*n+12*rank*width*n+16*rank*n*n+8*rank*rank
                + 4*len(weight_exponents)*nspin*(g+width))*size
    workspace_bytes(max_memory, resident_bytes=resident_bytes+estimate)
    ao = grid.map(lambda a, da, lap, coords, weights:a, deriv=0)@orthogonalizer
    weights = grid.weights
    if not bool(jnp.all(jnp.isfinite(weights)) & jnp.all(weights >= 0) & (jnp.sum(weights) > 0)):
        raise ValueError('Density matching requires a finite positive quadrature')
    rho = jnp.einsum('gi,cij,gj->cg', ao, target, ao)
    norm2 = jnp.sum(weights[None,:]*rho**2)
    if not bool(jnp.isfinite(norm2) & (norm2 > 0)):
        raise ValueError('Target density must have a finite positive norm')
    padding = (-g)%width
    blocks = jnp.pad(ao, ((0,padding),(0,0))).reshape(-1,width,n)
    wblocks = jnp.pad(weights, (0,padding)).reshape(-1,1,width)
    target_blocks = jnp.pad(rho, ((0,0),(0,padding))).reshape(rho.shape[0],-1,width).swapaxes(0,1)
    # At weight 0 this is the ordinary grid quadrature. Later weights give
    # lower-density regions more influence, without modifying the target.
    exponents = jnp.asarray(weight_exponents, dtype=ao.dtype)
    weighted_blocks = wblocks[None] / (
        jnp.maximum(target_blocks[None], 0.)+1e-6)**exponents[:,None,None,None]
    weighted_norms = jnp.sum(weighted_blocks*target_blocks[None]**2, axis=(1,2,3))
    if not bool(jnp.all(jnp.isfinite(weighted_norms) & (weighted_norms > 0))):
        raise ValueError('Density weights must give a finite positive target norm')

    def spin_error_squared(states, quadrature):
        def add(total, inputs):
            a,w,reference = inputs
            difference = jnp.einsum('gi,cij,gj->cg',a,states,a)-reference
            return total+jnp.sum(w*difference**2, axis=-1), None
        return jax.lax.scan(jax.checkpoint(add), jnp.zeros(nspin, ao.dtype),
                            (blocks,quadrature,target_blocks))[0]

    def measure(states, stage):
        return .5*jnp.sum(spin_error_squared(states, weighted_blocks[stage]))/weighted_norms[stage]

    def diagnostics(states):
        return spin_error_squared(states, wblocks), norm2

    return measure, diagnostics
