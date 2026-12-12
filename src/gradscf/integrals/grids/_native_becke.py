"""Device Becke partition and the bounded JAX derivative of its exact formula."""

from functools import partial

import jax
import jax.numpy as jnp


def _becke_reference(points, centers, pair_inv, radii_adjust, volume, owners):
    """Apply the same switch and normalization with bounded pair workspace."""
    natoms = centers.shape[0]
    # Bound the block's pair workspace independently of total grid length.
    block_size = max(1, min(512, 2**18 // natoms**2))
    distance_floor = jnp.asarray(1.e-32, dtype=points.dtype)
    self_pair = jnp.eye(natoms, dtype=bool)

    @jax.checkpoint
    def partition(block):
        coords, radial, atom = block
        delta = coords[:, None, :] - centers
        distances = jnp.sqrt(jnp.maximum(jnp.sum(delta * delta, axis=-1), distance_floor))
        g = (distances[:, :, None] - distances[:, None, :]) * pair_inv
        g = g + radii_adjust * (1. - g * g)
        for _ in range(3):
            g = 0.5 * (3. - g * g) * g
        products = jnp.prod(jnp.where(self_pair, 1., 0.5 * (1. - g)), axis=-1)
        owned = jnp.take_along_axis(products, atom[:, None], axis=-1)[:, 0]
        return radial * owned / jnp.sum(products, axis=-1)

    full, tail = divmod(points.shape[0], block_size)
    if not full:
        return partition((points, volume, owners))
    main = full * block_size
    weights = jax.lax.map(partition, (
        points[:main].reshape(full, block_size, 3),
        volume[:main].reshape(full, block_size),
        owners[:main].reshape(full, block_size),
    )).reshape(main)
    if tail:
        weights = jnp.concatenate((weights, partition((points[main:], volume[main:], owners[main:]))))
    return weights


@jax.custom_jvp
def becke_weights(points, centers, pair_inv, radii_adjust, volume, owners):
    """Partition each supplied point onto its owning atom."""
    from .._native import register_becke_grid

    if centers.shape[0] == 1 or points.shape[0] == 0:
        return volume
    platforms = register_becke_grid() if points.dtype == jnp.float64 else ()
    if not platforms:
        return _becke_reference(points, centers, pair_inv, radii_adjust, volume, owners)
    shape = jax.ShapeDtypeStruct(volume.shape, volume.dtype)
    # CUDA lanes vary the first atom index while their partner index is shared.
    cuda_layouts = ((0, 1), (0, 1), (1, 0), (1, 0), (0,), (0,))
    targets = {
        platform: jax.ffi.ffi_call(
            f"gradscf_becke_grid_{platform}_v1", shape, vmap_method="sequential",
            input_layouts=cuda_layouts if platform == "cuda" else None,
        )
        for platform in platforms
    }
    return jax.lax.platform_dependent(
        points, centers, pair_inv, radii_adjust, volume, owners,
        default=_becke_reference, **targets,
    )


@becke_weights.defjvp
def _becke_weights_jvp(primals, tangents):
    value = becke_weights(*primals)
    if primals[1].shape[0] == 1 or primals[0].shape[0] == 0:
        return value, tangents[4]
    _, tangent = jax.jvp(_becke_reference, primals, tangents)
    return value, tangent
