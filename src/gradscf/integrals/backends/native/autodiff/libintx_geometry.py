"""Optional LibintX Boys / GradSCF CUDA contraction of direct ERI derivatives."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from ...._native import register_integrals
from ....basis.cartesian import cartesian_angular_tuples
from ....basis.representation import cartesian_to_spherical


def _ao_metadata(atoms, basis):
    """One row per Cartesian component in the packed libcint environment."""
    rows = []
    for atom, angular, nprim, nctr, _, exponent, coefficient, _ in basis:
        for col in range(nctr):
            for powers in cartesian_angular_tuples(int(angular)):
                rows.append((atoms[atom, 1], exponent, coefficient + col*nprim, nprim, *powers))
    return np.asarray(rows, dtype=np.int32)


def cuda_geometry_rule(atoms, basis, cart, cutoff, with_j, with_k):
    """Lower first and second derivatives for unscreened Coulomb, with the original fallback.

    Spherical input densities and cotangents use T D T^T. The geometry VJP
    therefore needs no output transformation. The JVP uses T^T J' T and
    T^T K' T. Only the packed AO metadata are static.
    """
    max_l = int(np.max(basis[:, 1], initial=0))
    nops = int(with_j) + int(with_k)

    def lower(transpose, via_host, env, density, reference, *vectors):
        def host():
            return via_host(env, density, reference, *vectors)

        if (cutoff or max_l > 4 or not density.size or
                not hasattr(register_integrals(), "GradSCFLibintXJKGeometryCUDA")):
            return host()

        def device():
            vector = vectors[-1]
            tangent = vectors[0] if len(vectors) == 2 else jnp.zeros(0, dtype=env.dtype)
            rows = _ao_metadata(atoms, basis)
            # Keep similar contractions together so neighboring lanes see
            # similar primitive counts. The same permutation applies to every
            # AO index, including nonsymmetric exchange densities.
            order = np.lexsort((rows[:, 5], rows[:, 4], rows[:, 4:].sum(1), rows[:, 3]))
            meta = jnp.asarray(rows[order])
            transform = None
            if not cart and max_l > 1:
                topology = SimpleNamespace(angular_momenta=basis[:, 1],
                                           contraction_counts=basis[:, 3])
                transform = cartesian_to_spherical(topology)[order]

            def embed(matrix):
                if transform is not None:
                    return transform @ matrix @ transform.T
                return matrix[..., order[:, None], order]

            dm = embed(density)
            if transpose:
                weights = vector if vector.ndim == 5 else vector[None]
                payload = embed(weights)
                shape = (weights.shape[0], env.size)
            else:
                payload = vector
                shape = (nops, *dm.shape)
            op = jax.ffi.ffi_call("gradscf_libintx_jk_geometry_cuda_v1",
                jax.ShapeDtypeStruct(shape, jnp.float64), vmap_method="sequential")
            output = op(meta, env, dm, tangent, payload, with_j=np.int32(with_j),
                        with_k=np.int32(with_k), transpose=np.int32(transpose),
                        max_l=np.int32(max_l))
            if transpose:
                return output if vector.ndim == 5 else output[0]
            if transform is not None:
                return transform.T @ output @ transform
            inverse = np.argsort(order)
            return output[..., inverse[:, None], inverse]

        # PTR_RANGE_OMEGA is a dynamic ENV slot, even for a static plan.
        return jax.lax.cond(env[8] == 0., device, host)

    return lower
