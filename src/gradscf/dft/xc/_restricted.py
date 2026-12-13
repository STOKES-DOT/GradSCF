"""Equal-spin local derivatives for closed-shell SCF and singlet response."""
from functools import lru_cache

import jax
import jax.numpy as jnp

from . import _jax_xc
from .evaluate import _local_recipe


@lru_cache(maxsize=64)
def restricted_kernels(spec, kind):
    """Energy/potential and fxc on total density fields, or None for spin-only recipes."""
    if kind != "GGA":
        return None
    recipe, _, _ = _local_recipe(spec, None, False)
    # Use the upstream spin-unpolarized evaluators only for components whose
    # thresholds and derivatives agree with projection of both spin channels.
    allowed = {"lda_x", "lda_c_vwn_rpa", "gga_x_b88", "gga_c_lyp"}
    if (not recipe.semilocal or
            any(t.name not in allowed or t.omega_mode != "none" for t in recipe.semilocal)):
        return None
    module, _ = _jax_xc.load_jax_xc()
    components = tuple((term.coefficient, getattr(module, term.name)(polarized=False))
                       for term in recipe.semilocal)

    def energy(x):
        # Each spin in point_energy has this offset before applying jax_xc.
        offset = 2 * _jax_xc._UNRESTRICTED_DERIVATIVE_FLOOR
        rho = x[0] + offset
        gradient = x[1:4].at[0].add(offset)
        origin = jnp.zeros(3, dtype=x.dtype)

        def density(r):
            return rho + jnp.dot(gradient, r)

        return rho * sum(c * _jax_xc._coerce_functional_value(fn(density, origin))
                         for c, fn in components)

    # Only the local derivative tensors cross a reverse-mode boundary. In
    # particular a transpose of d(fxc) stores 4^3 entries per grid point,
    # independent of the number of intermediates in the generated XC formula.
    # The local GGA has four inputs. Forward-over-forward avoids
    # differentiating the reverse tape again in third and fourth products.
    second = jax.jacfwd(jax.jacfwd(energy))
    third = jax.jit(jax.vmap(jax.jacfwd(second)))
    compute_second = jax.jit(jax.vmap(second))
    compute_first = jax.jit(jax.vmap(jax.value_and_grad(energy)))

    @jax.custom_jvp
    def kernel(fields):
        return compute_second(fields)

    @kernel.defjvp
    def kernel_jvp(primals, tangents):
        x, = primals
        dx, = tangents
        return kernel(x), jnp.einsum("gijk,gk->gij", third(x), dx)

    @jax.custom_jvp
    def potential(fields):
        return compute_first(fields)

    @potential.defjvp
    def potential_jvp(primals, tangents):
        x, = primals
        dx, = tangents
        e, v = potential(x)
        return (e, v), (jnp.sum(v * dx, axis=1), jnp.einsum("gij,gj->gi", kernel(x), dx))

    return potential, kernel
