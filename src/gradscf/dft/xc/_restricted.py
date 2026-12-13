"""Equal-spin local derivatives for closed-shell SCF and singlet response."""
from functools import lru_cache
from importlib import import_module
from inspect import getclosurevars, isfunction

import jax
import jax.numpy as jnp

from . import _jax_xc
from .evaluate import _local_recipe


def _b88(p, rho, sigma):
    """Becke 1988 exchange in the unpolarized limit (doi:10.1103/PhysRevA.38.3098)."""
    beta, gamma = p.params.beta, p.params.gamma
    root = jnp.cbrt(rho)
    q = 2**(2/3) * sigma / (rho * root)**2
    # sqrt(q)*asinh(sqrt(q)) is analytic at zero, unlike its two factors.
    # Mask both arguments before AD, including the large-q density tail.
    # The first omitted term is O(q^6). The q^2 correction to exchange
    # must survive even at g=0 to preserve the fourth Cartesian derivative.
    small = q < 1.e-5
    z = jnp.where(small, q, 0.)
    series = z * (1 + z * (-1/6 + z * (3/40 + z * (-5/112 + z * (35/1152)))))
    x = jnp.sqrt(jnp.where(small, 1., q))
    denom = 1 + gamma * beta * jnp.where(small, series, x * jnp.arcsinh(x))
    eps = -root * (.75 * (3 / jnp.pi)**(1/3) + 2**(-1/3) * beta * q / denom)
    return jnp.where(rho / 2 <= p.dens_threshold, 0., eps)


def _component(factory, name):
    """Use the installed evaluator's parameters and direct invariant inputs."""
    fn = factory(polarized=False)
    # The upstream factory binds the configured Libxc parameters as p.
    # Unknown layouts retain the caller's two-spin projection.
    p = getclosurevars(fn).nonlocals.get("p") if isfunction(fn) else None
    if getattr(p, "maple_name", None) != name or getattr(p, "nspin", None) != 1:
        return None
    if not hasattr(p, "dens_threshold"):
        return None
    if name == "gga_x_b88":
        if not all(hasattr(getattr(p, "params", None), k) for k in ("beta", "gamma")):
            return None
        evaluate = _b88
    else:
        module = getattr(import_module("jax_xc.impl"), name, None)
        evaluate = getattr(module, "unpol", None)
        if evaluate is None:
            return None

    def epsilon(rho, sigma):
        active = rho >= p.dens_threshold
        return jnp.where(active, evaluate(p, jnp.where(active, rho, 1.), sigma), 0.)

    return epsilon


def _variables(x):
    # Each spin in point_energy has this offset before applying jax_xc.
    offset = 2 * _jax_xc._UNRESTRICTED_DERIVATIVE_FLOOR
    g = x[1:4].at[0].add(offset)
    return jnp.stack((x[0] + offset, jnp.dot(g, g))), g


@lru_cache(maxsize=64)
def restricted_kernels(spec, kind):
    """Energy/potential and fxc on total density fields, or None for spin-only recipes."""
    if kind != "GGA":
        return None
    recipe, _, _ = _local_recipe(spec, None, False)
    allowed = {"lda_x", "lda_c_vwn_rpa", "gga_x_b88", "gga_c_lyp"}
    if (not recipe.semilocal or
            any(t.name not in allowed or t.omega_mode != "none" for t in recipe.semilocal)):
        return None
    module, _ = _jax_xc.load_jax_xc()
    components = tuple((t.coefficient, _component(getattr(module, t.name), t.name))
                       for t in recipe.semilocal)
    if any(fn is None for _, fn in components):
        return None

    def energy(u):
        rho, sigma = u
        return rho * sum(c * fn(rho, sigma) for c, fn in components)

    first = jax.jacfwd(energy)
    second = jax.jacfwd(first)
    third = jax.jacfwd(second)

    @jax.custom_jvp
    def derivatives(u):
        return first(u), second(u)

    @derivatives.defjvp
    def derivatives_jvp(primals, tangents):
        u, = primals
        du, = tangents
        v, h = derivatives(u)
        # Transposition saves 2^3 entries per point, down from 4^3.
        return (v, h), (h @ du, third(u) @ du)

    def project(x):
        u, g = _variables(x)
        v, h = derivatives(u)
        # J^T H J + (df/dsigma) Hessian(sigma), sigma = g.g.
        cross = 2 * h[0, 1] * g
        gg = 4 * h[1, 1] * jnp.outer(g, g) + 2 * v[1] * jnp.eye(3, dtype=x.dtype)
        return jnp.block([[h[:1, :1], cross[None, :]], [cross[:, None], gg]])

    kernel = jax.jit(jax.vmap(project))
    compute_first = jax.jit(jax.vmap(jax.value_and_grad(lambda x: energy(_variables(x)[0]))))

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
