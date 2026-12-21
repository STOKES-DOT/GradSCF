"""High-frequency tail and passivity of the molecular CD residue family.

With z = ω + iη and d = Δ − iη, each OV response has leading term
2 s d / z², with multiplicity s. Wc = (I − Π)⁻¹ Π has the same leading
coefficient as Π. It is complex at finite width even for real vertices.
"""
import jax
import jax.numpy as jnp

from ._rational import _squares


def leading(left, right, gap, eta, *, channels=None):
    """Return lim z² Wc for ordered real (target, auxiliary, G) vertices.

    The four-center representation already stores OV-projected vertices
    and absorbs the unrestricted spin factor into their normalization.
    """
    if channels is None:
        return jnp.einsum("ptg,t,ptg->pg", left, 4*(gap-1j*eta), right)

    p, q, g = left.shape
    inputs = tuple(x.transpose(0, 2, 1).reshape(p*g, q) for x in (left, right))
    result = jnp.zeros(p*g, dtype=jnp.result_type(left, right, eta, 1j))
    for energy, ov, spin in channels:
        no, nv = ov.shape[1:]
        if not no*nv or not p*q*g:
            continue
        occ, vir = energy if isinstance(energy, tuple) else (energy[:no], energy[no:])
        d = (vir[None, :]-occ[:, None]).ravel()-1j*eta
        vertex = ov.reshape(q, no*nv)

        def pair(sides):
            l, r = sides
            return (2*spin)*(d @ ((l @ vertex)*(r @ vertex)))

        # Bound the OV projection tile without ever forming an auxiliary Gram.
        batch = min(p*g, q, max(1, (1 << 19)//(no*nv)))
        result += jax.lax.map(jax.checkpoint(pair), inputs, batch_size=batch)
    return result.reshape(p, g)


def passive(value, w, atol=1.e-12):
    """Necessary sign check for a real quadratic form at ω ≥ 0 and η > 0.

    In this CD convention Im Π is negative semidefinite on that line.
    The test excludes opposite signs of Im Wc. It cannot certify global
    analyticity and does not apply to general off-diagonal matrix elements.
    """
    return (jnp.isfinite(value) & jnp.isfinite(w) & (w >= 0.)
            & (jnp.imag(value) <= atol))


def _denominator(z, scale):
    # Move the singularity away from both the imaginary axis and the
    # positive retarded contour. Refuse cancellation before taking a root.
    u, ok = _squares(jnp.asarray(z, dtype=jnp.result_type(z, 1j)))
    a, positive = _squares(jnp.asarray(scale, dtype=jnp.result_type(scale, 1.)))
    den = u+1j*a
    valid = (ok & positive & (scale > 0.)
             & (abs(den) > 64*jnp.finfo(den.dtype).eps*(abs(u)+a)))
    return jnp.where(valid, den, 1.), valid


def coordinate(z, scale):
    """Unsquared frequency for a rational fit in t = 1/(z² + i scale²)."""
    den, valid = _denominator(z, scale)
    return jnp.where(valid, 1/jnp.sqrt(den), jnp.nan)


def samples(grid, values, moment, scale):
    """Compactify infinity and append the exact value of Wc/t at t = 0."""
    den, valid = _denominator(grid, scale)
    nodes = jnp.append(jnp.where(valid, 1/jnp.sqrt(den), jnp.nan), 0.)
    return nodes, jnp.concatenate((values*den, jnp.asarray(moment)[..., None]), axis=-1)


def restore(z, scale, fit, moment, at_zero):
    """Recover Wc, anchoring the fitted tail even for inexact interpolation."""
    den, valid = _denominator(z, scale)
    return jnp.where(valid, (moment+(fit-at_zero))/den, jnp.nan)
