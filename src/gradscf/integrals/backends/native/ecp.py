"""Device scalar ECP matrices for Cartesian and real spherical AOs through g."""
from functools import partial
from math import pi, prod, sqrt

import jax
import jax.numpy as jnp
import numpy as np

from ...basis.cartesian import cartesian_angular_tuples
from ...basis.representation import _spherical_shell_blocks, cartesian_to_spherical
from ...grids import _load_lebedev_table_np
from .autodiff.libintx_jk import _ao_rows


def _monomial(points, powers):
    # Integer powers with finite higher derivatives at zero.
    value = jnp.where(powers > 0, points, 1.)
    for i in range(1, 4):
        value *= jnp.where(powers > i, points, 1.)
    return value


def _local(rows, env, center, power, zeta):
    """Gaussian product moments, with exact polynomial Gauss-Hermite order."""
    prim = np.repeat(np.arange(len(rows)), rows[:, 3])
    off = np.arange(len(prim)) - np.repeat(np.cumsum(rows[:, 3])-rows[:, 3], rows[:, 3])
    coords = env[rows[prim, 0, None]+np.arange(3)] - center
    exp = env[rows[prim, 1]+off]
    coeff = env[rows[prim, 2]+off]
    angular = jnp.asarray(rows[prim, 4:7])
    x, w = np.polynomial.hermite.hermgauss(5 + (power-2)//2)

    def element(i, j):
        ai, aj = exp[i], exp[j]
        a, b = coords[i], coords[j]
        width = ai + aj + zeta
        p = (ai*a + aj*b)/width
        norm = jnp.exp(-ai*jnp.sum((a-p)**2)-aj*jnp.sum((b-p)**2)-zeta*jnp.sum(p*p))
        point = p + x[:, None]/jnp.sqrt(width)
        base = w[:, None]*_monomial(point-a, angular[i])*_monomial(point-b, angular[j])
        s = base.sum(0)
        value = jnp.prod(s)
        if power > 2:
            t = (base*point**2).sum(0)
            square = jnp.roll(s, 1)*jnp.roll(s, -1)
            value = t @ square
            if power == 6:
                value = ((base*point**4).sum(0) @ square
                         + 2*jnp.sum(s*jnp.roll(t, 1)*jnp.roll(t, -1)))
        return coeff[i]*coeff[j]*norm*value/width**1.5

    count = len(prim)*(len(prim)+1)//2
    tile = min(count, 1024)
    ids = jnp.asarray(prim)

    def step(k, out):
        index = k*tile + jnp.arange(tile)
        slot = jnp.minimum(index, count-1)
        i = ((jnp.sqrt(8.*slot+1)-1)*.5).astype(slot.dtype)
        j = slot-i*(i+1)//2
        v = jax.vmap(element)(i, j)*jnp.where(i == j, .5, 1.)
        return out.at[ids[i], ids[j]].add(jnp.where(index<count, v, 0.))

    lower = jax.lax.fori_loop(0, (count+tile-1)//tile, jax.checkpoint(step),
                              jnp.zeros((len(rows), len(rows)), env.dtype))
    return lower+lower.T


def _radial(alpha, distance2, r, n):
    """exp(-a*(d²+r²)) i_k(2ard)/(2ard)^k, regular at the origin."""
    t2 = (2*alpha*r)**2 * distance2
    small = t2 < 144.
    x = jnp.where(small, t2, 0.)
    # Seed i_n and i_{n+1} with their positive 0F1 series, then descend.
    orders = np.arange(n, n+2)
    scale = np.array([1./prod(range(1, 2*k+2, 2)) for k in orders])
    series = jnp.ones((*t2.shape, 2))
    for j in range(32, 0, -1):
        series = 1.+x[..., None]*series/(2*j*(2*orders+2*j+1))
    low = list(jnp.moveaxis(scale*series*jnp.exp(-alpha*(distance2+r*r))[..., None], -1, 0))
    for k in range(n, 0, -1):
        low.insert(0, (2*k+1)*low[0]+x*low[1])

    t = jnp.sqrt(jnp.where(small, 1., t2))
    plus = jnp.exp(-alpha*(jnp.sqrt(jnp.where(small, 1., distance2))-r)**2)
    minus = plus*jnp.exp(-2*t)
    first = (plus-minus)/(2*t)
    high = [first, (.5*(plus+minus)-first)/(t*t)]
    for k in range(1, n):
        high.append((high[k-1]-(2*k+1)*high[k])/(t*t))
    return jnp.where(small[..., None], jnp.stack(low[:n+1], -1), jnp.stack(high[:n+1], -1))


def _quadrature(channels, steps=512):
    """Nested radial grids using the Gauss-Chebyshev map of nr_ecp.c."""
    i = np.arange(steps)
    angle = pi*i/steps
    sin4 = np.sin(angle)**4
    xi = 1-2*i/steps + (1+2*np.sin(angle)**2/3)*np.sin(2*angle)/pi
    r = 1-np.log2(1+xi)
    dr = 16*sin4/(3*steps*np.log(2.)*(1+xi))
    # 110-point Lebedev is exact through degree 17. Angular integrands
    # after projection have degree at most 2*(lAO+lECP) <= 16.
    table = _load_lebedev_table_np(110)
    xyz = table[:, :3]
    harmonics, radial = [], []
    for l, terms in channels.items():
        polys = np.prod(xyz[:, None]**np.asarray(cartesian_angular_tuples(l)), axis=-1)
        y = polys @ _spherical_shell_blocks()[l]
        if l < 2:
            y *= sqrt((2*l+1)/(4*pi))
        harmonics.append(4*pi*table[:, 3, None]*y)
        potential = sum(c*r**power*np.exp(-a*r*r) for power,a,c in terms)
        radial.extend([dr*potential]*(2*l+1))
    return xyz, np.concatenate(harmonics, axis=1), r, np.stack(radial, axis=1)


def _resolved(r, channels, radius, a, c, angular):
    """Guard against a narrow displaced Gaussian missed by both grids."""
    terms = [(p, z, (2*l+1)*abs(w)) for l, ts in channels.items() for p, z, w in ts]
    power, zeta, weight = np.asarray(terms).T
    d, alpha = radius[:, None, None], a[..., None]
    width = alpha + zeta
    peak = d*alpha/width
    # r[0] is a zero-weight padding point.
    r = jnp.asarray(r)
    i = jnp.searchsorted(r, peak).clip(2, len(r)-1)
    gap = jnp.minimum(abs(peak-r[i-1]), abs(peak-r[i]))
    unresolved = width*gap**2 > 1.

    # Bound |x|^l exp(-a|x|²) by its half-Gaussian envelope. After
    # completing the square with the potential, integrate the envelope
    # against r^(p-2). The projector kernel is bounded by (2l+1)/(4*pi).
    l = angular[:, None]
    envelope = abs(c)*(np.maximum(1, l)/(np.e*a))**(.5*l)
    beta = .5*alpha + zeta
    center = .5*alpha*d/beta
    volume = (pi/beta)**1.5 * jnp.exp(-center*d*zeta)
    # Negative moments are maximal at the origin. For p >= 2, Minkowski
    # bounds moments through degree four by (center + 2/sqrt(beta))^(p-2).
    moment = jnp.where(power == 0, 2*beta,
             jnp.where(power == 1, 2*jnp.sqrt(beta/pi),
                       (center + 2/jnp.sqrt(beta))**np.maximum(0, power-2)))
    bound = envelope[..., None]*weight*volume*moment
    missing = jnp.sum(jnp.where(unresolved, bound, 0.), axis=(1, 2))
    return jnp.max(missing)*jnp.max(jnp.sum(envelope, axis=1)) < 1.e-14


def _nonlocal(rows, env, center, channels):
    """Exact angular projections, with a nested radial convergence check."""
    xyz, harmonics, r, radial = _quadrature(channels)
    # One radial expansion per contraction, shared by its angular components.
    slots, first, owner = np.unique(rows[:, :4], axis=0, return_index=True, return_inverse=True)
    owner = owner.ravel()
    delta = env[slots[:, 0, None]+np.arange(3)]-center
    d2 = jnp.sum(delta**2, axis=1)
    idx = np.arange(max(slots[:, 3]))
    mask = idx < slots[:, 3, None]
    offset = np.where(mask, idx, 0)
    a = env[slots[:, 1, None]+offset]
    c = env[slots[:, 2, None]+offset]*mask
    # The Legendre expansion of the displaced Gaussian terminates *under*
    # the angular integral by orthogonality to higher-degree harmonics.
    n = int(rows[:, 4:7].sum(1).max()) + max(channels)
    dot = delta @ xyz.T
    solid = [jnp.ones_like(dot), dot]
    for k in range(1, n):
        solid.append(((2*k+1)*dot*solid[k]-k*d2[:, None]*solid[k-1])/(k+1))
    solid = jnp.stack(solid[:n+1], -1)*(2*np.arange(n+1)+1)
    powers = jnp.asarray(rows[:, 4:7])
    tile = 16

    def step(total, data):
        radius, weight = data
        rr = radius[:, None, None]
        bessel = _radial(a, d2[:, None], rr, n)
        scales = [jnp.ones_like(a*rr)]
        for _ in range(n):
            scales.append(scales[-1]*(2*a*rr))
        factors = jnp.sum(c[..., None]*jnp.stack(scales, -1)*bessel, axis=2)
        exponential = jnp.einsum("rsk,sak->rsa", factors, solid)
        relative = rr[..., None]*xyz - delta[owner, None, :]
        poly = _monomial(relative, powers[:, None]).prod(-1)
        projection = (poly*exponential[:, owner]) @ harmonics
        values = projection.transpose(0, 2, 1).reshape(-1, len(rows))
        weighted = projection.transpose(0, 2, 1)*weight[..., None]
        full = weighted.reshape(values.shape).T @ values
        diff = (weighted*(1-2*(jnp.arange(tile)%2==0))[:, None, None]).reshape(values.shape).T @ values
        return (total[0]+full, total[1]+diff), None

    seed = jnp.zeros((len(rows), len(rows)), env.dtype)
    (value, error), _ = jax.lax.scan(jax.checkpoint(step), (seed, seed),
        (r.reshape(-1,tile), radial.reshape(-1,tile,radial.shape[1])))
    valid = jnp.all(jnp.abs(error) <= 1.e-10 + 1.e-11*jnp.abs(value))
    valid &= _resolved(r, channels, jnp.sqrt(d2), a, c, rows[first, 4:7].sum(1))
    return value*jnp.where(valid, 1., jnp.nan)


@partial(jax.jit, static_argnums=(0, 1))
def _compute(top, ecps, env):
    from ...plan import make_plan
    plan = make_plan(top)
    rows = _ao_rows(plan.atm, plan.bas, True)[0]
    angular = rows[:, 4:7].sum(1)
    scale = np.where(angular == 0, sqrt(1/(4*pi)), np.where(angular == 1, sqrt(3/(4*pi)), 1.))
    value = jnp.zeros((len(rows), len(rows)), env.dtype)
    for terms, atoms in ecps:
        channels, local = {}, []
        for l, power, a, c in terms:
            if l == -1:
                if power not in (2, 4, 6):
                    raise NotImplementedError("Device local ECP supports radial powers 2, 4 and 6")
                local.append((power, a, c))
            else:
                channels.setdefault(l, []).append((power,a,c))

        origins = env[20+3*np.asarray(atoms)[:, None]+np.arange(3)]

        def site(i, matrix):
            for power, zeta, coeff in local:
                matrix += coeff*_local(rows, env, origins[i], power, zeta)
            if channels:
                matrix += _nonlocal(rows, env, origins[i], channels)
            return matrix

        value = jax.lax.fori_loop(0, len(atoms), jax.checkpoint(site), value)
    value = value*scale[:, None]*scale
    if not top.cart and max(top.angular_momenta)>1:
        transform = cartesian_to_spherical(top)
        value = transform.T @ value @ transform
    return value


def device_ecp(plan, parameters, ecps):
    if max(plan.topology.angular_momenta)>4:
        raise NotImplementedError("Device ECP supports s–g orbital shells")
    groups = {}
    for i, ecp in enumerate(ecps):
        if ecp is not None:
            terms = tuple(tuple(t) for t in ecp.terms if t[3])
            if terms:
                groups.setdefault(terms, []).append(i)
    sites = tuple((terms, tuple(atoms)) for terms, atoms in groups.items())
    return _compute(plan.topology, sites, plan.pack(parameters)[2])
