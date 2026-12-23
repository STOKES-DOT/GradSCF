"""FP64 device-resident Gaussian moments for molecular SCF and standalone Rinv.

The static metadata uses libcint AO order. All live exponents, normalized
contractions, nuclear positions and floating centers remain JAX operands.
"""
from functools import lru_cache, partial
from math import pi, sqrt

import jax
import jax.numpy as jnp
import numpy as np

from ...basis.representation import cartesian_to_spherical
from .autodiff.libintx_jk import _ao_rows


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _boys(degree, t):
    """Boys orders 0..degree, with the analytic limit at coincident centers."""
    # Start at F0 in the upper tail, otherwise descend from the highest
    # order using the positive Kummer series. Avoid one gammainc per order.
    small = t < max(4., degree)
    u = jnp.where(small, 1., t)
    x = jnp.where(small, t, 0.)
    exp = jnp.exp(-t)
    high = [.5*sqrt(pi) * jax.lax.erf(jnp.sqrt(u)) / jnp.sqrt(u)]
    for n in range(degree):
        high.append(((2*n+1)*high[-1] - exp) / (2*u))
    series = 1.
    for n in range(48, 0, -1):
        series = 1. + x * (1./(degree+n+.5)) * series
    low = [exp*series / (2*degree+1)]
    for n in range(degree, 0, -1):
        low.append((exp + 2*x*low[-1]) / (2*n-1))
    return jnp.where(small, jnp.stack(low[::-1]), jnp.stack(high))


@_boys.defjvp
def _boys_jvp(degree, primals, tangents):
    values = _boys(degree + 1, primals[0])
    return values[:-1], -values[1:] * tangents[0]


@lru_cache(maxsize=9)
def _indices(degree):
    """Lower multi-indices for the Hermite Coulomb recurrence."""
    xyz = [(i, j, n-i-j) for n in range(degree + 1)
           for i in range(n + 1) for j in range(n-i + 1)]
    addr = {key: i for i, key in enumerate(xyz)}
    steps = []
    for powers in xyz[1:]:
        axis = next(d for d, v in enumerate(powers) if v)
        prev = list(powers)
        prev[axis] -= 1
        first = addr[tuple(prev)]
        prev[axis] -= 1
        steps.append((axis, first, powers[axis] - 1, addr.get(tuple(prev), 0)))
    return np.array(xyz, np.int32).T, np.array(steps, np.int32).reshape(-1, 4).T


def _attraction(p, center, e, nuclei, charges, zeta=None):
    if zeta is None and not len(charges):
        return jnp.zeros_like(p)
    degree = e.shape[-1] - 1
    (i, j, k), (axis, first, power, second) = _indices(degree)
    weights = e[0, i] * e[1, j] * e[2, k]

    # Fixed finite Gaussian charge. ENV[7] == 0 denotes point Coulomb.
    # Only the Coulomb recurrence uses the reduced exponent. The AO
    # Hermite expansion and its 2*pi/p factor use the original p.
    rho = p
    if zeta is not None:
        ratio = jnp.where(zeta == 0., 1., zeta / (zeta + p))
        rho = p * ratio

    def atom(coordinate):
        delta = center - coordinate
        f = _boys(degree, rho * jnp.dot(delta, delta))
        r = jnp.zeros_like(weights)
        for m in range(degree, -1, -1):
            size = (degree-m+1)*(degree-m+2)*(degree-m+3)//6 - 1
            other = delta[axis[:size]]*r[first[:size]] + power[:size]*r[second[:size]]
            r = jnp.concatenate((jnp.reshape((-2*rho)**m * f[m], (1,)), other))
        return jnp.dot(r, weights)

    if zeta is not None:
        return 2*pi/p * jnp.sqrt(ratio) * atom(nuclei)

    # Batch nuclei as well as primitive pairs. A single atom per GPU
    # launch dominates even medium-sized molecules. Bound the Cartesian
    # moment arrays by shrinking the nuclear block for high angular momenta.
    width = min(len(charges), max(1, 1024 // len(i)))
    batches = (len(charges)+width-1)//width
    if batches == 1:
        return -2*pi/p * jnp.dot(charges, jax.vmap(atom)(nuclei))

    def block(index, total):
        start = jnp.minimum(index*width, len(charges)-width)
        c = jax.lax.dynamic_slice_in_dim(nuclei, start, width)
        z = jax.lax.dynamic_slice_in_dim(charges, start, width)
        z = jnp.where(jnp.arange(width)+start < index*width, 0., z)
        return total + jnp.dot(z, jax.vmap(atom)(c))

    return -2*pi/p * jax.lax.fori_loop(0, batches, jax.checkpoint(block), 0.)


def _pair(limit, alpha, beta, a, b, la, lb, nuclei, charges, origin, zeta, overlap_only):
    p = alpha + beta
    center = a + beta/p * (b-a)
    inv = .5 / p
    width = 2*limit + 1
    orders = jnp.arange(1, width)

    # Raising one power on an AO updates all three 1D Hermite expansions.
    def raise_power(e, shift):
        zero = jnp.zeros_like(e[:, :1])
        return (shift[:, None]*e + inv*jnp.concatenate((zero, e[:, :-1]), axis=1)
                + jnp.concatenate((orders*e[:, 1:], zero), axis=1))

    e = jnp.zeros((3, width), dtype=p.dtype).at[:, 0].set(1.)
    for i in range(limit):
        e = jnp.where((la > i)[:, None], raise_power(e, center-a), e)
    lowered = jnp.zeros_like(center)
    for i in range(limit):
        lowered = jnp.where(lb == i+2, e[:, 0], lowered)
        e = jnp.where((lb > i)[:, None], raise_power(e, center-b), e)
    gaussian = jnp.exp(-alpha*beta/p * jnp.dot(a-b, a-b))
    if zeta is not None:
        rinv = _attraction(p, center, e, origin, charges, zeta)
        return (gaussian * rinv)[None]
    base = e[:, 0]
    volume = (pi/p)**1.5
    overlap = volume * jnp.prod(base)
    if overlap_only:
        return (gaussian * overlap)[None]
    # E0 for b raised by two. The two extra coefficients beyond degree
    # 2*limit are never needed for the kinetic or dipole integral.
    e1 = e[:, 1] if limit else jnp.zeros_like(base)
    e2 = e[:, 2] if limit else jnp.zeros_like(base)
    upper = ((center-b)**2 + inv)*base + 2*(center-b)*e1 + 2*e2
    area = jnp.roll(base, 1) * jnp.roll(base, -1)
    kinetic = (beta*(2*lb.sum()+3)*overlap
               - volume*jnp.dot(2*beta**2*upper + .5*lb*(lb-1)*lowered, area))
    nuclear = _attraction(p, center, e, nuclei, charges)
    values = jnp.stack((overlap, kinetic, nuclear))
    if origin is not None:
        dipole = (center-origin)*overlap + volume*e1*area
        values = jnp.concatenate((values, dipole))
    return values * gaussian


@lru_cache(maxsize=32)
def _program(top, include_dipole, *, cross=False):
    from ...plan import make_plan

    plan = make_plan(top)
    limit = max(top.angular_momenta)
    if limit > 4:
        raise NotImplementedError("Device one-electron integrals support s through g")
    rows, _, _ = _ao_rows(plan.atm, plan.bas, True)
    # Only O(nprimitive) static data. Decode triangular pair indices per
    # tile to bound all moment tables independently of the molecule size.
    primitive = np.repeat(np.arange(len(rows), dtype=np.int32), rows[:, 3])
    offset = np.arange(len(primitive)) - np.repeat(np.cumsum(rows[:, 3])-rows[:, 3], rows[:, 3])
    exponent = (rows[primitive, 1] + offset).astype(np.int32)
    coefficient = (rows[primitive, 2] + offset).astype(np.int32)
    powers = rows[:, 4:7]
    angular = powers.sum(axis=1)
    scale = np.where(angular == 0, sqrt(1/(4*pi)), np.where(angular == 1, sqrt(3/(4*pi)), 1.))
    count = len(primitive)**2 if cross else len(primitive)*(len(primitive)+1)//2
    tile = min(count, 1024)

    @jax.jit
    def compute(env, nuclei, origin, zeta=None, *, frames=None):
        if cross:
            left, right = (centers[rows[:, 7]] for centers in frames)
        else:
            left = right = env[rows[:, 0, None] + np.arange(3)]
        prim = jnp.asarray(primitive)
        alpha = env[exponent]
        weight = env[coefficient] * jnp.asarray(scale)[prim]
        charges = jnp.asarray(top.nuclear_charges, dtype=env.dtype)
        xyz = jnp.asarray(powers)

        def reduce_tile(index, result):
            t = index*tile + jnp.arange(tile)
            row = jnp.minimum(t, count-1)
            if cross:
                # Independent bra and ket frames need every ordered pair.
                i, j = divmod(row, len(primitive))
            else:
                i = jnp.floor((jnp.sqrt(8.*row+1.)-1.)*.5).astype(row.dtype)
                j = row - i*(i+1)//2
            a, b = prim[i], prim[j]
            pair = partial(_pair, limit, nuclei=nuclei, charges=charges, origin=origin,
                           zeta=zeta, overlap_only=cross)
            block = jax.vmap(pair)(alpha[i], alpha[j], left[a], right[b], xyz[a], xyz[b])
            factor = weight[i]*weight[j]
            if not cross:
                factor *= jnp.where(i == j, .5, 1.)
            block = jnp.where((t < count)[:, None], block*factor[:, None], 0.)
            return result.at[:, a, b].add(block.T)

        outputs = 1 if cross or zeta is not None else 6 if include_dipole else 3
        shape = (outputs, len(rows), len(rows))
        # Retain neither per-pair moments nor a pair-by-nucleus tape in VJP.
        lower = jax.lax.fori_loop(0, (count+tile-1)//tile, jax.checkpoint(reduce_tile),
                                  jnp.zeros(shape, env.dtype))
        matrices = lower if cross else lower + lower.transpose(0, 2, 1)
        if not top.cart and limit > 1:
            transform = cartesian_to_spherical(top)
            matrices = transform.T @ matrices @ transform
        if cross or zeta is not None:
            return matrices[0]
        return matrices[0], matrices[1], matrices[2], matrices[3:] if include_dipole else None

    return compute


def cross_overlap(plan, parameters, left, right):
    """Ordered AO overlap for two sets of shell centers in the same basis."""
    env = plan.pack(parameters)[2]
    return _program(plan.topology, False, cross=True)(env, None, None, frames=(left, right))


def rinv(plan, parameters, origin, width, *, weighted=None):
    """Positive Rinv. Internal width 0 denotes point Coulomb."""
    env = (plan.pack(parameters) if weighted is None else plan._pack(parameters, weighted))[2]
    return _program(plan.topology, False)(env, None, origin, width)


def one_electron(plan, parameters, *, include_dipole, origin=None, _env=None):
    """Return S, T, point-nuclear attraction and optional dipole in the given frame."""
    if include_dipole and origin is None:
        origin = plan._dipole_origin(parameters)
    elif origin is not None and (not include_dipole or origin.shape != (3,)):
        raise ValueError("A three-vector origin requires include_dipole=True")
    env = plan.pack(parameters)[2] if _env is None else _env
    return _program(plan.topology, include_dipole)(env, parameters.nuclear_coords, origin)
