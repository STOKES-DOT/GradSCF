"""Finite-step electronic overlap matrices, with old states on the rows."""
import jax
import jax.numpy as jnp

from ...tools.nac import orbital_transport


def _singles(m, n, occ, vir, left, right):
    """Single-spin reference, bra only, ket only and both singles overlaps.

    Take a directional change of occupied ket columns by right virtual
    amplitudes. Multilinearity of the determinant gives exactly the sum of
    single replacements, even at finite separation of the two geometries.
    The reference occupied block includes frozen spectator orbitals.
    """
    no, nv = len(occ), len(vir)
    if n == 0:
        return (jnp.ones((), m.dtype), jnp.zeros(left.shape[1], m.dtype),
                jnp.zeros(right.shape[1], m.dtype), jnp.zeros((left.shape[1], right.shape[1]), m.dtype))
    i, a = jnp.asarray(occ, dtype=int), jnp.asarray(vir, dtype=int)
    x = left.reshape(no, nv, left.shape[1])
    y = right.reshape(no, nv, right.shape[1])

    def bra(columns):
        det, cof = jax.value_and_grad(jnp.linalg.det)(columns[:n])
        replaced = cof[i] @ columns[a].T
        return det, jnp.einsum("ial,ia->l", x, replaced)

    def ket(amplitude):
        return jnp.zeros_like(m[:, :n]).at[:, i].set(m[:, a] @ amplitude.T)

    def evaluate(cols):
        (value, one), push = jax.linearize(bra, cols)
        other, both = jax.vmap(lambda z: push(ket(z)), in_axes=2, out_axes=-1)(y)
        return value, one, other, both

    cols = m[:, :n]
    if n <= 3:
        # Small JAX determinants are polynomial even at singular inputs.
        return evaluate(cols)

    def singular(columns):
        # The LU-based determinant Hessian can fail at singular minors.
        # Every single-spin minor is affine in each rank-one update. Lift
        # the two weakest directions independently and average both signs.
        u, s, vt = jnp.linalg.svd(jax.lax.stop_gradient(columns[:n]), full_matrices=False)
        def lifted(signs):
            delta = (u[:, -2:] * (1. + s[-2:]) * signs) @ vt[-2:]
            return evaluate(columns.at[:n].add(delta))
        signs = jnp.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], dtype=m.dtype)
        samples = jax.lax.map(lifted, signs)
        # Removing one row and column cannot repair a third missing rank.
        return jax.tree.map(lambda t: jnp.where(s[-3] == 0., 0., t.mean(0)), samples)

    return jax.lax.cond(abs(jnp.linalg.det(cols[:n])) < 1.e-8, singular, evaluate, cols)


def excitation_overlap(mo_overlap, left, right, *, nocc, full=False, occupied=None,
                       virtual=None, singlet=True, ground=False):
    """Signed overlap between columns of real unit-metric states.

    For TDA use normalized spin-adapted singles or alpha then beta singles
    for tuple nocc. With ground=True prepend a reference coefficient row
    to each array. In full RPA the two row blocks contain X and Y. The
    finite-step mode overlap contracts electron/hole transports with metric
    signs (+,-). It gives the local mode connection to first order only.
    """
    m, x, y = map(jnp.asarray, (mo_overlap, left, right))
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or not x.shape[1] or not y.shape[1]:
        raise ValueError("Expected two arrays of state columns in the same transition space")
    if not isinstance(ground, bool) or not isinstance(full, bool):
        raise TypeError("ground and full must be static booleans")
    if any(jnp.iscomplexobj(t) for t in (m, x, y)):
        raise ValueError("Electronic tracking requires real data")
    m = m.astype(jnp.result_type(m, x, y, 1.))
    move = orbital_transport(m, nocc=nocc, occupied=occupied, virtual=virtual, singlet=singlet)
    if full:
        if ground:
            raise ValueError("RPA mode overlap does not include the ground state")
        xl, yl = jnp.split(x, 2)
        xr, yr = jnp.split(y, 2)
        return xl.T @ move(xr)[0] - yl.T @ move(yr)[0]

    spin = isinstance(nocc, tuple)
    start = int(ground)
    parts = []
    for s, count in enumerate(nocc if spin else (nocc,)):
        occ = range(count) if occupied is None else (occupied[s] if spin else occupied)
        vir = range(count, m.shape[-1]) if virtual is None else (virtual[s] if spin else virtual)
        stop = start + len(occ)*len(vir)
        if stop > x.shape[0]:
            raise ValueError("Amplitudes do not match the orbital window")
        parts.append(_singles(m[s] if spin else m, count, occ, vir, x[start:stop], y[start:stop]))
        start = stop
    if start != x.shape[0]:
        raise ValueError("Amplitudes do not match the orbital window")
    d, l, r, both = parts[0]
    if spin:
        e, a, b, bb = parts[1]
        result = e*both + d*bb + jnp.outer(l, b) + jnp.outer(a, r)
        l, r = e*l + d*a, e*r + d*b
    else:
        e = d
        result = d*both + (1 if singlet else -1)*jnp.outer(l, r)
        factor = jnp.sqrt(2.)*d if singlet else 0.
        l, r = factor*l, factor*r
    if ground:
        result += jnp.outer(l, y[0]) + jnp.outer(x[0], r + d*e*y[0])
    return result
