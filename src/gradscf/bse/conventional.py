"""Bounded real restricted static BSE with chemists' four-center MO ERIs."""
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from .._memory import (DEFAULT_MAX_MEMORY_MB, array_device, tree_storage_bytes,
                       validate_reserved_bytes, workspace_bytes)
from ..ao2mo import transform_eri_blocks
from ..scf._pytree import pytree_dataclass
from ..solvers import LinearOperator, LinearSolverConfig, solve_linear
from ..solvers.memory import plan_linear
from ..solvers.operators import as_operator


def _pairs(first, second, nmo):
    i = jnp.asarray(first, dtype=jnp.int32)
    j = jnp.asarray(second, dtype=jnp.int32)
    return (i[:, None]*nmo + j).ravel()


def build_conventional_operators(qp, e, eri, space, screen, cfg):
    """Build selected blocks of W = V - V[:,T] (gap/4 + V[T,T])^-1 V[T,:].

    T denotes the independent screening window. Solve once for the smaller
    OO/VV panel and, for full BSE, the optical OV panel. No auxiliary fit,
    pair factorization, full screened four-index array or doubled RPA matrix
    is formed. The selected A/B matrices are bounded by the input ERI size.
    """
    n = space.nmo
    if jnp.shape(eri) != (n,)*4:
        raise ValueError("mo_eri must have shape (nmo,nmo,nmo,nmo)")
    if n**4 > cfg.max_factor_elements:
        raise ValueError("BSE mo_eri exceeds max_factor_elements")
    if jnp.iscomplexobj(eri):
        raise NotImplementedError("Conventional BSE requires real MO ERIs")
    dtype = jnp.result_type(qp, e, eri, 1.)
    v = jnp.asarray(eri, dtype=dtype)
    # Project ordered roundoff consistently, including the response.
    valid = jnp.all(jnp.isfinite(v))
    tol = 64*n*jnp.finfo(dtype).eps*jnp.maximum(1., jnp.max(jnp.abs(v)))
    for order in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
        other = v.transpose(order)
        valid &= jnp.max(jnp.abs(v-other)) <= tol
        v = .5*(v+other)
    v = jnp.where(valid, v, 0.).reshape(n*n, n*n)

    def block(x, y):
        return v[x[:, None], y[None, :]]

    oi, va = space.occupied, space.virtual
    no, nv = len(oi), len(va)
    oo, vv, ov = (_pairs(x, y, n) for x, y in ((oi, oi), (va, va), (oi, va)))
    t = _pairs(screen.occupied, screen.virtual, n)
    gaps = e[t % n]-e[t // n]
    minimum = jnp.min(gaps, initial=jnp.inf)
    valid &= jnp.all(jnp.isfinite(gaps) & (gaps > 1.e-10))
    attraction = block(oo, vv)
    exchange = block(ov, ov)
    coupling = exchange
    if screen.size:
        config = cfg.screening_config or LinearSolverConfig(method="direct", rtol=1.e-11, atol=1.e-13)
        if config.method == "direct" and screen.size > config.max_dense:
            raise ValueError("BSE transition screening exceeds max_dense")
        matrix = block(t, t)+jnp.diag(jnp.where(valid, gaps*.25, 1.))
        factor = jnp.linalg.cholesky(matrix) if config.method == "direct" else None
        small, large = (oo, vv) if no <= nv else (vv, oo)
        columns = small if cfg.tda else jnp.concatenate((small, ov))
        rhs = block(t, columns)
        solved = solve_linear(matrix, rhs, config=config, cholesky=factor)
        valid &= solved.converged
        correction = solved.solution[:, :small.size].T @ block(t, large)
        attraction -= correction if no <= nv else correction.T
        if not cfg.tda:
            coupling -= rhs[:, small.size:].T @ solved.solution[:, small.size:]

    gap = qp[ov % n]-qp[ov // n]
    bare = 2*exchange if cfg.singlet else 0.
    a = jnp.diag(gap)+bare-attraction.reshape(no, no, nv, nv).transpose(0, 2, 1, 3).reshape(exchange.shape)
    b = None
    if not cfg.tda:
        # Swap the two virtual indices in W_ia,jb to obtain W_ib,ja.
        b = bare-coupling.reshape(no, nv, no, nv).transpose(0, 3, 2, 1).reshape(exchange.shape)
        b = as_operator(.5*(b+b.T))
    return as_operator(.5*(a+a.T)), b, valid, minimum


@pytree_dataclass(static_fields=("max_memory", "reserved_bytes", "screening_window"))
@dataclass(frozen=True)
class ConventionalSource:
    """Lazy molecular MO integral operator backed by one AO Coulomb source.

    Supply exactly one of real chemists' AO ERIs, s4 packed ERIs or a native
    direct basis. The shape describes the logical MO tensor only. No MO
    tensor is allocated. max_memory is in decimal MB.

    A fixed-frame GW preparation can also supply V[T,T] and V[T,pq] for
    its ordered screening window T. Both MO indices must span all orbitals
    in canonical order. Keep these arrays live in the same geometry map.
    """
    mo_coeff: object
    eri: object = None
    eri_pair_matrix: object = None
    direct_basis: object = None
    max_memory: float = DEFAULT_MAX_MEMORY_MB
    reserved_bytes: int = 0
    transition_matrix: object = None
    transition_vertices: object = None
    screening_window: tuple | None = None

    def __post_init__(self):
        if sum(v is not None for v in (self.eri, self.eri_pair_matrix, self.direct_basis)) != 1:
            raise ValueError("Supply exactly one of eri, eri_pair_matrix or direct_basis")
        blocks = (self.transition_matrix, self.transition_vertices, self.screening_window)
        if sum(value is not None for value in blocks) not in (0, 3):
            raise ValueError("GW transition blocks and their screening window must be supplied together")

    @property
    def shape(self):
        return (self.mo_coeff.shape[-1],)*4


def _basis_parameters(basis, op):
    from ..integrals.basis.types import BasisParameters
    def visit(value):
        if not isinstance(value, BasisParameters):
            return value
        exponents, coefficients = jax.tree.map(op, (value.exponents, value.coefficients))
        return replace(value, exponents=exponents, coefficients=coefficients)
    return jax.tree.map(visit, basis, is_leaf=lambda x: isinstance(x, BasisParameters))


def _tiles(length, width):
    """Padded parallel rows. Final repeated rows are dropped after contraction."""
    count = (length+width-1)//width
    return jnp.arange(count*width, dtype=jnp.int32).reshape(count, width) % length


def _linear_action(apply, x):
    """Express the linear trial input of a row scan to JAX's transpose.

    lax.map lowers to a scan whose closed-over values are nonlinear by
    default. The exact JVP at zero marks only the trial vector linear,
    keeping parameter JVPs and VJPs live for the nested eigenproblem.
    """
    return jax.jvp(apply, (jnp.zeros_like(x),), (x,))[1]


def _tile_width(length, cfg, capacity, row_size):
    width = min(cfg.block_size, (length+1)//2, capacity//row_size)
    if width < 1:
        raise ValueError("One BSE panel exceeds max_factor_elements or the memory budget")
    return width


def validate_source(source, dtype):
    """Check real chemists' symmetries before screening and optical contractions."""
    valid = jnp.array(True)
    nao = source.mo_coeff.shape[-2]
    for tensor in (source.eri, source.eri_pair_matrix):
        if tensor is None:
            continue
        if jnp.iscomplexobj(tensor):
            raise NotImplementedError("Conventional BSE requires real Coulomb integrals")
        raw = jax.lax.stop_gradient(jnp.asarray(tensor))
        valid &= jnp.all(jnp.isfinite(raw))
        tol = 64*nao*jnp.finfo(dtype).eps*jnp.maximum(1., jnp.max(jnp.abs(raw)))
        permutations = ((1, 0),) if raw.ndim == 2 else ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1))
        for perm in permutations:
            valid &= jnp.max(jnp.abs(raw-raw.transpose(perm))) <= tol
    return valid


def build_tiled_operators(qp, e, source, space, screen, cfg):
    """Contract one optical row panel with the trial block, then discard it.

    With M = diag(gap/4) + V_TT, the screened term is V - V[:,T] M^-1 V[T,:].
    Fold M^-1 onto the smaller pair space for W_ij,ab. When optical pairs
    belong to T, W_T,X = diag(gap/4) M^-1 V_T,X avoids the second OV transform.
    """
    c = jnp.asarray(source.mo_coeff)
    if c.ndim != 2 or c.shape[1] != space.nmo:
        raise ValueError("BSE MO coefficients must match the orbital space")
    data = dict(eri=source.eri, eri_pair_matrix=source.eri_pair_matrix, direct_basis=source.direct_basis)
    if jnp.iscomplexobj(c) or any(jnp.iscomplexobj(v) for v in jax.tree.leaves(data)):
        raise NotImplementedError("Conventional BSE requires real AO integrals and coefficients")
    if source.direct_basis is not None:
        # Enforce AO2MO's explicit rejection of active exponents/contractions
        # before the eigensolver hoists the geometry operator's parameters.
        from ..ao2mo.native import _fixed_env
        data["direct_basis"] = _basis_parameters(source.direct_basis, _fixed_env)
    dtype = jnp.result_type(c, e, qp, 1.)
    c = c.astype(dtype)
    # Store the smaller side of the excitation pair first, gathering back
    # into the physical (i,a) order at the operator boundary.
    swapped = len(space.occupied) > len(space.virtual)
    small, large = (space.virtual, space.occupied) if swapped else (space.occupied, space.virtual)
    s, l, t = len(small), len(large), screen.size
    m = space.size
    si, li = jnp.asarray(small), jnp.asarray(large)
    o, v = c[:, si], c[:, li]
    gap = (qp[li][None, :]-qp[si][:, None])*(-1 if swapped else 1)
    ti, ta = (jnp.asarray(ids, dtype=jnp.int32) for ids in (screen.occupied, screen.virtual))
    h, p = c[:, ti], c[:, ta]
    gaps = (e[ta][None, :]-e[ti][:, None]).reshape(-1)
    valid = (jnp.all(jnp.isfinite(c)) & jnp.all(jnp.isfinite(gaps)) & jnp.all(gaps > 1.e-10))
    valid &= validate_source(source, dtype)
    # V is independent of the current screening energies. Rebuild M and
    # all solves from the live gaps even when GW supplies both bare blocks.
    reuse = source.screening_window == (screen.occupied, screen.virtual)
    if reuse:
        tt, vertices = map(jnp.asarray, (source.transition_matrix, source.transition_vertices))
        if tt.shape != (t, t) or vertices.shape != (t, space.nmo, space.nmo):
            raise ValueError("GW transition blocks must match the screening window and full MO frame")
        if jnp.iscomplexobj(tt) or jnp.iscomplexobj(vertices):
            raise NotImplementedError("Conventional BSE requires real GW transition blocks")
        valid &= jnp.all(jnp.isfinite(tt)) & jnp.all(jnp.isfinite(vertices))
    d = jnp.where(valid, gaps*.25, 1.)

    device = array_device(c)
    item = dtype.itemsize
    external = validate_reserved_bytes(source.reserved_bytes)+tree_storage_bytes(
        qp, e, c, o, v, h, p, source.transition_matrix, source.transition_vertices)
    owners = external+tree_storage_bytes(data)
    available = workspace_bytes(source.max_memory, resident_bytes=owners, device=device)
    cap = min(cfg.max_factor_elements, available//(16*item))
    width = _tile_width(l, cfg, cap, max(s*s*l, t*l))
    tile = width*max(s*s*l, t*l)
    linear = cfg.screening_config or LinearSolverConfig(
        method="direct" if t*t <= cap and t <= 2048 else "gmres",
        rtol=1.e-11, atol=1.e-13, restart=40)
    direct = linear.method == "direct"
    if direct and (t*t > cap or t > linear.max_dense):
        raise ValueError("Direct transition screening exceeds max_dense, max_factor_elements or memory")
    cache = t*s*s <= cap
    if t and not direct and not reuse:
        rows, cols = (h, p) if h.shape[1] >= p.shape[1] else (p, h)
        nrows, ncols = rows.shape[1], cols.shape[1]
        panel = _tile_width(nrows, cfg, cap, ncols*t)
        tile = max(tile, panel*ncols*t)
    # Account for projected columns, contractions and the direct screen.
    held = item*(2*t*t*direct + 2*t*s*s*cache + 8*tile + 16*m)
    work = 0
    if t:
        linear, work = plan_linear(t, dtype, linear, source.max_memory,
            resident_bytes=owners+held, nrhs=max(s*s, s*width) if cache else l*width,
            structure="cholesky" if direct else None, device=device)
    workspace_bytes(source.max_memory, resident_bytes=owners+held+work, device=device)

    def blocks(spaces, *requests):
        inputs = data
        if source.direct_basis is not None:
            # The response chart creates dense zero tangents for captured
            # constants. Keep their symbolic-zero status inside each tile.
            inputs = dict(direct_basis=_basis_parameters(data["direct_basis"], jax.lax.stop_gradient))
        return transform_eri_blocks(spaces, requests, **inputs, max_memory=source.max_memory,
                                    reserved_bytes=external+held+work)

    def screen_columns(i, j):
        if reuse:
            return vertices[:, i[:, None], j[None, :]].reshape(t, i.size*j.size)
        x, y = c[:, i], c[:, j]
        block, = blocks((h, p, x, y), (0, 1, 2, 3))
        return block.reshape(t, x.shape[1]*y.shape[1])

    if t:
        if direct:
            if not reuse:
                tt, = blocks((h, p), (0, 1, 0, 1))
                tt = tt.reshape(t, t)
            matrix = .5*(tt+tt.T)+jnp.diag(d)
            factor = jnp.linalg.cholesky(matrix)
        elif reuse:
            matrix = LinearOperator((t, t), dtype, lambda x: d*x+tt@x)
            factor = None
        else:
            # Apply V_TT in row panels, even when T is the entire optical space.
            def action(x):
                def part(ids):
                    slab, = blocks((rows[:, ids], cols, h, p), (0, 1, 2, 3))
                    return slab.reshape(panel*ncols, t) @ x
                values = jax.lax.map(jax.checkpoint(part), _tiles(nrows, panel))
                values = values.reshape(-1, ncols)[:nrows]
                if h.shape[1] < p.shape[1]:
                    values = values.T
                return d*x+values.reshape(-1)
            matrix = LinearOperator((t, t), dtype, lambda x: _linear_action(action, x))
            factor = None

        def solve(rhs):
            return solve_linear(matrix, rhs, config=linear, cholesky=factor)

        if cache:
            oo = solve(screen_columns(si, si))
            valid &= oo.converged
            projection = oo.solution.T

    subset = (set(space.occupied) <= set(screen.occupied)
              and set(space.virtual) <= set(screen.virtual))

    def optical_ids(ids):
        small_screen, large_screen = ((screen.virtual, screen.occupied) if swapped
                                      else (screen.occupied, screen.virtual))
        ss = jnp.asarray([small_screen.index(x) for x in small])[:, None]
        vv = jnp.asarray([large_screen.index(x) for x in large])[ids][None, :]
        i, a = (vv, ss) if swapped else (ss, vv)
        return i*len(screen.virtual)+a

    def panel_values(ids, coupling):
        u = v[:, ids]
        exchange = cfg.singlet or (coupling and not subset)
        if exchange and subset and (direct or reuse):
            bare = tt[optical_ids(ids)[:, :, None, None],
                      optical_ids(jnp.arange(l))[None, None, :, :]]
        elif exchange:
            bare, = blocks((o, u, v), (0, 1, 0, 2))
        else:
            bare = 0.
        if not coupling:
            if t:
                if reuse:
                    attraction, = blocks((o, u, v), (0, 0, 1, 2))
                    rhs = screen_columns(li[ids], li)
                else:
                    # Joint requests reuse a native shell traversal for both
                    # the bare interaction and the large-pair projection.
                    attraction, large_pair = blocks((o, u, v, h, p), (0, 0, 1, 2), (3, 4, 1, 2))
                    rhs = large_pair.reshape(t, width*l)
                if cache:
                    correction = projection @ rhs
                else:
                    # If T × s² cannot be kept, move the solve to the large
                    # side and contract the small side in bounded panels.
                    z = solve(rhs).solution
                    def piece(js):
                        col = screen_columns(si[js], si).T @ z
                        return col.reshape(js.size, s, width*l)
                    js = _tiles(s, min(width, s))
                    chunks = jax.lax.map(jax.checkpoint(piece), js)
                    correction = chunks.reshape(-1, s, width*l)[:s]
                attraction = attraction-correction.reshape(s, s, width, l)
            else:
                attraction, = blocks((o, u, v), (0, 0, 1, 2))
            term = attraction.transpose(0, 2, 1, 3)
        elif t:
            rhs = (tt[:, optical_ids(ids).ravel()] if subset and (direct or reuse)
                   else screen_columns(si, li[ids]))
            z = solve(rhs).solution
            if subset:
                pairs = optical_ids(jnp.arange(l))
                screened = (d[pairs, None]*z[pairs]).reshape(s, l, s, width)
            else:
                def piece(js):
                    col = screen_columns(si, li[js]).T @ z
                    return col.reshape(s, width, s, width).transpose(1, 0, 2, 3)
                chunks = jax.lax.map(jax.checkpoint(piece), _tiles(l, width))
                correction = chunks.reshape(-1, s, s, width)[:l].transpose(1, 0, 2, 3)
                screened = bare.transpose(2, 3, 0, 1)-correction
            term = screened.transpose(0, 3, 2, 1)
        else:
            term = bare.transpose(2, 1, 0, 3)
        return 2*bare-term if cfg.singlet else -term

    def operator(coupling):
        def run(x):
            def rows(ids):
                panel = panel_values(ids, coupling)
                if x is None:
                    index = jnp.arange(s)[:, None]
                    return panel[index, jnp.arange(width)[None, :], index, ids[None, :]].T
                return jnp.einsum("sutv,tvk->usk", panel, x)
            chunks = jax.lax.map(jax.checkpoint(rows), _tiles(l, width))
            values = chunks.reshape((-1, s) + chunks.shape[3:])[:l].swapaxes(0, 1)
            if not coupling:
                values = values+(gap if x is None else gap[:, :, None]*x)
            return (values.swapaxes(0, 1) if swapped else values).reshape((m,)+values.shape[2:])

        def apply(x):
            trial = x.reshape((l, s, -1) if swapped else (s, l, -1))
            return _linear_action(run, trial.swapaxes(0, 1) if swapped else trial)
        diagonal = run(None)
        return LinearOperator((m, m), dtype, lambda x: apply(x[:, None])[:, 0],
                              diagonal=diagonal, matmat=apply)

    op = operator(False)
    b = None if cfg.tda else operator(True)
    valid &= jnp.all(jnp.isfinite(op.diagonal))
    if b is not None:
        valid &= jnp.all(jnp.isfinite(b.diagonal))
    return op, b, valid, jnp.min(gaps, initial=jnp.inf)
