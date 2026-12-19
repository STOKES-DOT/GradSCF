"""Static collinear BSE from spin-labelled four-center AO-to-MO blocks."""
import jax
import jax.numpy as jnp

from .._memory import array_device, tree_storage_bytes, workspace_bytes
from ..ao2mo import transform_eri_blocks
from ..solvers import LinearSolverConfig, solve_linear
from ..solvers.memory import plan_linear
from ..solvers.operators import as_operator
from .conventional import ConventionalSource, validate_source


def build_spin_operators(qp, e, source, space, screen, cfg):
    """Form optical blocks in alpha/beta order, solving only in transition space.

    W_XY = V_XY - V_XT (diag(gap/2) + V_TT)^-1 V_TY. Both spins
    contribute to T. Only the bare exchange couples opposite spins in A/B.
    """
    if not isinstance(source, ConventionalSource):
        raise TypeError("Spin four-center BSE requires a ConventionalSource")
    c = jnp.asarray(source.mo_coeff)
    if c.ndim != 3 or c.shape[0] != 2 or c.shape[-1] != space.nmo or jnp.iscomplexobj(c):
        raise ValueError("Expected two real MO coefficient matrices")
    m, t = space.size, screen.size
    if max(m*m, t*t) > cfg.max_factor_elements:
        raise ValueError("Four-center spin transition matrix exceeds max_factor_elements")
    raw = dict(eri=source.eri, eri_pair_matrix=source.eri_pair_matrix, direct_basis=source.direct_basis)
    cfg_w = cfg.screening_config or LinearSolverConfig(method="direct", rtol=1.e-11, atol=1.e-13)
    if t and cfg_w.method == "direct" and t > cfg_w.max_dense:
        raise ValueError("Direct spin transition screening exceeds max_dense")
    ow = source.reserved_bytes + tree_storage_bytes(qp, e, c, source.transition_matrix, source.transition_vertices)
    hold = c.dtype.itemsize*(6*t*t+10*m*m+6*t*m)
    resident = ow + hold + tree_storage_bytes(raw)
    device = array_device(c)
    workspace_bytes(source.max_memory, resident_bytes=resident, device=device)
    work = 0
    if t:
        cfg_w, work = plan_linear(t, c.dtype, cfg_w, source.max_memory,
                                  resident_bytes=resident, nrhs=m, device=device)

    def columns(s, ids):
        return c[s][:, jnp.asarray(ids,dtype=jnp.int32)]

    def block(x, y):
        val, = transform_eri_blocks((*x, *y), ((0,1,2,3),), **raw,
            max_memory=source.max_memory, reserved_bytes=ow+hold+work)
        return val.reshape(x[0].shape[1]*x[1].shape[1], -1)

    def pairs(channel):
        return [(columns(s,b.occupied),columns(s,b.virtual))
                for s,b in enumerate(channel.channels) if b.size]

    def gaps(channel, energy):
        return jnp.concatenate([
            (energy[s][jnp.asarray(b.virtual)][None, :]
             - energy[s][jnp.asarray(b.occupied)][:, None]).ravel()
            for s, b in enumerate(channel.channels) if b.size
        ])

    optical, screening = pairs(space), pairs(screen)
    valid = jnp.all(jnp.isfinite(c)) & validate_source(source, c.dtype)
    minimum = jnp.array(jnp.inf,dtype=e.dtype)
    match = (source.screening_window == (screen.occupied,screen.virtual))
    if t:
        d = gaps(screen,e)
        minimum = jnp.min(d)
        valid &= jnp.all(jnp.isfinite(d) & (d>1.e-10))
        if match:
            tt = source.transition_matrix
            if jnp.iscomplexobj(tt) or jnp.iscomplexobj(source.transition_vertices):
                raise NotImplementedError("Conventional BSE requires real GW transition blocks")
            valid &= jnp.all(jnp.isfinite(source.transition_vertices))
            if tt.shape != (t,t) or source.transition_vertices.shape != (2,t,space.nmo,space.nmo):
                raise ValueError("Unexpected spin GW transition tensor shape")
        else:
            tt = jnp.block([[block(x,y) for y in screening] for x in screening])
        valid &= jnp.all(jnp.isfinite(tt))
        matrix = .5*(tt+tt.T) + jnp.diag(jnp.where(valid,d*.5,1.))
        factor = jnp.linalg.cholesky(matrix) if cfg_w.method=="direct" else None

    def cross(s, first, second):
        if match:
            x = source.transition_vertices[s]
            return x[:,jnp.array(first)[:,None],jnp.array(second)].reshape(t,-1)
        cols = columns(s,first),columns(s,second)
        return jnp.concatenate([block(b,cols) for b in screening])

    bare = tt if t and space==screen else jnp.block([[block(x,y) for y in optical] for x in optical])
    valid &= jnp.all(jnp.isfinite(bare))
    a = bare + jnp.diag(gaps(space,qp))
    b = bare
    start = 0
    for s,channel in enumerate(space.channels):
        if not channel.size:
            continue
        oi,va = channel.occupied,channel.virtual
        no,nv = len(oi),len(va)
        o,v = columns(s,oi),columns(s,va)
        direct = block((o,o),(v,v))
        sl = slice(start,start+channel.size)
        coupling = bare[sl,sl]
        if t:
            small,large = (oi,va) if no <= nv else (va,oi)
            rhs = cross(s,small,small)
            solved = solve_linear(matrix,rhs,config=cfg_w,cholesky=factor)
            valid &= solved.converged
            # Transform the larger side in rows. Never retain T x large².
            def project(row):
                return solved.solution.T @ cross(s, row[None], large)
            rows = jax.lax.map(jax.checkpoint(project), jnp.array(large))
            correction = rows.transpose(1, 0, 2).reshape(len(small)**2, len(large)**2)
            direct -= correction if no <= nv else correction.T
            if not cfg.tda:
                tv = tt[:,sl] if space==screen else cross(s,oi,va)
                solved = solve_linear(matrix,tv,config=cfg_w,cholesky=factor)
                valid &= solved.converged
                coupling -= tv.T @ solved.solution
        a = a.at[sl,sl].add(-direct.reshape(no,no,nv,nv).transpose(0,2,1,3).reshape(channel.size,-1))
        if not cfg.tda:
            b = b.at[sl,sl].add(-coupling.reshape(no,nv,no,nv).transpose(0,3,2,1).reshape(channel.size,-1))
        start += channel.size
    valid &= jnp.all(jnp.isfinite(a)) & jnp.all(jnp.isfinite(b))
    return as_operator(.5*(a+a.T)), None if cfg.tda else as_operator(.5*(b+b.T)), valid, minimum
