"""Molecular CD residues with shared transition or auxiliary-space solves."""
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._memory import array_device, workspace_bytes
from ._drpa import ProjectedSpectrum, projected_spectrum, projection_bytes
from ._graphical import grid_options, grid_workspace
from ._low_rank import drpa_eigh
from ._ri_panel import choose_panel, prepare_ri_panel, ri_resident
from ._qp_anchor import anchor_workspace, secular_anchor


class ShiftedCD(NamedTuple):
    values: jax.Array
    vectors: jax.Array
    matrix: jax.Array
    diagonal: jax.Array
    # For streamed projections the real auxiliary map and complex scale
    # replace two full (target, transition, Green) arrays.
    projector: jax.Array | None = None
    scale: jax.Array | None = None


def _charge_vertices(channels):
    gaps, panels = [], []
    for energy, ov, spin in channels:
        no = ov.shape[1]
        i, a = energy if isinstance(energy, tuple) else (energy[:no], energy[no:])
        gaps.append((a[None, :]-i[:, None]).reshape(-1))
        panels.append(ov.reshape(ov.shape[0], -1)*jnp.sqrt(2*spin))
    return jnp.concatenate(gaps), jnp.concatenate(panels, axis=1)


def spin_graphical_frame(channels):
    """One stopped charge spectrum for both spin-specific graphical scans."""
    from ..solvers.linear.shifted import ShiftedFactorization

    gap, b = _charge_vertices(channels)
    t = b*jnp.sqrt(gap)
    matrix = jax.lax.stop_gradient(jnp.diag(gap**2)+t.T@t)
    return ShiftedFactorization(matrix, *drpa_eigh(matrix))


def _shift_layout(n, q, p, g, spins, available, search, *, ri, auxiliary):
    """Choose a representation and storage schedule using static shapes only.

    The estimate counts projected products per probe. Dense iterations
    apply the transition matrix and two changes of basis. In the RI route
    two rectangular products and one static inverse replace these. Values
    below estimate costs and never set a solver's stopping criterion.
    """
    dense = 5*3*n*n
    if ri and auxiliary and dense > 40*q*(2*n+q):
        return None
    if ri and not auxiliary and n >= 8 and dense > q*q*(n+q/3):
        return None
    # Lifetimes: frame construction, numerical grid with the live frame,
    # and active CD panels with a single dense repair are disjoint.
    frame = 16*(2*n*n + q*n + 4*n)
    setup = 16*(10*n*n + 3*q*n)
    repair = 16*6*n*n
    if setup > available:
        return None
    # A symmetric primal does not justify dropping an ordered tangent.
    # Store both only if bounded. Otherwise project the active RHS on
    # demand in contract_poles, independently of the total target count.
    cache = 16*2*p*n*g*spins
    width = min(256, p*g)
    while width:
        panel = 16*width*(12*n+4*q)*spins
        free = available-frame-max(search*spins, repair*spins+panel)
        if free >= 0:
            keep = cache <= min(128 << 20, free)
            return width, keep, frame+(cache if keep else 0)
        width //= 2
    return None


def prepare_cd(shared, stacked, scan, *, graphical, fixed=None, drpa_rank=None, targets=None,
               ri_inverse=None):
    """Select once per W spectrum. Retries only slice external orbital data."""
    rows = stacked if isinstance(stacked, tuple) else (stacked,)
    if drpa_rank is not None and graphical and shared.get("transition") is None:
        t = sum(ov.shape[1]*ov.shape[2] for _, ov, _ in shared["channels"])
        if isinstance(drpa_rank, tuple) or drpa_rank < t:
            return _prepare_reduced(shared, rows, scan, drpa_rank, fixed, targets), stacked
    if graphical or shared["execution_plan"].spectral_frame:
        prepared, projected = prepare_shifts(shared, stacked, scan)
        if "shifted" in prepared:
            return prepared, projected
    plan = shared["execution_plan"]
    if not plan.ri_panel_size or shared.get("transition") is not None:
        return shared, stacked
    left = rows[0]["b_pm"]
    p, q, g = left.shape
    t = sum(ov.shape[1]*ov.shape[2] for _, ov, _ in shared["channels"])
    if not (t and p and g):
        return shared, stacked
    available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes,
                                device=array_device(left))
    per_spin = (available-ri_resident(q, t))//len(rows)
    if graphical:
        _, points, keep = grid_options(scan)
        if per_spin < anchor_workspace(t, q, g) + grid_workspace(points, t*g, p, keep):
            return shared, stacked

    width = 0. if plan.spectral_width else shared["eta"]
    if fixed is None:
        options = {} if ri_inverse is None else dict(inverse=ri_inverse)
        base = prepare_ri_panel(shared["channels"], width, **options)
        panel = choose_panel(base, plan, p*g*len(rows))
    else:
        panel = fixed
    if graphical:
        if isinstance(panel.inverse, tuple) and len(panel.inverse) == 2:
            # All real modes are retained. Share their transition-to-RI
            # projection with the anchor, including the two spin searches.
            shared = dict(shared, reduced=ProjectedSpectrum(*panel.inverse))
            per_spin -= panel.gaps.size*(q+1)*8
        elif len(rows) > 1:
            shared = dict(shared, anchor_frame=spin_graphical_frame(shared["channels"]))
    charged = replace(plan, resident_bytes=plan.resident_bytes+available-per_spin)
    return dict(shared, ri_panel=panel, execution_plan=charged), stacked


def _same_peak(old, new, eta):
    """Conservative empirical agreement of two isolated dominant grid peaks."""
    za, zb = old.weights[:, 0], new.weights[:, 0]
    dz = jnp.abs(za-zb)
    radius = jnp.minimum(old.radius, new.radius)

    def isolated(grid, weight):
        runner_up = (grid.weights[:, 1] if grid.weights.shape[1] > 1
                     else jnp.where(grid.count <= 1, 0., weight))
        return ((weight > .5) & (weight-weight*0.05 > runner_up)
                & (weight-runner_up > 4*dz))

    return (old.valid & new.valid & (radius >= 2*eta)
            & (jnp.abs(old.energy-new.energy) <= jnp.minimum(eta, .25*radius))
            & (dz <= .05) & isolated(old, za) & isolated(new, zb))


def _checked_grids(shared, rows, targets, graph, gap, vertex, ranks):
    """Compare two spectra, then refine only unresolved rows of either spin."""
    gap, vertex = jax.lax.stop_gradient((gap, vertex))

    def scan(rank, previous=None):
        if rank == gap.size:
            values, modes = drpa_eigh(jnp.diag(gap**2) + vertex.T @ vertex)
            spectrum = ProjectedSpectrum(jnp.sqrt(values), modes.T @ vertex.T)
        else:
            spectrum = projected_spectrum(gap, vertex, rank)
        outputs = []
        for spin, (energy, sign, center, base) in enumerate(targets):
            ctx = dict(shared, mo_energy=energy, occupation_sign=sign, ef=0., reduced=spectrum)
            rescan = None
            if previous is not None:
                old, used, pending = previous[spin]
                if rank != ranks[1]:
                    rescan = old, pending
            grid = secular_anchor(base, ctx, rows[spin], graph=graph, centers=center, rescan=rescan)
            if previous is None:
                used = jnp.full(base.shape, rank, jnp.int32)
                pending = jnp.ones_like(base, bool)
            else:
                used = jnp.where(pending, rank, used)
                if rank == gap.size:
                    pending = jnp.zeros_like(pending)
                else:
                    pending = pending & ~_same_peak(old, grid, shared["eta"])
            outputs.append((grid, used, pending))
        return tuple(outputs)

    state = scan(ranks[1], scan(ranks[0]))
    from ._local_drpa import local_checks
    state, local_retry = local_checks(state, rows, targets, graph, gap, vertex, shared["eta"], ranks)
    for rank in ranks[2:]:
        active = jnp.any(jnp.stack([pending.any() for _, _, pending in state]))
        state = jax.lax.cond(active, lambda s: scan(rank, s), lambda s: s, state)
    # Unchecked reduced runners-up must not replace a failed checked winner.
    checked = []
    for (grid, used, pending), retry in zip(state, local_retry):
        # For a projected ceiling allow only a verified three-peak prefix.
        # An explicit full ceiling instead rechecks any failed step there.
        retry = retry & (ranks[-1] < gap.size)
        blocked = retry[:, None] & (jnp.arange(grid.radii.shape[1]) >= 3)
        grid = grid._replace(valid=grid.valid & ~pending,
                             radii=jnp.where(blocked, 0., grid.radii))
        checked.append((grid, used, (used < gap.size) & ~retry))
    return tuple(checked)


def _prepare_reduced(shared, rows, scan, rank, fixed, targets=None):
    """Share one numerical charge spectrum. CD still uses all RI transitions."""
    plan = shared["execution_plan"]
    channels = shared["channels"]
    left = rows[0]["b_pm"]
    p, q, g = left.shape
    t = sum(ov.shape[1]*ov.shape[2] for _, ov, _ in channels)
    available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes,
                                device=array_device(left))
    # Explicit rank requests cannot fall through to a dense eigensolve.
    extra = ri_resident(q, t) if plan.ri_panel_size else 0
    graph = grid_options(scan)
    _, points, keep = graph
    ceiling = rank[-1] if isinstance(rank, tuple) else rank
    search = anchor_workspace(ceiling, q, g, cached=True) + grid_workspace(points, ceiling*g, p, keep)
    if isinstance(rank, tuple):
        # The previous grid and rank labels live across a refinement.
        extra += len(rows)*p*8*(3*keep+10)
    if extra + max(projection_bytes(t, q, ceiling), len(rows)*search) > available:
        raise ValueError("Projected dRPA and graphical workspace exceed max_memory")
    gap, b = _charge_vertices(channels)
    per_spin = (available-extra)//len(rows)
    charged = replace(plan, resident_bytes=plan.resident_bytes+available-per_spin)
    result = dict(shared, execution_plan=charged)
    if isinstance(rank, tuple):
        result["rank_grids"] = _checked_grids(result, rows, targets, graph, gap,
                                              b*jnp.sqrt(gap), rank)
    else:
        result["reduced"] = projected_spectrum(gap, b*jnp.sqrt(gap), rank)
    if plan.ri_panel_size:
        result["ri_panel"] = fixed if fixed is not None else prepare_ri_panel(channels, shared["eta"])
    return result


def prepare_shifts(shared, stacked, scan):
    """Share an exact transition operator across QP targets and Newton steps.

    With d = gap - i eta, T = B sqrt(2 s d) and z = w + i eta, apply
    -T (diag(d²) + T.T T - z² I)^-1 T.T. The four-center driver supplies
    B.T B and ordered pair vertices directly. Only the preconditioner uses
    the real dRPA eigensystem. Keep both ordered vertices live for AD.
    """
    plan = shared["execution_plan"]
    transition = shared.get("transition")
    # For UGW the dielectric frame is common, but the two orbital frames
    # have independent RHS vertices. Avoid concatenating the spin panels.
    rows = stacked if isinstance(stacked, tuple) else (stacked,)
    if transition is None:
        left_key, right_key = "b_pm", "b_mp"
        n = sum(ov.shape[1]*ov.shape[2] for _, ov, _ in shared["channels"])
    else:
        left_key, right_key = "c_left", "c_right"
        n = transition["gap"].size
    left = rows[0][left_key]
    p, q, g = left.shape
    if not (n and p and g):
        return shared, stacked
    if len(rows) == 1 and not plan.retarded_batch_size and n < 8:
        return shared, stacked
    # The single-width contour has no search workspace. Restrict the
    # extra eigensolve to small frames with many simultaneous transfers.
    if plan.spectral_frame and (n > 512 or n > p*g*len(rows)):
        return shared, stacked
    available = workspace_bytes(plan.max_memory, resident_bytes=plan.resident_bytes,
                                device=array_device(left))
    search = 0
    if not plan.spectral_frame:
        _, points, keep = grid_options(scan)
        search = anchor_workspace(n, q, g, cached=True) + grid_workspace(points, n*g, p, keep)
    layout = _shift_layout(n, q, p, g, len(rows), available, search,
                           ri=transition is None, auxiliary=plan.ri_panel_size)
    if layout is None:
        return shared, stacked
    width, keep_vertices, resident = layout
    per_spin = (available-resident)//len(rows)
    if transition is None:
        gap, b = _charge_vertices(shared["channels"])
        v = b.T @ b
    else:
        gap, v = transition["gap"], 4*transition["matrix"]
    def operator(d):
        t = jnp.sqrt(d)
        return jnp.diag(d**2)+t[:, None]*v*t
    real = operator(gap)
    values, vectors = drpa_eigh(jax.lax.stop_gradient(real))
    if plan.spectral_width:
        # Broadening is entirely in the shift. Keep the live operator for
        # implicit response, reusing the eigenvalues only in the solver.
        d = gap.astype(jnp.result_type(real, 1j))
        matrix = real.astype(d.dtype)
        diagonal = values.astype(d.dtype)
    else:
        d = gap-1j*shared["eta"]
        matrix = operator(d)
        diagonal = jnp.sum(vectors*(jax.lax.stop_gradient(matrix) @ vectors), axis=0)
    charged = replace(plan, resident_bytes=plan.resident_bytes+available-per_spin,
                      shift_panel_size=width)
    state = ShiftedCD(values, vectors, matrix, diagonal)
    if keep_vertices:
        def vertex(x):
            return jnp.sqrt(d)[None, :, None] * (b.T @ x if transition is None else 2*x)

        def project(row):
            left = vertex(row[left_key])
            right = left if row[left_key] is row[right_key] else vertex(row[right_key])
            return dict(row, shift_left=left, shift_right=right)
        transformed = tuple(project(row) for row in rows)
        stacked = transformed if isinstance(stacked, tuple) else transformed[0]
    else:
        scale = jnp.sqrt(d) if transition is None else 2*jnp.sqrt(d)
        state = state._replace(projector=b if transition is None else None, scale=scale)
    return dict(shared, shifted=state, execution_plan=charged), stacked


def projected_action(state, frequencies, rhs, eta):
    """Project only the active poles, applying both ordered maps for AD."""
    if state.scale is None:
        return shifted_action(state, frequencies, rhs, eta)
    b = state.projector
    col = rhs[..., 0]
    if b is not None:
        col = col @ b
    y = shifted_action(state, frequencies, (col*state.scale)[..., None], eta)[..., 0]
    y = y*state.scale
    if b is not None:
        y = jax.lax.complex(y.real @ b.T, y.imag @ b.T)
    return y[..., None]


def _refine(operator, rhs, vectors, denominator, *, rtol, atol, steps):
    """Apply a common diagonal preconditioner to a panel of shifted systems."""
    def update(r):
        return vectors @ ((vectors.T @ r)/denominator)
    bound = atol+rtol*jnp.linalg.norm(rhs, axis=0)
    def evaluate(x):
        r = rhs-operator(x)
        ok = jnp.isfinite(bound) & (jnp.linalg.norm(r, axis=0) <= bound)
        return x, r, ok
    def advance(state):
        k, x, residual, ok = state
        x = jnp.where(ok, x, x+update(residual))
        return k+1, *evaluate(x)
    _, x, _, ok = jax.lax.while_loop(
        lambda s: (s[0] < steps) & ~jnp.all(s[3]), advance,
        (0, *evaluate(update(rhs))))
    return x, ok


def shifted_action(state, frequencies, rhs, eta, *, rtol=1.e-12, atol=1.e-14):
    """Solve all shifted equations together, checking the physical residual.

    Each unconverged column is repaired separately. The transpose uses
    ordinary transpose (JAX complex convention), including nonsymmetric
    perturbations of the underlying interaction.
    """
    shifts = (frequencies+1j*eta)**2
    rhs = jnp.asarray(rhs, dtype=state.matrix.dtype)
    def apply(x):
        return state.matrix @ x-shifts*x
    def solve(transpose):
        def numerical(operator, b):
            denominator = state.diagonal[:, None]-shifts
            x, ok = _refine(operator, b, state.vectors, denominator, rtol=rtol, atol=atol, steps=10)
            failed = jnp.nonzero(~ok, size=shifts.size)[0]
            matrix = state.matrix.T if transpose else state.matrix
            def repair(k, current):
                j = failed[k]
                a = matrix-shifts[j]*jnp.eye(matrix.shape[0], dtype=matrix.dtype)
                y = jnp.linalg.solve(a, b[:, j])
                error = jnp.linalg.norm(a @ y-b[:, j])
                valid = jnp.isfinite(error) & (error <= atol + rtol*jnp.linalg.norm(b[:, j]))
                return current.at[:, j].set(jnp.where(valid, y, jnp.nan))
            return jax.lax.fori_loop(0, (~ok).sum(), repair, x)
        return numerical
    solution = jax.lax.custom_linear_solve(apply, rhs[..., 0].T, solve=solve(False),
                                           transpose_solve=solve(True))
    return -solution.T[..., None]
