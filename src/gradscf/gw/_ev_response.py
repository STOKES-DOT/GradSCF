"""Energy-only CD Jacobian products for the stopped adaptive evGW trajectory.

The external response still differentiates the original physical residual,
including all orbital, metric and vertex derivatives. Here all MO factors are
fixed and the symmetry check in the predictor admits quadratic RI products.
"""
import jax
import jax.numpy as jnp

from . import _ri_panel as ri
from ._retarded import sum_pole_panels
from .freq import scaled_legendre_grid
from .integrals import screen_restricted
from .self_energy import _imag_axis_integral, _static_residue_weights


def _pole_columns(x, dx, vertex, state, gap_columns, weights, width, *, left=None):
    """One screened vector per transfer, independent of the number of columns."""
    offset = x[:, None] - x
    if dx is not None and gap_columns is None:
        # W0 is fixed. Skip pairs whose frequencies do not move in any direction.
        moving = jnp.any(dx != 0, axis=0)
        weights = jnp.where(moving[:, None] | moving, weights, 0.)

    def panel(w, rows, cols, valid):
        rhs = jnp.where(valid[:, None], vertex[:, rows, cols].T, 0.)[:, :, None]
        screened = ri.ri_action(state, w, rhs)
        y = rhs + screened
        # The dielectric is complex symmetric. d(b.T D^-1 b) = y.T dPi y.
        z = state.spins[:, None] * ri._product(state.vertices.T, y[:, :, 0].T)**2
        gap = state.gaps[:, None]
        resonant = 1 / (w-gap+2j*state.eta)**2
        anti = 1 / (w+gap)**2
        sign = jnp.where(offset[rows, cols] < 0., -1., 1.)
        slope = sign*jnp.sum((z*(anti-resonant)).real, axis=0)
        if dx is None:
            # Every G derivative of the transfer follows from one scalar slope.
            # Keep signed left/right vertices for the physical residual.
            value = jnp.sum(left[:, rows, cols].T*screened[:, :, 0].real, axis=1)
            diff = jax.nn.one_hot(rows, x.size, dtype=x.dtype) - jax.nn.one_hot(cols, x.size, dtype=x.dtype)
            return jnp.concatenate((value[:, None], slope[:, None]*diff), axis=1)
        result = (dx[:, rows]-dx[:, cols])*slope
        if gap_columns is not None:
            result += gap_columns @ (z*(anti+resonant)).real
        return result.T

    output = jnp.zeros((x.size, x.size+1 if dx is None else dx.shape[0]), x.dtype)
    return sum_pole_panels(jnp.abs(offset), weights, width, output, panel).T


def residual_columns(energy, directions, data, *, nocc, update_w, eta, reference, nw=100, panel=None):
    """Full-window, spin-packed CD residual JVPs at a common energy spectrum."""
    return _energy_response(energy, directions, data, nocc, update_w, eta, reference, nw, panel)


def on_shell_model(energy, data, *, nocc, update_w, eta, reference, nw=100, panel=None):
    """Physical CD residual and its fixed-W energy Jacobian from the same solves.

    For evGW, W is rebuilt at each trial and only the local step model
    treats it as fixed. The endpoint and implicit response use full feedback.
    """
    return _energy_response(energy, None, data, nocc, update_w, eta, reference, nw, panel)


def _energy_response(energy, directions, data, nocc, update_w, eta, reference, nw, panel):
    spin = isinstance(nocc, tuple)
    counts = nocc if spin else (nocc,)
    vertices = data["vertices"] if spin else (data["vertices"],)
    x = energy.reshape(len(counts), -1)
    screen = x if update_w else reference.reshape(x.shape)
    freq, wts = data["grid"] if "grid" in data else scaled_legendre_grid(nw)
    signs = jnp.where(jnp.arange(x.shape[1]) < jnp.asarray(counts)[:, None], -1., 1.)
    weights = _static_residue_weights(x[:, :, None], x[:, None, :], 0., signs[:, None, :])

    def projection(levels):
        if not update_w:
            projected = data["projected"]
        elif spin:
            from .g0w0 import _screen_unrestricted
            projected = _screen_unrestricted(data, tuple(levels))
        else:
            pair = levels[0, :nocc], levels[0, nocc:]
            projected = screen_restricted(data, pair, jnp.concatenate([jnp.zeros(1), freq]))
        return projected.reshape(freq.size+1, len(counts), x.shape[1], x.shape[1])

    def row(w, levels, sign, static, dynamic, residue):
        imag = _imag_axis_integral(w, dynamic, levels, 0., freq, wts, eta, static, sign)
        return w - imag.real + jnp.dot(residue, static)

    def smooth(levels):
        values = projection(levels)
        evaluate = row if directions is not None else jax.value_and_grad(row, (0, 1))
        batch = jax.vmap(evaluate, in_axes=(0, None, None, 0, 0, 0))
        return jax.vmap(batch)(levels, levels, signs, values[0],
                               values[1:].transpose(1, 2, 0, 3), weights)

    state = panel if update_w else data.get("fixed_ri")
    if state is None:
        channels = tuple((e, v["b_ov"], 1. if spin else 2.) for e, v in zip(screen, vertices))
        state = ri.prepare_ri_panel(channels, eta)
    width = data["plan"].ri_panel_size
    if directions is None:
        values, (external, internal) = smooth(x)
        blocks = []
        for s, v in enumerate(vertices):
            pole = _pole_columns(x[s], None, v["b_mp"], state, None, weights[s], width, left=v["b_pm"])
            values = values.at[s].add(-pole[0])
            blocks.append(jnp.diag(external[s])+internal[s]-pole[1:].T)
        base = reference.ravel()+jnp.asarray(data["delta_v"]).ravel()
        return values.ravel()-base, jax.scipy.linalg.block_diag(*blocks)

    dx = directions.reshape(directions.shape[0], *x.shape)
    # Sequential imaginary-axis pushes keep the existing per-frequency memory bound.
    def push(d):
        return jax.lax.cond(jnp.any(d != 0), lambda: jax.jvp(smooth, (x,), (d,))[1],
                            lambda: jnp.zeros_like(x))

    smooth_columns = jax.lax.map(push, dx)
    gap_columns = None
    if update_w:
        gap_columns = jnp.concatenate([
            (dx[:, s, None, no:]-dx[:, s, :no, None]).reshape(dx.shape[0], -1)
            for s, no in enumerate(counts)], axis=1)
    poles = jnp.stack([_pole_columns(x[s], dx[:, s], v["b_mp"], state, gap_columns,
                                     weights[s], width)
                       for s, v in enumerate(vertices)], axis=1)
    return (smooth_columns-poles).reshape(directions.shape)
