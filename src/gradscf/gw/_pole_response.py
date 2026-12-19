"""Numerical inverse for the resonant part of molecular CD response.

Only the preconditioner drops the smooth imaginary-axis and static terms.
The actual Jacobian, its transpose and their residuals use the full model.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .self_energy import _response_solve_one, _static_residue_weights


def pole_workspace_bytes(nmo, ntarget, transitions, naux, dtype):
    """Extra storage beyond the dielectric workspace for one pole at a time."""
    return np.dtype(dtype).itemsize * (
        8 * ntarget * nmo + 16 * nmo + 24 * transitions + 32 * naux)


def _transition_products(vertices, k, j, freq, gaps, eta, config):
    """Ordered four-center derivative with respect to the OV weights D.

    For P=(I-DV)^-1 D, dP=(I-DV)^-1 dD (I-VD)^-1. The VJP of the
    existing complex product applies both checked solves without assuming
    symmetric V or equal left/right vertices. JAX gives the bilinear
    cotangent for a real scalar output and complex input D.
    """
    from .conventional import product

    left = vertices["left_r"][k, :, j, None]
    right = vertices["right"][k, :, j, None]

    def scalar(d):
        return product(vertices["matrix"], d, left, right, config)[0].real

    d = 2 * (1/(freq+gaps+2j*eta) + 1/(gaps-freq))
    return jax.grad(scalar)(d.ravel()).reshape(gaps.shape)


def _pole_rows(energy, vertices, *, targets, green, occupied, virtual, nocc,
               eta, plan, fixed_screen=None):
    """Rows of d Re Sigma_res/dE with fixed integer occupations and masks.

    For real ordered vertices the dielectric is complex symmetric. With
    y_l,r = (I - Pi)^-1 b_l,r, the bilinear differential is y_l.T dPi y_r.
    One two-column solve supplies both the frequency and gap contractions.
    With g = E_i - E_a the weight is 2[(w+g+2i eta)^-1 + (g-w)^-1].
    Its w derivative takes the difference of the two inverse squares,
    while its g derivative takes their negative sum.
    """
    ov = vertices.get("b_ov")
    p, m, i, a = (jnp.asarray(indices, dtype=jnp.int32)
                  for indices in (targets, green, occupied, virtual))
    spectrum = energy if fixed_screen is None else fixed_screen
    pair = (spectrum[i], spectrum[a])
    gaps = pair[0][:, None] - pair[1][None, :]
    signs = jnp.where(m < nocc, -1., 1.)
    ef = .5 * (jnp.max(energy[:nocc]) + jnp.min(energy[nocc:]))
    if ov is not None:
        pm, mp = vertices["b_pm"], vertices["b_mp"]
        flat = ov.reshape(ov.shape[0], -1)

    def row(k):
        target = p[k]
        weights = _static_residue_weights(energy[target], energy[m], ef, signs)

        def add(j, accum):
            pole = m[j]
            delta = energy[pole] - energy[target]
            freq = jnp.abs(delta)
            if ov is None:
                # The OV derivative uses the checked single-pole solver
                # even when the real-axis evaluations run in panels.
                products = _transition_products(vertices, k, j, freq, gaps, eta,
                                                plan.screening_config)
            else:
                rhs = jnp.stack((pm[:, k, j], mp[:, k, j]), axis=1)
                screened = rhs + _response_solve_one(
                    freq, ((pair, ov, 2.),), eta, ov.shape[0], jnp.complex128,
                    False, right=rhs, config=plan.real_axis_config)
                # The contraction is bilinear, not sesquilinear. Keep the
                # potentially large real transition matrix in its original dtype.
                z = flat.T @ screened.real + 1j * (flat.T @ screened.imag)
                products = (z[:, 0] * z[:, 1]).reshape(gaps.shape)
            scale = 2 * weights[j]
            forward = 1 / (freq + gaps + 2j * eta)**2
            backward = 1 / (gaps - freq)**2
            slope = scale * jnp.sum((products * (backward - forward)).real)
            shift = jnp.where(delta >= 0, slope, -slope)
            accum = accum.at[pole].add(shift).at[target].add(-shift)
            if fixed_screen is None:
                gap_response = -scale * (products * (forward + backward)).real
                accum = accum.at[i].add(gap_response.sum(1))
                accum = accum.at[a].add(-gap_response.sum(0))
            return accum

        def visit(j, accum):
            return jax.lax.cond(weights[j] != 0, lambda x: add(j, x),
                                lambda x: x, accum)
        return jax.lax.fori_loop(0, m.size, visit, jnp.zeros_like(energy))

    return jax.lax.map(row, jnp.arange(p.size))


def make_pole_inverse(energy, vertices, *, targets, green, occupied, virtual,
                      nocc, eta, plan, fixed_screen=None, strength=1.):
    """Inverse action for identity minus strength times the pole Jacobian."""
    if not all(len(x) for x in (targets, green, occupied, virtual)):
        return lambda vector: vector
    energy, vertices, eta, fixed_screen = jax.tree.map(
        jax.lax.stop_gradient, (energy, vertices, eta, fixed_screen))
    rows = strength * _pole_rows(energy, vertices, targets=targets, green=green,
                      occupied=occupied, virtual=virtual, nocc=nocc,
                      eta=eta, plan=plan, fixed_screen=fixed_screen)
    indices = jnp.asarray(targets, dtype=jnp.int32)
    block = jnp.eye(indices.size, dtype=energy.dtype) - rows[:, indices]
    # Solve only for requested levels. Frozen rows are identity, while
    # their columns still affect the selected states and the adjoint.
    update = jnp.linalg.solve(block, rows)
    # A singular approximate inverse cannot certify a physical solution.
    # In this case leave GMRES unscaled and retain its exact residual test.
    update = jnp.where(jnp.all(jnp.isfinite(update)), update, 0.)
    return lambda vector: vector.at[indices].add(update @ vector)
