"""Small-system checks for the full spin-resolved RO-G0W0 pole oracle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw._ro_poles import g0w0_poles


def test_spin_poles_against_explicit_transition_eigenbasis():
    # H4-like dimensions and occupations. Use different pole frames and a
    # static HF diagonal distinct from the poles to expose wrong subtractions.
    rng = np.random.default_rng(1623)
    nocc = (3, 1)
    energy = np.array([[-.8, -.41, -.1, .55], [-.69, .21, .62, .74]])
    static = energy + .08 * rng.normal(size=energy.shape)
    factors = .12 * rng.normal(size=(5, 4, 4))
    factors += factors.swapaxes(1, 2)
    coeff = np.linalg.qr(rng.normal(size=(2, 4, 4)))[0]
    result = g0w0_poles(mo_energy=energy, mo_coeff=coeff, nocc=nocc,
                        df_factors=factors, static=static)
    assert result.converged and result.qp_computed_mask.all()
    assert np.max(abs(result.qp_residual)) < 1e-11

    # Explicit zero-broadening spin dRPA poles in orbital-pair space.
    v = factors.reshape(5, -1).T @ factors.reshape(5, -1)
    pairs = [(s, i, a) for s, no in enumerate(nocc) for i in range(no) for a in range(no, 4)]
    d = np.array([energy[s, a] - energy[s, i] for s, i, a in pairs])
    x = np.stack([np.kron(coeff[s, :, i], coeff[s, :, a]) for s, i, a in pairs], axis=1)
    weighted = x * np.sqrt(d)
    lam, y = np.linalg.eigh(np.diag(d**2) + 2 * weighted.T @ v @ weighted)
    omega = np.sqrt(lam)
    g = (v @ weighted @ y / np.sqrt(omega)).reshape(4, 4, -1)
    for s, no in enumerate(nocc):
        coupling = np.einsum("ip,jq,ijw->pqw", coeff[s], coeff[s], g)
        sign = np.where(np.arange(4) < no, -1., 1.)
        bath = (energy[s, :, None] + sign[:, None] * omega).ravel()
        for p in range(4):
            arrow = np.diag(np.r_[static[s, p], bath])
            arrow[0, 1:] = arrow[1:, 0] = coupling[p].ravel()
            levels, states = np.linalg.eigh(arrow)
            weight = states[0]**2
            np.testing.assert_allclose(result.mo_energy[s, p], levels[np.argmax(weight)], atol=1e-11, rtol=0)
            np.testing.assert_allclose(result.qp_weight[s, p], max(weight), atol=1e-11, rtol=0)


def test_isolated_qp_derivatives_with_degenerate_rpa_modes():
    # Equal virtual energies and duplicate spin channels give repeated RPA
    # frequencies. The selected QP and its weight are still well-defined.
    e = jnp.tile(jnp.array([-.7, .25, .25]), (2, 1))
    u = jnp.stack([jnp.eye(3)] * 2)
    b = jnp.array([[[.45, .22, .12], [.22, .34, .08], [.12, .08, .27]]])
    direction = jnp.array([[[.0, .05, -.1], [.05, .01, .04], [-.1, .04, .13]]])

    @jax.jit
    def objective(scale):
        result = g0w0_poles(mo_energy=e, mo_coeff=u, nocc=(1, 1),
                            df_factors=b + scale * direction, static=e)
        return result.mo_energy[0, 0] + .6 * result.qp_weight[0, 0]

    step = 1e-5
    fd = (objective(step) - objective(-step)) / (2 * step)
    assert abs(fd) > 1e-6
    tangent = jax.jvp(objective, (0.,), (1.,))[1]
    np.testing.assert_allclose(tangent, fd, rtol=2e-6, atol=2e-9)
    grad = jax.grad(objective)
    np.testing.assert_allclose(grad(0.), tangent, rtol=1e-10, atol=1e-12)
    curvature = jax.jvp(grad, (0.,), (1.,))[1]
    np.testing.assert_allclose(curvature, (grad(step)-grad(-step))/(2*step),
                               rtol=1e-6, atol=2e-9)


def test_equal_weight_dyson_branches_are_not_certified():
    # Couple only to the virtual orbital's bright RPA pole and put the
    # central level exactly on resonance to split its weight 50:50.
    b = .2
    energy = jnp.tile(jnp.array([-.5, .5]), (2, 1))
    static = energy.at[:, 0].set(.5 + jnp.sqrt(1 + 4 * b**2))
    result = g0w0_poles(mo_energy=energy, mo_coeff=jnp.stack([jnp.eye(2)] * 2),
                        nocc=(1, 1), df_factors=jnp.array([[[0., b], [b, 0.]]]), static=static)
    np.testing.assert_allclose(result.qp_weight[:, 0], .5, atol=1e-11, rtol=0)
    assert not result.converged
    assert not result.qp_branch_valid[:, 0].any()


def test_bound_pole_oracle_before_dense_assembly():
    for n, max_memory, reason in ((16, None, "dimension"), (4, 1.e-4, "budget")):
        energy = jnp.tile(jnp.arange(n, dtype=float), (2, 1))
        with pytest.raises(ValueError, match=reason):
            g0w0_poles(mo_energy=energy, mo_coeff=jnp.stack([jnp.eye(n)] * 2),
                       nocc=(n // 2, n // 2), df_factors=jnp.ones((1, n, n)),
                       static=energy, max_memory=max_memory)
