"""Small-system checks for the full spin-resolved RO-G0W0 pole oracle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse
from gradscf.gw import ro_gw_from_integrals
from gradscf.gw._ro_poles import _leading_groups, g0w0_poles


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
    ranked, branches = g0w0_poles(mo_energy=energy, mo_coeff=coeff, nocc=nocc,
                                  df_factors=factors, static=static, nbranches=3)
    np.testing.assert_allclose(result.mo_energy, ranked.mo_energy, atol=1e-12, rtol=0)
    assert branches.weights.shape == (2, 4, 3) and branches.valid.all()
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
            order = np.argsort(-weight)[:3]
            np.testing.assert_allclose(branches.energies[s, p], levels[order], atol=1e-11, rtol=0)
            np.testing.assert_allclose(branches.weights[s, p], weight[order], atol=1e-11, rtol=0)
            np.testing.assert_allclose(branches.runner_up_ratio[s, p],
                                       weight[order[1]] / weight[order[0]], atol=1e-11)
            np.testing.assert_allclose(branches.pole_gap[s, p],
                                       np.min(abs(bath - levels[order[0]])), atol=1e-11)
            np.testing.assert_allclose(branches.margin[s, p], weight[order[0]] - weight[order[1]],
                                       atol=1e-11, rtol=0)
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
    result, diagnostics = g0w0_poles(
        mo_energy=energy, mo_coeff=jnp.stack([jnp.eye(2)] * 2), nocc=(1, 1),
        df_factors=jnp.array([[[0., b], [b, 0.]]]), static=static, nbranches=2)
    np.testing.assert_allclose(diagnostics.weights[:, 0], .5, atol=1e-11, rtol=0)
    np.testing.assert_allclose(diagnostics.margin[:, 0], 0., atol=1e-11, rtol=0)
    np.testing.assert_allclose(diagnostics.runner_up_ratio[:, 0], 1., atol=1e-11)
    np.testing.assert_array_equal(diagnostics.valid, result.qp_branch_valid)
    np.testing.assert_allclose(result.qp_weight[:, 0], .5, atol=1e-11, rtol=0)
    assert not result.converged
    assert not result.qp_branch_valid[:, 0].any()


def test_degenerate_competitor_uses_group_weight_and_zero_padding():
    values = jnp.array([-.6, .2, .2, .4, 1.])
    groups = jnp.array([0, 1, 1, 2, 3])
    for split in (0., .12, .25):
        weights = jnp.array([.42, split, .35 - split, .23, 0.])
        totals = jnp.zeros_like(weights).at[groups].add(weights)
        e, z, sizes, margin = _leading_groups(values, weights, groups, totals, 4)
        np.testing.assert_allclose(e, [-.6, .2, .4, np.nan], atol=1e-14)
        np.testing.assert_allclose(z, [.42, .35, .23, 0.], atol=1e-14)
        np.testing.assert_array_equal(sizes, [1, 2, 1, 0])
        np.testing.assert_allclose(margin, .07, atol=1e-14)


def test_ro_branch_reporting_preserves_qp_response():
    h = jnp.diag(jnp.array([-.65, -.17, .5]))
    f = jnp.stack([h, h])
    factors = jnp.array([[[.3, .1, .2], [.1, .2, .15], [.2, .15, .25]]])

    def run(scale, count):
        return ro_gw_from_integrals(f, h, scale * factors, ncore=1, nopen=1,
                                    frequency="poles", nbranches=count)

    default = run(1., 0)
    assert default.branches is None
    ranked = jax.jit(lambda x: run(x, 3))(1.)
    assert ranked.branches.valid.all()
    np.testing.assert_allclose(ranked.branches.energies[..., 0], default.qp_energy, atol=1e-11)
    np.testing.assert_allclose(ranked.branches.weights[..., 0], default.gw.qp_weight, atol=1e-11)
    derivatives = [jax.grad(lambda x: run(x, count).response_f0[0, 0])(1.) for count in (0, 3)]
    assert abs(derivatives[0]) > 1e-6
    np.testing.assert_allclose(*derivatives, atol=1e-11, rtol=0.)
    for count in (1, -2, True, 2.5, 1025):
        with pytest.raises(ValueError, match="nbranches"):
            run(1., count)
    with pytest.raises(ValueError, match="nbranches"):
        ro_gw_from_integrals(f, h, factors, ncore=1, nopen=1, nbranches=2)


@pytest.mark.parametrize("nopen,spins", [(1, {1}), (2, {0, 2})])
def test_all_alpha_references_have_no_cv_correction(nopen, spins):
    h = jnp.diag(jnp.array([-.8, -.35, .18, .6]))
    f = jnp.stack([h, h])
    b = jnp.arange(16, dtype=h.dtype).reshape(4, 4) * .003
    result = ro_gw_from_integrals(f, h, (b + b.T)[None, :, :], ncore=0, nopen=nopen,
                                  frequency="poles", nbranches=2)
    assert result.branches.valid.all()
    selected = bse.xbse(result)
    screened = bse.xbse(result, kernel="screened")
    if nopen == 1:
        original = np.asarray(result.qp_energy).copy()
        constrained = bse.xbse(result, one_electron="exact")
        np.testing.assert_allclose(constrained.sectors[1].e, jnp.diag(h) - h[0, 0],
                                   atol=1.e-12, rtol=0.)
        assert np.max(abs(selected.sectors[1].e - constrained.sectors[1].e)) > 1.e-6
        np.testing.assert_array_equal(result.qp_energy, original)
    else:
        with pytest.raises(ValueError, match="one electron"):
            bse.xbse(result, one_electron="exact")
    assert set(selected.sectors) == spins
    for spin in spins:
        np.testing.assert_allclose(selected.sectors[spin].e, screened.sectors[spin].e,
                                   atol=1.e-12, rtol=0.)


def test_bound_pole_oracle_before_dense_assembly():
    for n, max_memory, reason in ((16, None, "dimension"), (4, 1.e-4, "budget")):
        energy = jnp.tile(jnp.arange(n, dtype=float), (2, 1))
        with pytest.raises(ValueError, match=reason):
            g0w0_poles(mo_energy=energy, mo_coeff=jnp.stack([jnp.eye(n)] * 2),
                       nocc=(n // 2, n // 2), df_factors=jnp.ones((1, n, n)),
                       static=energy, max_memory=max_memory)
