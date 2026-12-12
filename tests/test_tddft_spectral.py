"""Full TDDFT energy derivatives at fixed real RPA reference points."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import EigenSolverConfig, solve_stable_rpa
from gradscf.tddft import RPAEnergyResponse


def _blocks(t):
    # The first pair splits linearly. B varies separately and mixes in the
    # negative-frequency sector even for an isolated, purely diagonal root.
    a = jnp.diag(jnp.array([1., 1., 1.6, 2.]))
    b = jnp.diag(jnp.array([.2, .2, -.1, .3]))
    da = jnp.array([[.1, .2, 0., .1], [.2, -.1, .3, 0.],
                    [0., .3, -.2, .1], [.1, 0., .1, .05]])
    db = jnp.array([[.2, 0., -.2, 0.], [0., -.1, 0., .3],
                    [-.2, 0., .2, 0.], [0., .3, 0., .1]])
    return a + t*da + t**2*b, b + t*db


def _values(response, t, order=2):
    a, b = _blocks(t)
    x, y = jnp.split(response.rows, 2, axis=1)
    applied = jnp.concatenate([x@a + y@b, -x@b - y@a], axis=1)
    return response.local_energies(applied, order=order)


def _exact(weights, t):
    a, b = map(np.asarray, _blocks(t))
    w = np.linalg.eigvals(np.block([[a, b], [-b, -a]]))
    return weights @ np.sort(w.real)[len(a):]


@pytest.fixture(scope="module")
def spectrum():
    return solve_stable_rpa(*_blocks(0.), config=EigenSolverConfig(
        method="dense", nroots=4, atol=1e-11))


def test_multi_target_first_and_second_derivatives(spectrum):
    assert not np.any(spectrum.response_valid)
    weights = np.array([[.5, .5, 0., 0.], [.1, .1, 0., -.6]])
    model = RPAEnergyResponse.from_result(spectrum, weights)
    np.testing.assert_array_equal(model.indices, [0, 1, 3])
    assert model.rows.shape == (3, 8)
    np.testing.assert_array_equal(model.weights, weights[:, [0, 1, 3]])
    np.testing.assert_allclose(model.energies, _exact(weights, 0.), atol=1e-13, rtol=0)

    @jax.jit
    def evaluate(response):
        slope = jax.jacrev(_values, argnums=1)
        (grad, hvp) = jax.jvp(lambda t: slope(response, t), (0.,), (1.,))
        first = jax.jvp(lambda t: _values(response, t, order=1), (0.,), (1.,))[1]
        return _values(response, 0.), first, grad, hvp

    value, first, grad, hvp = evaluate(model)
    step = 2e-4
    left, center, right = (_exact(weights, t) for t in (-step, 0., step))
    np.testing.assert_allclose(value, center, atol=2e-13, rtol=0)
    np.testing.assert_allclose(first, grad, atol=2e-13, rtol=0)
    np.testing.assert_allclose(grad, (right-left)/(2*step), atol=2e-8, rtol=0)
    np.testing.assert_allclose(hvp, (left+right-2*center)/step**2, atol=4e-7, rtol=0)

    # Rotate an exact cluster, also switching to the restricted X/Y convention.
    rotation = np.eye(4)
    rotation[:2, :2] = [[.6, -.8], [.8, .6]]
    other = RPAEnergyResponse.from_spectrum(
        spectrum.values, spectrum.x @ rotation / np.sqrt(2), spectrum.y @ rotation / np.sqrt(2),
        weights, stable=True, converged=True, residual_norms=spectrum.residual_norms)
    np.testing.assert_allclose(evaluate(other), (value, first, grad, hvp), atol=2e-13, rtol=0)


def test_nonzero_b_negative_partner_and_nonleading_subset():
    model = RPAEnergyResponse.from_matrices(*_blocks(0.), [[0., 0., 1.]])
    np.testing.assert_array_equal(model.indices, [2])

    def objective(t):
        x, y = jnp.split(model.rows, 2, axis=1)
        a, b = _blocks(0.)
        b = b.at[2, 2].add(t)
        applied = jnp.concatenate([x@a + y@b, -x@b - y@a], axis=1)
        return model.local_energies(applied)[0]

    expected = -(1.6**2)/(1.6**2-.1**2)**1.5
    np.testing.assert_allclose(jax.grad(jax.grad(objective))(0.), expected, atol=1e-12, rtol=0)


def test_near_cluster_uses_residuals_and_requires_equal_weights(spectrum):
    reordered = spectrum._replace(values=spectrum.values.at[0].add(1e-14))
    RPAEnergyResponse.from_result(reordered, [[.5, .5]])
    changed = spectrum._replace(
        values=spectrum.values.at[1].add(3e-8),
        residual_norms=jnp.array([1.1e-8, 1.1e-8, 0., 0.]))
    with pytest.raises(ValueError, match="equal"):
        RPAEnergyResponse.from_result(changed, [[1., 0.]])
    model = RPAEnergyResponse.from_result(changed, [[.5, .5]])
    assert np.all(np.isfinite(jax.jacrev(_values, argnums=1)(model, 0.)))


@pytest.mark.parametrize("w", [[[1.]], [[.4, .6]], [[.5, .5], [0., 1.]]])
def test_cannot_select_or_cut_a_degenerate_pair(spectrum, w):
    with pytest.raises(ValueError, match="equal"):
        RPAEnergyResponse.from_result(spectrum, w)


def test_invalid_anchor_input_and_contract(spectrum):
    def build(**kwargs):
        return RPAEnergyResponse.from_result(spectrum._replace(**kwargs), [[.5, .5]])

    with pytest.raises(ValueError, match="complete"):
        build(x=spectrum.x[:, :3], y=spectrum.y[:, :3])
    with pytest.raises(ValueError, match="stable"):
        build(stable=False)
    with pytest.raises(ValueError, match="converged"):
        build(converged=jnp.array([True, True, True, False]))
    with pytest.raises(ValueError, match="residual"):
        build(residual_norms=jnp.array([0., 0., 1e-3, 0.]))
    with pytest.raises(ValueError, match="metric"):
        build(x=2*spectrum.x)
    with pytest.raises(ValueError, match="positive"):
        build(values=spectrum.values.at[0].set(-1.))
    for weights in ([[0., 0.]], [[np.nan, np.nan]], [[1.] * 5]):
        with pytest.raises(ValueError, match="weights"):
            RPAEnergyResponse.from_result(spectrum, weights)
    model = build()
    with pytest.raises(ValueError, match="order"):
        _values(model, 0., order=3)
    with pytest.raises(ValueError, match="shape"):
        model.local_energies(model.rows[:1])
