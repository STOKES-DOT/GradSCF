"""Static sparse-IR transforms against analytic finite-temperature poles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("beta", 0),
        ("wmax", np.inf),
        ("eps", 1),
        ("eps", np.nan),
        ("auxiliary_block", 0),
        ("orbital_block", 1.5),
    ],
)
def test_sparse_ir_grid_rejects_invalid_settings(key, value):
    from gradscf.gw.sparse_ir import build_sparse_ir_grid

    options = dict(beta=20.0, wmax=6.0, eps=1e-8)
    options[key] = value
    with pytest.raises(ValueError, match=key):
        build_sparse_ir_grid(**options)


@pytest.fixture(scope="module")
def sparse_grid():
    pytest.importorskip("sparse_ir")
    from gradscf.gw.sparse_ir import build_sparse_ir_grid

    return build_sparse_ir_grid(beta=20.0, wmax=6.0, eps=1e-9, auxiliary_block=2, orbital_block=3)


def test_sparse_ir_grid_symmetries_and_jit_transform(sparse_grid):
    grid = sparse_grid
    np.testing.assert_array_equal(grid.fermion[:grid.nw], -grid.fermion[grid.nw:][::-1])
    assert grid.boson[0] == 0.0
    assert np.all(np.diff(grid.boson) > 0.0)
    assert (grid.auxiliary_block, grid.orbital_block) == (2, 3)
    assert np.all(np.abs(grid.fermion_parity) == 1)
    np.testing.assert_allclose(grid.eval_f_beta_minus_tau_b,
                               grid.eval_f_tau_b * grid.fermion_parity, atol=1e-11)

    energy = 0.65
    def reconstruct(ir, e):
        samples = 1 / (1j * ir.fermion - e)
        coefficients = (ir.fit_f_iw @ samples).real
        return ir.eval_f_tau @ coefficients, ir.eval_f_beta @ coefficients

    def expected(e, tau):
        return -jnp.exp(-tau * e) * jax.nn.sigmoid(grid.beta * e)

    observed, boundary = jax.jit(reconstruct)(grid, energy)
    np.testing.assert_allclose(observed, expected(energy, grid.tau_f), atol=2e-9)
    np.testing.assert_allclose(boundary, expected(energy, grid.beta), atol=2e-9)
    derivative = jax.jvp(lambda e: reconstruct(grid, e)[0], (energy,), (1.0,))[1]
    analytic = jax.jvp(lambda e: expected(e, grid.tau_f), (energy,), (1.0,))[1]
    np.testing.assert_allclose(derivative, analytic, atol=2e-8)


def test_boson_transforms_reconstruct_thermal_and_dynamic_terms(sparse_grid):
    grid = sparse_grid
    omega = 0.8
    beta = grid.beta

    def analytic_time(tau):
        return ((jnp.exp(-omega * tau) + jnp.exp(-omega * (beta - tau)))
                / (2 * omega * -jnp.expm1(-beta * omega))) + 0.17 / beta

    expected_iw = 1 / (grid.boson**2 + omega**2) + 0.17 * (grid.boson == 0.0)
    reconstructed_iw = grid.eval_b_iw @ (grid.fit_b_tau @ analytic_time(grid.tau_b))
    from_frequency = grid.fit_b_iw @ expected_iw
    np.testing.assert_allclose(reconstructed_iw, expected_iw, atol=2e-9)
    np.testing.assert_allclose(grid.eval_b_tau_f @ from_frequency, analytic_time(grid.tau_f), atol=2e-9)
    np.testing.assert_allclose(grid.eval_b_zero @ from_frequency, analytic_time(0.0), atol=2e-9)


def test_sparse_ir_fit_rejects_rank_deficiency():
    from gradscf.gw.sparse_ir import _checked_fit

    with pytest.raises(ValueError, match="rank or conditioning"):
        _checked_fit(np.array([[1., 1.], [2., 2.], [3., 3.]]))
