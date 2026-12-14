"""Column-tiled Coulomb-metric solves retain full-rank checks and RI response."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.molecular import density_fitting as df


def test_whitening_budget_includes_both_full_tables_and_panel_scratch(monkeypatch):
    q = 8
    monkeypatch.setattr(df, "_RI_PANEL_BYTES", 8*q*5)
    assert df._whitening_width(q, 5, 8) == 5
    assert df.ri_whitening_workspace_bytes(q, 5) == 8*q*(4*q + 4*5)
    assert df._whitening_width(q, 11, 8) == 4
    assert df.ri_whitening_workspace_bytes(q, 11) == 8*q*(4*q + 2*11 + 4*4)


@pytest.mark.parametrize("shape", [(7, 21), (7, 3, 5)])
def test_tiled_metric_value_gradient_and_hvp(monkeypatch, shape):
    # Exercise the CUDA panel implementation on CPU too, including overlap
    # where the last panel meets the end of the packed or flattened MO table.
    rng = np.random.default_rng(553)
    q, columns = shape[0], int(np.prod(shape[1:]))
    monkeypatch.setattr(df, "_RI_PANEL_BYTES", 8*q*4)
    width = df._whitening_width(q, columns, 8)
    assert width < columns and columns % width
    tiled = partial(df._whiten_panels, width=width)
    monkeypatch.setattr(df, "_whiten_solve", tiled)
    matrix = rng.normal(size=(q, q))
    inputs = jnp.asarray(matrix @ matrix.T + np.eye(q)), jnp.asarray(rng.normal(size=shape))
    tangent = tuple(jnp.asarray(.03*rng.normal(size=x.shape)) for x in inputs)

    def evaluate(fn):
        def objective(values):
            data = fn(*values)
            return jnp.sin(data).sum(), data
        return jax.jit(lambda x, dx: jax.jvp(
            jax.value_and_grad(objective, has_aux=True), (x,), (dx,)))(inputs, tangent)

    def direct(metric, three):
        lower = jnp.linalg.cholesky(metric)
        return jax.scipy.linalg.solve_triangular(
            lower, three.reshape(q, -1), lower=True).reshape(shape)

    def blocked(metric, three):
        return df.AuxiliaryPlan._whiten_geometry(metric, three, 1.e-12)

    for x, y in zip(jax.tree.leaves(evaluate(blocked)), jax.tree.leaves(evaluate(direct)), strict=True):
        np.testing.assert_allclose(x, y, atol=2.e-11, rtol=2.e-11)
    invalid = inputs[0].at[-1, -1].set(-1.)
    with pytest.raises(ValueError, match="full-rank"):
        blocked(invalid, inputs[1])
    assert jnp.all(jnp.isnan(jax.jit(blocked)(invalid, inputs[1])))


def test_whitening_lowering_keeps_cpu_solve_and_limits_gpu_rhs(monkeypatch):
    # The unique shapes avoid any pre-existing cached compilation.
    q, cols = 11, 23
    monkeypatch.setattr(df, "_RI_PANEL_BYTES", 8*q*6)
    lower = jnp.eye(q)
    rhs = jnp.arange(q*cols, dtype=lower.dtype).reshape(q, cols)
    program = df._whiten_solve.lower(lower, rhs)
    hlo = program.as_text()
    assert ("stablehlo.while" in hlo) == (lower.device.platform == "gpu")
    np.testing.assert_array_equal(program.compile()(lower, rhs), rhs)
