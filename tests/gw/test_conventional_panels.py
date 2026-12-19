"""Exact batched four-center CD with independent lane and parameter response."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import conventional
from gradscf.solvers import LinearSolverConfig
from test_conventional import model


@pytest.mark.parametrize("method", ["secular", "graphical"])
def test_batched_conventional_cd_and_derivatives(method):
    b, kw = model()
    def roots(t, batch):
        factors = b.at[0, 0, 2].add(t).at[0, 2, 0].add(t)
        result = gw.g0w0_cd_restricted(
            **kw, eri=jnp.einsum("Qij,Qkl->ijkl", factors, factors),
            eta=.007+.01*t, qp_solver=method, retarded_config=batch)
        return result.mo_energy[1:3], result.converged

    def check(batch):
        def value(t):
            return roots(t, batch)[0]
        result, ok = roots(0., batch)
        tangent = jax.jvp(value, (0.,), (1.,))[1]
        derivative = jax.grad(lambda t: value(t).sum())(0.)
        return result, ok, tangent, derivative

    baseline = jax.jit(lambda: check(None))()
    actual = jax.jit(lambda: check(gw.RetardedBatch(3)))()
    assert actual[1] and baseline[1]
    for a, ref in zip(actual, baseline):
        np.testing.assert_allclose(a, ref, rtol=1.e-8, atol=1.e-10)
    np.testing.assert_allclose(actual[2].sum(), actual[3], atol=1.e-10)


def test_equal_poles_reuse_does_not_merge_frequency_tangents():
    rng = np.random.default_rng(713)
    mat = jnp.array(rng.normal(size=(4, 4))*.03)
    gap = jnp.array([.4, .8, .85, .91])
    rhs = jnp.array(rng.normal(size=(3, 4, 1)))
    config = LinearSolverConfig(method="direct", rtol=1.e-11, atol=1.e-13)
    def solve(t, panel):
        w = jnp.array([.1, .1, .2])+t*jnp.array([.8, -.5, .4])
        v = mat*(1+t)
        if panel:
            return conventional.retarded_action(w, rhs, dict(gap=gap, matrix=v), .008, config)
        d = 2*(1/(w[:, None]-gap+.016j)-1/(w[:, None]+gap))
        return jnp.linalg.solve(jnp.eye(4)-d[:, :, None]*v, d[:, :, None]*rhs)
    def derivatives(panel):
        f = lambda t: jnp.sum(jnp.real(solve(t, panel)**2))
        return f(0.), jax.grad(f)(0.), jax.grad(jax.grad(f))(0.)
    np.testing.assert_allclose(derivatives(True), derivatives(False), rtol=1.e-10, atol=1.e-10)


def test_panel_rejects_a_singular_dielectric():
    gap = jnp.array([1.])
    # D(w=0)=-4, V=-1/4. The original linear system is inconsistent.
    solution = conventional.retarded_action(jnp.zeros(1), jnp.ones((1,1,1)),
        dict(gap=gap, matrix=jnp.array([[-.25]])), 0., LinearSolverConfig(method="direct"))
    assert not np.isfinite(solution).any()
