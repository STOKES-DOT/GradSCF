"""FP64 regressions for the real paired Davidson projection and residuals."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers.eigen import rpa


@pytest.mark.parametrize("n", [23, 1024, 1031])
def test_paired_pencil_matches_explicit_projection_without_wide_basis(n):
    v, w, u1, u2 = np.random.default_rng(911).normal(size=(4, n, 5)) / np.sqrt(n)
    basis = np.block([[v, w], [w, v]])
    action = np.block([[u1, u2], [u2, u1]])
    metric = np.repeat([1., -1.], n)
    h, j = rpa._projected_pencil(v, w, u1, u2)
    expected = basis.T @ action
    np.testing.assert_allclose(h, (expected+expected.T)*.5, atol=2e-13, rtol=0)
    np.testing.assert_allclose(j, basis.T @ (metric[:, None] * basis), atol=2e-13, rtol=0)
    graph = jax.make_jaxpr(rpa._projected_pencil)(v, w, u1, u2).jaxpr
    assert all(out.aval.shape not in ((2*n, 10), (10, 2*n))
               for equation in graph.eqns for out in equation.outvars)


def _problem(t):
    d = jnp.arange(8, dtype=jnp.float64)
    a = jnp.diag(.6 + .4*d + .1*t)
    b = jnp.diag(.03 + .002*d)
    coupling = jnp.diag(.04 + .001*d[1:], 1)
    return a + coupling + coupling.T, b + t*(coupling + coupling.T)


def _solve(t, reuse, callback=None):
    a, b = _problem(t)

    def vind(rows):
        x, y = jnp.split(rows, 2, axis=-1)
        return jnp.concatenate([x @ a + y @ b, -(x @ b + y @ a)], axis=1)

    return rpa.implicit_differential_davidson_lowest_tdhf(
        vind, nroots=2, size=8, diag=jnp.diag(a), max_subspace=5, max_iter=60,
        tol=1e-10, reuse_linear_action=reuse, workload_callback=callback,
    )


def test_linear_reuse_skips_repeated_actions_across_restarts():
    events = []
    expected = _solve(.2, False)
    actual = jax.jit(lambda t: _solve(t, True, events.append))(.2)
    jax.block_until_ready(actual)
    jax.effects_barrier()
    assert bool(actual[3]) and bool(expected[3])
    np.testing.assert_allclose(actual[0], expected[0], atol=2e-11, rtol=0)
    a, b = map(np.asarray, _problem(.2))
    exact = np.linalg.eigvals(np.block([[a, b], [-b, -a]]))
    np.testing.assert_allclose(actual[0], np.sort(exact[exact > 0])[:2], atol=2e-11, rtol=0)
    actions = [e["purpose"] for e in events if e["event"] == "apply_end"]
    assert any(e["event"] == "reuse" and e["purpose"] == "restart" for e in events)
    assert "restart" not in actions and actions[-1] == "implicit_metric"
    assert actions.count("residual") < sum(e["event"] == "iteration" for e in events)
    assert max(events[-1]["residual_norms"]) <= 1e-10


def test_out_of_span_restart_forces_fresh_actions(monkeypatch):
    original = rpa._restart_projection
    def invalid(*args):
        cp, cm, _ = original(*args)
        return cp * jnp.nan, cm, jnp.asarray(1.)

    monkeypatch.setattr(rpa, "_restart_projection", invalid)
    events = []
    result = jax.jit(lambda t: _solve(t, True, events.append))(.2)
    jax.block_until_ready(result)
    jax.effects_barrier()
    assert bool(result[3])
    assert any(e["event"] == "apply_end" and e["purpose"] == "restart" for e in events)
    assert not any(e["event"] == "reuse" for e in events)
    np.testing.assert_allclose(result[0], _solve(.2, False)[0], atol=2e-11, rtol=0)


def test_reused_actions_keep_weighted_jvp_and_vjp():
    def loss(t):
        return jnp.dot(jnp.array([.75, -.2]), _solve(t, True)[0])

    tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,))[1])(.2)
    gradient = jax.jit(jax.grad(loss))(.2)
    fd = (loss(.20001) - loss(.19999)) / .00002
    np.testing.assert_allclose(gradient, tangent, atol=1e-11, rtol=0)
    np.testing.assert_allclose(gradient, fd, atol=2e-8, rtol=0)


def test_false_cached_convergence_fails_true_residual_and_derivatives():
    # Deliberately violate linearity. The initial Y=0 action is unaffected,
    # so only a fresh action on the Ritz pair detects the invalid candidate.
    def solve(t):
        def vind(rows):
            x, y = rows[:, :1], rows[:, 1:]
            return jnp.concatenate([t*x+.2*y + y*y, -(.2*x+t*y)], axis=1)

        return rpa.implicit_differential_davidson_lowest_tdhf(
            vind, nroots=1, size=1, diag=jnp.ones(1), max_iter=1,
            tol=1e-10, reuse_linear_action=True,
        )

    assert not bool(solve(1.)[3])
    energy = lambda t: solve(t)[0][0]
    assert jnp.isnan(jax.jvp(energy, (1.,), (1.,))[1])
    assert jnp.isnan(jax.grad(energy)(1.))


def test_tight_residual_keeps_small_independent_preconditioned_correction():
    # Residual is 1.2e-9 Ha. Dividing by the 20 Ha gap leaves an
    # independent column of norm 6e-11, below the old absolute cutoff.
    a = jnp.array([[.6, 1.2e-9], [1.2e-9, 20.6]])

    def apply(rows):
        return jnp.concatenate([rows[:, :2] @ a, -(rows[:, 2:] @ a)], axis=1)

    omega, x, y, ok = rpa.implicit_differential_davidson_lowest_tdhf(
        apply, nroots=1, size=2, diag=jnp.diag(a), max_iter=5,
        tol=1e-10, reuse_linear_action=True)
    assert ok
    v = jnp.concatenate([x.T, y.T], axis=1)
    assert jnp.max(jnp.linalg.norm(apply(v) - omega[:, None]*v, axis=1)) < 1.e-10
