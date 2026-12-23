"""Compiled GW failure checks across independently solved trajectories."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw._continuation import continuation_seed
from gradscf.gw.outer_response import _on_failure, require_occupation_gap
from gradscf.gw.qp import _checked_trajectory


@pytest.mark.parametrize("jit", [False, True])
def test_gap_check_identifies_failed_geometry_and_does_not_break_ad(jit):
    def energy(x):
        require_occupation_gap(x, 1, "evGW")
        return jnp.sum(x**2)

    batch = jax.vmap(jax.value_and_grad(energy))
    if jit:
        batch = jax.jit(batch)
    levels = jnp.array([[-.4, .25], [-.3, .1], [-.2, .4]])
    energies, gradients = batch(levels)
    np.testing.assert_allclose(energies, jnp.sum(levels**2, axis=1))
    np.testing.assert_allclose(gradients, 2 * levels)
    with pytest.raises(Exception, match=r"evGW occupation gap .*residual -2.000e-01"):
        jax.block_until_ready(batch(levels.at[1, 1].set(-.5)))


def test_one_callback_only_for_the_first_invalid_record():
    calls = []

    def report(values, *, threshold):
        calls.append((float(values[0]), bool(values[1]), float(threshold)))

    def check(x):
        _on_failure(x > 0., report, (x, x < -2.), threshold=1.e-8)
        return x**2

    batch = jax.jit(jax.vmap(jax.vmap(check)))
    x = jnp.array([[1., 3.], [2., 4.]])
    jax.block_until_ready(batch(x))
    jax.effects_barrier()
    assert not calls
    jax.block_until_ready(batch(x.at[1].multiply(-1.)))
    jax.effects_barrier()
    assert calls == [(-2., False, 1.e-8)]


def test_batched_qp_jvp_retains_gradient_guard():
    def energy(x):
        return _checked_trajectory(x, x > 0.).sum()

    def derivative(x):
        return jax.jvp(energy, (x,), (jnp.ones_like(x),))[1]

    batch = jax.jit(jax.vmap(derivative))
    x = jnp.array([[.4, .3], [.7, .1]])
    np.testing.assert_allclose(batch(x), [2., 2.])
    with pytest.raises(Exception, match="QP not converged or branch ambiguous"):
        batch(x.at[1, 0].set(-.1)).block_until_ready()


def test_batched_continuation_reports_only_a_rejected_attempt():
    def run(slope):
        def correct(x, strength):
            return x, slope > 0, jnp.asarray(0.)

        return continuation_seed(jnp.zeros(1), correct, lambda x: jnp.full_like(x, slope),
                                 steps=2, tol=1.e-9, method="evGW")

    batch = jax.jit(jax.vmap(run))
    np.testing.assert_allclose(batch(jnp.array([1., 2.])), [[1.], [2.]])
    with pytest.raises(Exception, match="evGW continuation stopped .*QP slope check"):
        batch(jnp.array([1., -1.])).block_until_ready()
