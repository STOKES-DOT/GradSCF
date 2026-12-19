"""Count actual evaluations in the shared DIIS numerical loop."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers.nonlinear.iterate import NonlinearConfig, solve_nonlinear


def _solver(calls, *, space=3, start=2):
    cfg = NonlinearConfig(maxiter=6, diis_space=space, diis_start=start,
                          record_history=True, damping=.2, residual_tol=1.e-15)
    seed = jnp.array([.65, 1.3])

    def residual(x):
        jax.debug.callback(lambda y: calls.append(np.asarray(y)), x, ordered=True)
        return x*x-jnp.array([1.6, 2.])

    @jax.jit
    def run(carry=None, stop=None):
        return solve_nonlinear(residual, seed, config=cfg, observable=jnp.sum,
                               update=lambda x, rx: x-.2*rx, _carry=carry, _stop=stop)

    return run


@pytest.mark.parametrize("space,start,cost", [(1, 1, 7), (3, 10, 7), (3, 4, 10), (3, 2, 12)])
def test_residual_per_trial_and_actual_extrapolation(space, start, cost):
    calls = []
    run = _solver(calls, space=space, start=start)
    result, history = jax.block_until_ready(run())
    jax.effects_barrier()
    assert result.iterations == 6
    assert len(calls) == cost
    # Each history row records the accepted iterate, never the input to DIIS.
    selected = np.cumsum([1+int(space > 1 and k >= max(start, 2)) for k in range(1, 7)])
    accepted = np.asarray(calls)[selected]
    np.testing.assert_allclose(history[:, 0], accepted.sum(1), atol=1.e-13, rtol=0.)
    expected = np.max(np.abs(accepted**2-np.array([1.6, 2.])), axis=1)
    np.testing.assert_allclose(history[:, 2], expected, atol=1.e-13, rtol=0.)
    np.testing.assert_array_equal(result.solution, accepted[-1])


def test_checkpoint_reuses_monitors_and_reconstructs_only_the_live_residual():
    calls = []
    run = _solver(calls)
    state, _ = jax.block_until_ready(run(None, 3))
    jax.effects_barrier()
    assert len(calls) == 6
    calls.clear()
    untouched, _ = jax.block_until_ready(run(state, 3))
    jax.effects_barrier()
    assert not calls
    resumed, _ = jax.block_until_ready(run(untouched, 6))
    jax.effects_barrier()
    # A checkpoint stores only the post-DIIS residual norm.
    assert len(calls) == 1+2*3
    np.testing.assert_array_equal(calls[0], state.x)
    reference, _ = jax.block_until_ready(run(None, 6))
    assert len(resumed) == 10
    for a, b in zip(resumed, reference):
        np.testing.assert_array_equal(a, b)
