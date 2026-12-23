"""Fixed-key trajectory blocks, reductions and molecular failure guards."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ci, dynamic, gto, scf
from gradscf.dynamic.electronic.molecular import _Point
from gradscf.dynamic.hopping.fssh import _finish_step
from gradscf.solvers import EigenSolverConfig


def _compare(reference, blocked, atol=2.e-12):
    for name, a, b in zip(reference._fields, reference, blocked, strict=True):
        if name in ("time", "hops", "frustrated", "valid"):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=atol, rtol=0.)


@pytest.mark.parametrize("method", ["local", "adiabatic"])
def test_mixed_ensemble_reuses_global_draws(method):
    model = dynamic.LVC.cone(.12526)
    packet = dynamic.Gaussian([-.36, .06], [16., 0.], [.075, .075])
    key = jax.random.key(51)

    def run(k, width):
        return dynamic.fssh(model, packet, ntraj=14, key=k, method=method, mass=1836.,
                            dt=.4, steps=160, initial_state=[.2, .8], trajectory_batch_size=width)

    reference = run(key, None)
    assert reference.valid.all() and reference.hops.sum() > 0
    # Check both the last short block and the fixed-size accumulator.
    _compare(reference, run(key, 4))
    _compare(reference, jax.jit(lambda k: run(k, 7))(key))


def test_stopped_trajectory_is_never_sent_to_a_batched_solve():
    calls = []

    class Packet:
        def sample(self, key, count):
            return 10.*jnp.arange(count)[:, None], jnp.ones((count, 1))

    class Window:
        def evaluate(self, q):
            jax.debug.callback(lambda x: calls.append(float(x)), q[0], ordered=True)
            valid = (q[0] < .05) | (q[0] > 5.)
            return dynamic.Surface(jnp.array([.1, .2]), jnp.zeros((2, 2, 1)),
                                   jnp.eye(2), jnp.eye(2), valid)

        def overlap(self, *args):
            return jnp.eye(2)

    result = jax.jit(lambda k: dynamic.fssh(Window(), Packet(), ntraj=5, key=k,
        mass=1., dt=.1, steps=3, method="local", trajectory_batch_size=2))(jax.random.key(0))
    jax.effects_barrier()
    expected = [0., .1] + [10.*i+.1*j for i in range(1, 5) for j in range(4)]
    np.testing.assert_allclose(sorted(calls), expected, atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(result.valid, [True, False, False, False])
    assert np.isnan(result.energy[1:]).all()


def test_dormant_lanes_do_not_request_unselected_couplings():
    calls = []
    frame = dynamic.Surface(jnp.array([.1, .2]), None, None, None, True)

    def finish(lane):
        def pair(i, j):
            jax.debug.callback(lambda x: calls.append(tuple(x.tolist())),
                               jnp.stack((lane, i, j)), ordered=True)
            # Lane two fails on the first kick while lane one continues.
            return jnp.where(lane == 2, jnp.nan, jnp.ones(1))
        point = _Point(frame, None, None, pair, None)
        return _finish_step(point, jnp.ones(1), 1., .1, 1, 0, lane != 0)

    _, _, switched, valid = jax.jit(jax.vmap(finish))(jnp.arange(3))
    jax.effects_barrier()
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_array_equal(switched, [False, True, False])
    assert (1, 1, 0) in calls and all(i == j for lane, i, j in calls if lane != 1)


def test_molecular_cis_reproduces_serial_ensemble():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 2.75", charge=1, basis="sto-3g", unit="Bohr")
    mf = scf.RHF(mol, init_guess="hcore", conv_tol=1.e-13, conv_tol_grad=1.e-11,
                 conv_tol_density=1.e-11, max_cycle=100).run()
    model = dynamic.molecular(ci.CIS(mf), states=(0, 1, 2),
                              solver=EigenSolverConfig(method="dense", atol=1.e-10))
    x = model.coordinates.ravel()
    packet = dynamic.Gaussian(x, jnp.zeros_like(x), jnp.full_like(x, .01))

    def run(k, width):
        return dynamic.fssh(model, packet, ntraj=3, key=k, method="local", mass=1836.15,
                            dt=.1, steps=2, initial_state=2, trajectory_batch_size=width)

    key = jax.random.key(31)
    reference = run(key, None)
    assert reference.valid.all()
    _compare(reference, jax.jit(lambda k: run(k, 2))(key), atol=1.e-9)


@pytest.mark.parametrize("size", [0, -1, 2.5, True])
def test_reject_nonpositive_or_noninteger_width(size):
    with pytest.raises(ValueError, match="trajectory_batch_size"):
        dynamic.fssh(None, None, key=jax.random.key(0), ntraj=3, mass=1., dt=.1,
                     steps=1, trajectory_batch_size=size)
