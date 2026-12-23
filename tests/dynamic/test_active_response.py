"""Sparse endpoint pullbacks and velocity-projected molecular responses."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dynamic
from gradscf.dynamic.electronic import MolecularModel
from gradscf.dynamic.electronic.molecular import _Point
from gradscf.dynamic.hopping.fssh import _finish_step
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac


def test_only_requested_force_and_direction_are_executed():
    calls = []
    gradients = jnp.array([[[.2], [1.]], [[1.], [-.4]]])
    frame = dynamic.Surface(jnp.array([0., 1.]), None, None, None, True)

    def pair(i, j):
        jax.debug.callback(lambda x: calls.append(tuple(x.tolist())), jnp.stack((i, j)), ordered=True)
        return gradients[i, j]

    point = _Point(frame, None, None, pair, None)

    @jax.jit
    def finish(p, attempt):
        return _finish_step(point, jnp.array([p]), 1., .2, 0, 1, attempt)

    for p, attempt, expected in ((2., False, [(0, 0)]),
                                 (.5, True, [(0, 0), (0, 1)]),
                                 (2., True, [(0, 0), (0, 1), (1, 1)])):
        calls.clear()
        momentum, force, switched, ok = finish(p, attempt)
        jax.effects_barrier()
        assert ok and calls == expected
        assert bool(switched) == (len(expected) == 3)
        np.testing.assert_allclose(force, .4 if switched else -.2)
        np.testing.assert_allclose(.5*momentum**2 + switched, .5*(p-.02)**2, atol=2.e-14)


def _rotating_problem(rpa):
    basis = nac.OrbitalBasis(lambda l, r: jnp.eye(5), 1)

    def build(r):
        x = r[0, 0]
        c, s = jnp.cos(2.*x), jnp.sin(2.*x)
        u = jnp.eye(4).at[:2, :2].set(jnp.array([[c, -s], [s, c]]))
        a = (u * jnp.array([.2, .26 + .02*x, .6, .8])) @ u.T
        b = .01*jnp.eye(4) if rpa else None
        return nac.Operators(a, b, reference_energy=.05*x**2, orbitals=jnp.eye(5))

    return nac.Problem(jnp.zeros((1, 3)), build, "rpa" if rpa else "tda", basis=basis)


@pytest.mark.parametrize("method,rpa", [("local", False), ("adiabatic", True)])
def test_active_matches_full_response_through_switches(method, rpa):
    # Nonuniform motion probes distinct incoming and outgoing velocities.
    model = MolecularModel(_rotating_problem(rpa), (1, 2, 3),
                           EigenSolverConfig(method="dense"), 1.e-8, None)
    q = model.coordinates.ravel()
    p = jnp.array([2., 0., 0.])
    point = model._point(q)
    assert point.frame.gradient is None
    g = model.evaluate(q).gradient
    for i, j in ((0, 0), (1, 0), (0, 2), (2, 2)):
        np.testing.assert_allclose(point.pair(i, j), g[i, j], atol=1.e-13)
    np.testing.assert_allclose(point.along(p), g @ p, atol=1.e-13)

    def run(m):
        return dynamic.trajectory(m, q, p, mass=1., dt=.1, steps=12, method=method,
                                  electronic_substeps=3, initial_state=1, key=jax.random.key(31))

    full = run(replace(model, response="full", warm_start=False, batch_size=2))
    active = run(model)
    assert active.valid.all() and active.hopped.any()
    for name in ("valid", "target", "active", "frustrated", "hopped"):
        np.testing.assert_array_equal(getattr(active, name), getattr(full, name))
    for name in ("position", "momentum", "energy", "surface_energies", "probabilities", "amplitudes"):
        np.testing.assert_allclose(getattr(active, name), getattr(full, name), atol=2.e-12, rtol=0.)
    with pytest.raises(ValueError, match="response"):
        replace(model, response="unknown")


@pytest.mark.parametrize("bad_entry", [(0, 1), (0, 0)])
def test_failed_pullback_is_not_a_hopping_event(bad_entry):
    class Window:
        def evaluate(self, q):
            g = jnp.ones((2, 2, 1)).at[bad_entry].set(jnp.nan).at[bad_entry[::-1]].set(jnp.nan)
            return dynamic.Surface(jnp.array([.1, .2]), g, jnp.eye(2), jnp.eye(2), True)

        def overlap(self, *args):
            return jnp.array([[0., 1.], [1., 0.]])

    # The exact swap proposes a downhill hop. Either its direction or the
    # target force fails, so neither acceptance nor frustration is defined.
    result = dynamic.trajectory(Window(), [0.], [1.], mass=1., dt=.1, steps=2,
                                key=jax.random.key(3), initial_state=1, method="local")
    np.testing.assert_array_equal(result.valid, [True, False, False])
    assert not result.hopped.any() and not result.frustrated.any()
    assert np.all(result.target == -1) and np.isnan(result.probability[1:]).all()


@pytest.mark.parametrize("rpa", [False, True])
def test_one_overlap_transports_all_previous_roots(monkeypatch, rpa):
    from types import SimpleNamespace
    # Signed virtual permutation maps the old frame into the new one by M.T.
    m = jnp.eye(5)[:, [0, 2, 3, 1, 4]].at[:, 1].multiply(-1.)
    calls = []
    def cross(l, r):
        calls.append(1)
        return m

    problem = replace(_rotating_problem(rpa), basis=nac.OrbitalBasis(cross, 1))
    model = MolecularModel(problem, (1, 3), EigenSolverConfig(atol=1.e-9), 1.e-8, None)
    q = model.coordinates.ravel()
    first = model._point(q)
    previous = SimpleNamespace(q=q, seed=first.seed, frame=first.frame)
    seed_blocks = jnp.split(first.seed[1], 2 if rpa else 1)
    expected = jnp.concatenate([m[1:, 1:].T @ block for block in seed_blocks])
    assert expected.shape[1] == 3  # include the intermediate, unobserved state

    solve = nac._solve
    def checked(*args, initial_vectors=None):
        np.testing.assert_allclose(initial_vectors, expected, atol=1.e-13)
        return solve(*args, initial_vectors=initial_vectors)

    monkeypatch.setattr(nac, "_solve", checked)
    next_point = model._point(q.at[0].add(.001), previous)
    assert calls == [1] and next_point.frame.valid
    assert next_point.overlap.shape == (2, 2)
