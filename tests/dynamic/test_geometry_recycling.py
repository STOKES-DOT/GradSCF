"""Davidson continuation across geometries with a changing transition operator."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dynamic
from gradscf.dynamic.electronic.molecular import _transport_guess
from gradscf.solvers import EigenSolverConfig, LinearSolverConfig
from gradscf.tools import nac


def _moving(rpa):
    n = 16
    basis = nac.OrbitalBasis(lambda l, r: jnp.eye(n + 1), 1)

    def build(r):
        x = r[0, 0]
        v = jnp.cos(jnp.arange(n) + x)
        a = jnp.diag(jnp.linspace(.2, 1., n)) + .025*jnp.outer(v, v)
        b = .02*jnp.eye(n) if rpa else None
        c, s = jnp.cos(x), jnp.sin(x)
        mo = jnp.eye(n+1).at[1:3, 1:3].set(jnp.array([[c, -s], [s, c]]))
        return nac.Operators(a, b, reference_energy=.12*x*x, orbitals=mo)

    problem = nac.Problem(jnp.zeros((1, 3)), build, "rpa" if rpa else "tda", basis=basis)
    config = EigenSolverConfig(atol=1.e-10, max_subspace=n, recycle_size=3)
    return dynamic.MolecularModel(problem, (1, 3), config, 1.e-8, None)


@pytest.mark.parametrize("rpa", [False, True])
def test_geometry_scan_transports_only_directions(monkeypatch, rpa):
    model = _moving(rpa)
    start = model.coordinates.ravel()
    first, state = jax.jit(model.evaluate_step)(start)
    assert first.valid and isinstance(state, dynamic.GeometrySeed)
    assert all(isinstance(x, jax.Array) for x in jax.tree.leaves(state))
    assert state.seed.vectors.shape == state.seed.search.shape == (32 if rpa else 16, 3)
    assert jnp.linalg.norm(state.seed.search) > .5
    assert not hasattr(state.seed, "images")

    m = jnp.eye(17)[:, [0, 2, 1, *range(3, 17)]].at[:, 1].multiply(-1.)
    for valid, scale in ((True, 1.), (False, 1.), (True, .1), (True, np.nan)):
        guess, search = _transport_guess(model.problem.basis, scale*m, state.seed, valid, rpa)
        for new, old in ((guess, state.seed.vectors), (search, state.seed.search)):
            expected = jnp.concatenate([m[1:, 1:].T @ x for x in jnp.split(old, 2 if rpa else 1)])
            np.testing.assert_allclose(new, expected if valid and scale == 1. else 0., atol=1.e-13)

    solve = nac._solve
    calls = []

    def checked(*args, **kwargs):
        if kwargs.get("initial_search") is not None:
            calls.append(kwargs["initial_search"].shape)
        return solve(*args, **kwargs)
    monkeypatch.setattr(nac, "_solve", checked)

    def step(seed, q):
        frame, seed = model.evaluate_step(q, seed)
        return seed, frame

    points = jnp.array([[.01, 0., 0.], [.03, 0., 0.], [.08, 0., 0.]])
    _, warm = jax.jit(lambda s: jax.lax.scan(step, s, points))(state)
    assert calls and all(shape == state.seed.search.shape for shape in calls)
    cold = replace(model, warm_start=False)
    reference, unused = jax.jit(jax.vmap(cold.evaluate_step))(points)
    assert unused is None and warm.valid.all() and reference.valid.all()
    np.testing.assert_allclose(warm.energies, reference.energies, atol=2.e-10, rtol=0.)
    # Independent solves may choose different eigenvector signs.
    sign = jnp.sign(jnp.sum(warm.vectors * reference.vectors, axis=1))
    gauge = sign[:, :, None, None] * sign[:, None, :, None]
    np.testing.assert_allclose(warm.gradient*gauge, reference.gradient, atol=2.e-9, rtol=0.)


@pytest.mark.parametrize("rpa", [False, True])
def test_nac_projector_with_davidson_search_and_block_gmres_matches_direct(rpa):
    model = _moving(rpa)
    probe = jnp.cos(jnp.arange(32 if rpa else 16))

    def projected(config, method):
        return nac.projector_jvp(model.problem, states=model.states, solver=config,
                                 linear=LinearSolverConfig(method=method, rtol=1.e-10, restart=20),
                                 probes=probe, direction=jnp.array([[1., 0., 0.]]))

    warm = projected(model.solver, "block_gmres")
    cold = projected(EigenSolverConfig(method="dense", atol=1.e-10), "direct")
    assert warm.valid and cold.valid
    np.testing.assert_allclose(warm.projection, cold.projection, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(warm.tangent, cold.tangent, atol=2.e-8, rtol=0.)


@pytest.mark.parametrize("method,rpa", [("local", False), ("adiabatic", True)])
def test_fssh_search_recycling_matches_cold(method, rpa):
    model = _moving(rpa)
    def run(m):
        return dynamic.trajectory(m, m.coordinates.ravel(), jnp.array([1., 0., 0.]),
                                  mass=1., dt=.015, steps=3, method=method,
                                  initial_state=1, key=jax.random.key(37))

    warm = run(model)
    cold = run(replace(model, warm_start=False))
    assert warm.valid.all() and cold.valid.all()
    for name in ("position", "momentum", "surface_energies", "probabilities"):
        np.testing.assert_allclose(getattr(warm, name), getattr(cold, name), atol=2.e-9, rtol=0.)
