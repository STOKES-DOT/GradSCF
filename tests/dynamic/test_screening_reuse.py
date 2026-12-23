"""Moving static BSE and CD inverses must follow the current geometry."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, dynamic, gto, scf
from gradscf.gw import _ri_panel as ri
from gradscf.gw.screened import build_static_screening, solve_static_screening
from gradscf.solvers import EigenSolverConfig, LinearSolverConfig
from gradscf_tools.gw_response import MolecularGW, _screening_anchor


def _problem(spin=False):
    rng = np.random.default_rng(118)
    v, dv = jnp.asarray(rng.normal(size=(2, 2, 13, 4, 4))*.035)
    e = jnp.array([[-.9, -.25, .2, .7], [-.8, -.2, .3, .65]])
    b = jnp.asarray(rng.normal(size=(13, 3))).at[:, 1].set(0.)

    def build(t, inverse=None):
        x = v + t*dv
        l = x + x.swapaxes(-1, -2)
        energies = e + t*e**2
        occ, vir = ((0, 1), (0,)), ((2, 3), (1, 2, 3))
        if not spin:
            energies, l, occ, vir = energies[0], l[0], occ[0], vir[0]
        return build_static_screening(energies, l, occupied=occ, virtual=vir,
                                      numerical_inverse=inverse)

    return build, b


@pytest.mark.parametrize("spin", [False, True])
def test_refinement_repair_and_live_derivatives(spin):
    build, rhs = _problem(spin)
    origin = jnp.zeros((2, 3))
    anchor = _screening_anchor(build(0.), origin, None)

    def objective(t, old):
        state = build(t, old)
        value = solve_static_screening(state, rhs*(1+t))
        return (value.solution**2).sum()

    def derivatives(t, old):
        return jax.jvp(jax.value_and_grad(lambda x: objective(x, old)), (t,), (1.,))

    evaluate = jax.jit(derivatives)
    reference = evaluate(.0001, None)
    # A stopped guess has no effect on any derivative. A zero or corrupted
    # guess must trigger the checked direct repair in both AD directions.
    for inv in (anchor[1], jnp.zeros_like(anchor[1]), jnp.full_like(anchor[1], jnp.nan)):
        actual = evaluate(.0001, inv)
        np.testing.assert_allclose(actual, reference, atol=3.e-9, rtol=1.e-9)
    adjoint = jax.grad(objective, argnums=1)(.0001, anchor[1])
    np.testing.assert_array_equal(adjoint, 0.)
    state = build(.0001, anchor[1])
    assert state.dielectric is None and state.cholesky is None
    x = solve_static_screening(state, rhs)
    assert x.converged
    np.testing.assert_allclose(state.operator().apply(x.solution), rhs, atol=1.e-11)
    np.testing.assert_array_equal(x.solution[:, 1], 0.)
    nearby = _screening_anchor(state, origin+.001, anchor)
    np.testing.assert_array_equal(nearby[0], origin)
    displaced = _screening_anchor(state, origin+.03, nearby)
    np.testing.assert_allclose(displaced[0], origin+.03)
    np.testing.assert_allclose(state.operator().apply(displaced[1]), jnp.eye(13), atol=5.e-14)


def test_recycled_cd_keeps_current_gap_vertices_and_eta():
    rng = np.random.default_rng(64)
    b = jnp.asarray(rng.normal(size=(10, 1, 3))*.08)
    e = jnp.array([-.53, .1, .4, .6])
    w = jnp.array([0., .35, .63])
    rhs = jnp.asarray(rng.normal(size=(3, 10, 2)))
    old = ri.prepare_ri_panel(((e, b, 2.),), .01).inverse

    def objective(t, previous):
        channels = ((e+t*e**2, b*(1+t), 2.),)
        panel = ri.prepare_ri_panel(channels, .003 + .01*t, inverse=previous)
        return ri.ri_action(panel, w+t, rhs).real.sum()

    value_grad = jax.jit(jax.value_and_grad(objective))
    cold = value_grad(.003, None)
    for previous in (old, jnp.zeros_like(old)):
        np.testing.assert_allclose(value_grad(.003, previous), cold, atol=1.e-9, rtol=1.e-9)


def test_ri_bse_moving_trajectory_keeps_screening_response():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 2.75", charge=1, basis="sto-3g", unit="Bohr")
    mf = scf.RHF(mol, init_guess="hcore", conv_tol=1.e-13, conv_tol_grad=1.e-11,
                 conv_tol_density=1.e-11, max_cycle=100).run()
    source = MolecularGW(mf, method="evgw0", auxbasis="weigend", eta=.001, max_cycle=80,
                         conv_tol=1.e-10, forward="scf", frequency="poles")
    cfg = bse.BSEConfig(tda=False)
    with pytest.raises(ValueError, match="direct RI"):
        dynamic.molecular(source, states=(1, 2), reuse_screening=True,
                          config=bse.BSEConfig(screening_config=LinearSolverConfig()))
    with pytest.raises(ValueError, match="warm_start"):
        dynamic.molecular(source, states=(1, 2), config=cfg, reuse_screening=True, warm_start=False)

    def call(reuse):
        model = dynamic.molecular(source, states=(1, 2), config=cfg, reuse_screening=reuse,
                                  solver=EigenSolverConfig(method="dense", atol=1.e-10))
        def path(q, p):
            return dynamic.trajectory(model, q, p, mass=1836.15, dt=.1, steps=3,
                                      initial_state=1, key=jax.random.key(31), method="local")
        return jax.jit(path)(model.coordinates, jnp.array([[1.,0.,0.],[0.,0.,0.],[-1.,0.,0.]]))

    fresh, recycled = call(False), call(True)
    assert fresh.valid.all() and recycled.valid.all()
    for field in ("energy", "surface_energies", "position", "momentum", "probabilities"):
        np.testing.assert_allclose(getattr(recycled, field), getattr(fresh, field), atol=2.e-10, rtol=0.)
    np.testing.assert_array_equal(recycled.target, fresh.target)
