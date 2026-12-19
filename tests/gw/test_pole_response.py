"""Implicit response with numerical molecular energy-block preconditioning."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import evgw_cd_restricted
from gradscf.gw._memory import GWExecutionPlan
from gradscf.gw._pole_response import _pole_rows, make_pole_inverse
from gradscf.gw.self_energy import sigma_residue_part
from gradscf.scf.autodiff import SCFDifferentiationConfig
from gradscf.solvers import LinearSolverConfig


@pytest.mark.parametrize("update_w", [False, True])
@pytest.mark.parametrize("iterative", [False, True])
def test_ordered_pole_block_and_frozen_rows(update_w, iterative):
    rng = np.random.default_rng(272)
    energy = jnp.array([-1.11, -.49, .05, .37, .75])
    targets, green = (4, 0, 3), (2, 3, 1, 4, 0)
    occ, vir = (1, 0), (4, 2)
    vertices = dict(b_ov=jnp.array(rng.normal(size=(4, 2, 2))*.17),
                    b_pm=jnp.array(rng.normal(size=(4, 3, 5))*.19),
                    b_mp=jnp.array(rng.normal(size=(4, 3, 5))*.19))
    fixed = None if update_w else energy * 1.13
    cfg = LinearSolverConfig(rtol=1e-11, atol=1e-13, restart=8) if iterative else None
    plan = GWExecutionPlan(100., 0, 0, 1, 1, retarded_config=cfg)
    kwargs = dict(targets=targets, green=green, occupied=occ, virtual=vir,
                  nocc=2, eta=.013, plan=plan, fixed_screen=fixed)

    def direct(e):
        spectrum = e if update_w else fixed
        pair = spectrum[jnp.array(occ)], spectrum[jnp.array(vir)]
        return jnp.stack([sigma_residue_part(
            e[p], e[jnp.array(green)], vertices["b_pm"][:, k], vertices["b_mp"][:, k],
            ((pair, vertices["b_ov"], 2.),), -.2, .013,
            wmn_static=jnp.zeros(5), occupation_sign=jnp.where(jnp.array(green) < 2, -1., 1.))
            .real for k, p in enumerate(targets)])

    expected = jax.jacfwd(direct)(energy)
    actual = _pole_rows(energy, vertices, **kwargs)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)
    pre = make_pole_inverse(energy, vertices, **kwargs)
    system = jnp.eye(5).at[jnp.array(targets)].add(-expected)
    x = jnp.asarray(rng.normal(size=5))
    np.testing.assert_allclose(system @ pre(x), x, atol=1e-10, rtol=1e-9)
    tx, = jax.linear_transpose(pre, x)(x)
    np.testing.assert_allclose(system.T @ tx, x, atol=1e-10, rtol=1e-9)


def test_ev_response_requires_explicit_implicit_mode_and_ri():
    inputs = dict(mo_energy=jnp.array([-.6, .4]), mo_coeff=jnp.eye(2), nocc=1,
                  fock_matrix=jnp.zeros((2, 2)), hcore_matrix=jnp.zeros((2, 2)),
                  density_matrix=jnp.diag(jnp.array([2., 0.])))
    with pytest.raises(TypeError, match="boolean"):
        evgw_cd_restricted(**inputs, response_preconditioner=1)
    with pytest.raises(ValueError, match="implicit"):
        evgw_cd_restricted(**inputs, response_preconditioner=True)
    with pytest.raises(ValueError, match="RI vertices"):
        evgw_cd_restricted(**inputs, response_preconditioner=True,
                           differentiation=SCFDifferentiationConfig())


@pytest.mark.parametrize("update_w,history", [(True, 4), (False, 0)])
def test_pole_preconditioner_preserves_live_implicit_response(update_w, history):
    rng = np.random.default_rng(287)
    b = jnp.asarray(rng.normal(size=(4, 4, 4))*.055)
    b = .5*(b + b.swapaxes(-2, -1))
    e = jnp.array([-.95, -.48, .30, .84])
    ad = SCFDifferentiationConfig(tolerance=1e-10, max_iter=30, restart=4)

    def energies(t, enabled):
        inputs = dict(mo_coeff=jnp.eye(4), mo_energy=e+t*.01*jnp.arange(4), nocc=2,
                      df_factors=b*(1+.05*t), fock_matrix=jnp.diag(e),
                      hcore_matrix=jnp.diag(e), density_matrix=jnp.diag(jnp.array([2.,2.,0.,0.])))
        return evgw_cd_restricted(
            **inputs, update_w=update_w, nw=12, eta=.02, tol=1.e-11, max_iter=70,
            diis_space=history, orbs=(0, 2, 3), differentiation=ad,
            response_preconditioner=enabled).mo_energy

    weights = jnp.array([.4, .2, -.3, .7])
    def measure(t, enabled):
        f = lambda x: energies(x, enabled)
        value, tangent = jax.jvp(f, (t,), (jnp.ones_like(t),))
        reverse = jax.grad(lambda v: weights @ f(v))(t)
        return value, tangent, reverse

    run = jax.jit(measure, static_argnums=1)
    ref = run(0., False)
    actual = run(0., True)
    for result, expected in zip(actual, ref):
        assert jnp.isfinite(result).all()
        np.testing.assert_allclose(result, expected, atol=1.e-10, rtol=1.e-8)
    np.testing.assert_allclose(weights @ actual[1], actual[2], atol=1e-10)
    step = 1.e-4
    f = jax.jit(lambda x: energies(x, False))
    fd = (f(step) - f(-step))/(2*step)
    np.testing.assert_allclose(actual[1], fd, atol=2e-8, rtol=1e-6)
