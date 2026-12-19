"""Restricted four-center BSE with an exact auxiliary-factor oracle."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse
from gradscf.solvers import LinearSolverConfig


def _inputs():
    rng = np.random.default_rng(78)
    l = jnp.asarray(rng.normal(size=(7, 5, 5))*.08)
    l = (l+l.swapaxes(-1, -2))*.5
    e = jnp.array([-1.1, -.4, .2, .38, .90])
    d = jnp.asarray(rng.normal(size=(3, 5, 5))*.2)
    return e*1.2, e, l, (d+d.swapaxes(1, 2))*.5


def _eri(l):
    return jnp.einsum("Pij,Pkl->ijkl", l, l)


@pytest.mark.parametrize("singlet", [True, False])
@pytest.mark.parametrize("tda", [False, True])
@pytest.mark.parametrize("solver", ["dense", "davidson"])
def test_restricted_spectra_and_oscillators(singlet, tda, solver):
    qp, e, l, d = _inputs()
    space = bse.make_bse_space(5, 2, occupied=(1, 0), virtual=(4, 2, 3))
    screen = bse.make_bse_space(5, 2, occupied=(0,), virtual=(3, 2))
    cfg = bse.BSEConfig(nroots=2, solver=solver, singlet=singlet, tda=tda, conv_tol=1.e-10)
    expected = bse.run_bse(qp, e, l, space, screening_space=screen, config=cfg)
    actual = bse.run_bse(qp, e, None, space, mo_eri=_eri(l), screening_space=screen, config=cfg)
    assert actual.screening_valid and np.all(actual.converged & actual.response_valid)
    np.testing.assert_allclose(actual.excitation_energies, expected.excitation_energies,
                               atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(bse.oscillator_strengths(actual, d, space),
                               bse.oscillator_strengths(expected, d, space), atol=2.e-9, rtol=0.)


@pytest.mark.parametrize("iterative", [False, True])
def test_four_center_joint_spectral_and_optical_response(iterative):
    qp, e, l, d = _inputs()
    space = bse.make_bse_space(5, 2, virtual=(3,))
    linear = LinearSolverConfig(rtol=1.e-12, atol=1.e-14, restart=8) if iterative else None
    cfg = bse.BSEConfig(nroots=1, tda=False, solver="dense", screening_config=linear)

    def loss(t, conventional):
        moving = l*(1+.1*t)
        sol = bse.run_bse(qp*(1+.04*t), e*(1-.03*t),
                          None if conventional else moving, space,
                          mo_eri=_eri(moving) if conventional else None, config=cfg)
        return sol.excitation_energies[0]+bse.oscillator_strengths(sol, d*(1-.05*t), space)[0]

    actual = lambda x: loss(x, True)
    value, grad = jax.jit(jax.value_and_grad(actual))(0.)
    ref = jax.jit(jax.value_and_grad(lambda x: loss(x, False)))(0.)
    np.testing.assert_allclose((value, grad), ref, atol=2.e-10, rtol=0)
    np.testing.assert_allclose(jax.jvp(actual, (0.,), (1.,))[1], grad, atol=1.e-10)
    h = 1.e-4
    np.testing.assert_allclose((actual(h)-actual(-h))/(2*h), grad, atol=2.e-8, rtol=0)


def test_windows_masks_symmetry_budget_and_reference():
    qp, e, l, d = _inputs()
    eri = _eri(l)
    space = bse.make_bse_space(5, 2)
    empty = bse.make_bse_space(5, 2, occupied=())
    cfg = bse.BSEConfig(nroots=1, solver="dense")
    actual = bse.run_bse(qp, e, None, space, mo_eri=eri, screening_space=empty, config=cfg)
    expected = bse.run_bse(qp, e, l, space, screening_space=empty, config=cfg)
    assert actual.screening_valid and jnp.isinf(actual.min_screening_gap)
    np.testing.assert_allclose(actual.excitation_energies, expected.excitation_energies,
                               atol=1.e-12, rtol=0)
    bad = bse.run_bse(qp, e, None, space, mo_eri=eri.at[1, 2, 3, 4].add(.1), config=cfg)
    assert not bad.screening_valid and not bad.response_valid.any()
    gap = bse.run_bse(qp, e.at[2].set(e[1]), None, space, mo_eri=eri, config=cfg)
    assert not gap.screening_valid and not gap.converged.any()
    missing = jnp.array([True, True, True, False, True])
    coverage = bse.run_bse(qp, e, None, space, mo_eri=eri, qp_computed_mask=missing, config=cfg)
    assert coverage.screening_valid and not coverage.response_valid.any()
    with pytest.raises(ValueError, match="exactly one"):
        bse.run_bse(qp, e, l, space, mo_eri=eri, config=cfg)
    with pytest.raises(ValueError, match="max_factor_elements"):
        bse.run_bse(qp, e, None, space, mo_eri=eri, config=bse.BSEConfig(max_factor_elements=624))
    ref = bse.BSEReference(qp, e, None, 2, mo_eri=eri, dipole_mo=d)
    obj = bse.BSE(ref, nroots=1, solver="dense").run()
    assert obj.converged.all() and np.isfinite(obj.oscillator_strength()).all()


def test_screening_solver_limit_and_failed_solve():
    qp, e, l, _ = _inputs()
    space = bse.make_bse_space(5, 2)
    with pytest.raises(ValueError, match="max_dense"):
        linear = LinearSolverConfig(method="direct", max_dense=5)
        bse.run_bse(qp, e, None, space, mo_eri=_eri(l),
                    config=bse.BSEConfig(nroots=1, screening_config=linear))
    linear = LinearSolverConfig(rtol=1.e-13, restart=1, maxiter=1)
    result = bse.run_bse(qp, e, None, space, mo_eri=_eri(l),
                         config=bse.BSEConfig(nroots=1, screening_config=linear, solver="dense"))
    assert not result.screening_valid and not result.converged.any()
