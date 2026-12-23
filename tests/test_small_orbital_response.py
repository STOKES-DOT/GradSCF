"""Tiny moving HF angle solves against the original GMRES response, in FP64."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf.scf import orbital_optimization as orbital
from gradscf.solvers.linear import implicit
from gradscf_tools.molecular_response import MolecularEnergy


@pytest.fixture
def methods(monkeypatch):
    observed = []
    original = implicit.checked_linear_solve

    def record(operator, rhs, **options):
        observed.append(options["config"].method)
        return original(operator, rhs, **options)

    monkeypatch.setattr(implicit, "checked_linear_solve", record)
    return observed


@pytest.mark.parametrize("spin,backend", [(0, "direct"), (1, "direct"), (0, "full")])
def test_small_stationary_response_matches_gmres(spin, backend, methods):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", unit="Bohr",
                charge=1-spin, spin=spin, basis="sto-3g" if spin else "3-21g")
    mf = (scf.UHF if spin else scf.RHF)(
        mol, init_guess="hcore", conv_tol=1.e-12, conv_tol_grad=1.e-10,
        conv_tol_density=1.e-11, max_cycle=120).run()
    ref = MolecularEnergy(mf, forward="reference", jk_backend=backend)
    minimize = orbital.minimize_uks_from_integrals if spin else orbital.minimize_roks_from_integrals
    direction = jnp.zeros_like(ref.coordinates).at[2, 0].set(1.)

    def response(t, moving):
        # Exercise the internal GPU policy on the CPU reference kernels too.
        state = minimize(**ref.inputs(ref.coordinates + t*direction), mo_coeff=ref.coefficients,
                         mo_occ=ref.occupations, max_iterations=0, max_memory=32.,
                         differentiation=ref.differentiation, _moving_scf=moving)
        return state.density_matrix[0, 0, 0]

    def bundle(t, moving):
        return jax.jvp(jax.value_and_grad(lambda s: response(s, moving)), (t,), (1.,))

    expected = jax.jit(lambda t: bundle(t, False))(0.)
    assert "gmres" in methods
    methods.clear()
    actual = jax.jit(lambda t: bundle(t, True))(0.)
    assert methods and set(methods) == {"direct"}
    assert abs(float(actual[0][1])) > 1.e-8
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual[0][1], actual[1][0], atol=1.e-10)
    np.testing.assert_allclose(actual, expected, rtol=2.e-7, atol=2.e-9)


@pytest.mark.parametrize("n,tight,expected", [(9, False, "direct"), (10, False, "gmres"),
                                             (9, True, "gmres")])
def test_rotation_limit_and_tight_budget(n, tight, expected, methods, monkeypatch):
    if tight:
        # Reject just the optional direct plan. GMRES must still use its own budget.
        from gradscf.solvers import memory
        plan = memory.plan_linear

        def restrict(size, dtype, config, maximum, **options):
            if config.method == "direct":
                assert options["operator_min_bytes"] > size**2 * 8
                raise ValueError("Linear solver minimum exceeds the memory budget")
            return plan(size, dtype, config, maximum, **options)

        monkeypatch.setattr(memory, "plan_linear", restrict)

    def density(t):
        h = jnp.diag(jnp.arange(n, dtype=float)).at[0, 1].set(t).at[1, 0].set(t)
        result = orbital.minimize_roks_from_integrals(
            overlap=jnp.eye(n), hcore=h, eri=jnp.zeros((n,)*4), nuclear_repulsion=0.,
            ao=jnp.zeros((0, n)), ao_deriv1=jnp.zeros((4, 0, n)), grid_weights=jnp.zeros(0),
            mo_coeff=jnp.eye(n), mo_occ=np.eye(1, n).repeat(2, axis=0),
            max_iterations=0, _moving_scf=True, max_memory=16.)
        return result.density_matrix[0, 0, 1]

    derivative = jax.jit(jax.grad(density))
    np.testing.assert_allclose(derivative(0.), -1., atol=2.e-12)
    assert methods and set(methods) == {expected}
    assert not jnp.isfinite(derivative(.1))  # Unconverged seeds remain invalid.
