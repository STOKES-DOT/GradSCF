"""Real-axis products on an isolated, full molecular G/W spectrum."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import RetardedConfig, _memory, g0w0_cd_restricted
from gradscf.gw.screened import _inverse_dielectric_diagonal
from gradscf.solvers import LinearSolverConfig, solve_complex


def test_retarded_jacobi_and_transpose_with_one_krylov_step():
    # A complex diagonal system has an exact one-step Jacobi solve, including
    # the transpose in the doubled-real representation used by the VJP.
    diag = jnp.array([1.5+.1j, 12.+4j, .3-.7j])
    scale = _inverse_dielectric_diagonal([(jnp.eye(3), 1-diag)], False, diag.dtype)
    np.testing.assert_allclose(scale, 1/diag, atol=1e-14)
    cfg = LinearSolverConfig(restart=1, maxiter=1, rtol=1e-11)
    b = jnp.array([.1+.3j, .7+.8j, -.5j])

    def f(v):
        x = solve_complex(jnp.diag(v), b, inverse_diagonal=scale, config=cfg)
        return jnp.sum(jnp.abs(x.solution)**2)

    exact = lambda v: jnp.sum(jnp.abs(b / v)**2)
    result = jax.jit(jax.value_and_grad(f))(diag)
    for actual, expected in zip(result, jax.value_and_grad(exact)(diag)):
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-10)
    # A vanishing diagonal only disables the preconditioner for that row.
    fallback = _inverse_dielectric_diagonal([(jnp.eye(2), jnp.array([1., .5]))],
                                            False, jnp.complex128)
    np.testing.assert_allclose(fallback, [1., 2.])


def test_jacobi_tiles_and_memory_reservation():
    rng = np.random.default_rng(44)
    # Larger than one tile, with a partial tile and complex conjugation.
    b = jnp.asarray(rng.normal(size=(69, 10)) + 1j*rng.normal(size=(69, 10)))
    weights = jnp.linspace(.1, .3, 10) + .02j
    actual = _inverse_dielectric_diagonal([(b, weights)], True, b.dtype)
    expected = 1 / (1 - jnp.diag((b * weights) @ b.conj().T))
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-14)
    q, t = 1184, 8918
    def budget(jacobi):
        return _memory._plan_matrix_free(
            RetardedConfig(jacobi=jacobi), q, t, np.dtype("float64"), 200., 0, None)[1]
    overhead = budget(True) - budget(False)
    assert 0 < overhead < q * t * 8
    with pytest.raises(TypeError, match="jacobi"):
        RetardedConfig(jacobi="true")
    with pytest.raises(ValueError, match="GMRES"):
        RetardedConfig(method="direct")


@pytest.mark.parametrize("iterative", [False, True])
def test_shared_own_poles_preserve_fixed_frequency_slopes_and_response(monkeypatch, iterative):
    # Four distinct levels, two nonzero transfer frequencies, asymmetric
    # ordered vertices and permuted G and QP selectors. No tolerance binning.
    energy = jnp.array([-.91, -.44, .28, .73])
    rng = np.random.default_rng(21)
    factors = jnp.asarray(.09*rng.normal(size=(5,4,4)))
    cfg = RetardedConfig(rtol=1.e-11, restart=10) if iterative else None
    order = (1, 3, 0, 2)
    original = _memory.plan_gw

    def scalar(*args, **kwargs):
        plan = original(*args, **kwargs)
        assert plan.shared_own_poles
        return replace(plan, shared_own_poles=False)

    def response(t):
        poles = energy + t*jnp.array([-.03, .01, .02, .013])
        out = g0w0_cd_restricted(
            mo_energy=energy, mo_energy_poles=poles, mo_coeff=jnp.eye(4),
            fock_matrix=jnp.diag(energy), hcore_matrix=jnp.diag(energy),
            density_matrix=jnp.diag(jnp.array([2.,2.,0.,0.])), nocc=2, nw=8,
            df_factors=factors*(1+.1*t), orbs=order, g_orbitals=order,
            retarded_config=cfg, eta=.02, evaluate_only=True)
        return out.qp_residual, out.sigma_qp, out.qp_weight

    actual = jax.jit(response)(0.)
    loss = lambda t: jnp.sum(response(t)[0])
    value, grad = jax.jit(jax.value_and_grad(loss))(0.)
    monkeypatch.setattr(_memory, "plan_gw", scalar)
    expected = response(0.)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=2e-11, rtol=1e-9)
    np.testing.assert_allclose(value, jnp.sum(expected[0]), atol=1e-11)
    step = 1.e-4
    fd = (loss(step)-loss(-step))/(2*step)
    np.testing.assert_allclose(grad, fd, atol=1e-9, rtol=1e-6)
