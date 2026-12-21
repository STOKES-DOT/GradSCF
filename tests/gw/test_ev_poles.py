"""Analytic evGW. The oracle builds the independent spin-summed dRPA spectrum."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from test_ev_spectral_width import _poles
from test_gw_outer_response import _inputs, _open_shell_inputs, _AD


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_analytic_endpoint_and_derivative(spin, update):
    data = _open_shell_inputs() if spin else _inputs()
    solve = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    b = data.pop("df_factors")
    opts = dict(frequency="poles", eta=.007, update_w=update, diis_space=5, differentiation=_AD)
    def run(t):
        return solve(**data, df_factors=b*(1+t), **opts)

    result = jax.jit(run)(0.)
    assert result.converged and result.qp_computed_mask.all()
    sigma, weight = _poles(dict(data, df_factors=b), np.asarray(result.mo_energy), update, .007)
    np.testing.assert_allclose(result.sigma_qp, sigma, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(result.qp_weight, weight, atol=1.e-11, rtol=0)
    assert abs(result.qp_residual).max()<data['tol']
    four = solve(**data, eri=jnp.einsum('Qij,Qkl->ijkl', b, b), **opts)
    np.testing.assert_allclose(four.mo_energy, result.mo_energy, atol=2.e-11, rtol=0)

    def loss(t):
        out = run(t)
        return jnp.sum(out.mo_energy**2+.012*out.qp_weight+.1*out.sigma_qp.imag)

    h = 1.e-4
    fd = (jax.jit(loss)(h)-jax.jit(loss)(-h))/(2*h)
    jvp = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,))[1])(0.)
    vjp = jax.jit(jax.grad(loss))(0.)
    np.testing.assert_allclose(jvp, vjp, atol=2.e-10, rtol=0)
    np.testing.assert_allclose(jvp, fd, atol=5.e-8, rtol=0)


def test_repeated_drpa_poles_keep_offdiagonal_response():
    from gradscf.gw._ev_poles import make_map
    from gradscf.gw._memory import GWExecutionPlan

    e = jnp.array([-.6, .4, .4])
    n = (0, 1, 2)
    pm = jnp.array([[[.1, .4, .1]], [[.15, .2, .3]]])
    def loss(t):
        ov = jnp.array([[[.2, t]], [[0., .2]]])
        data = dict(vertices=dict(b_ov=ov, b_mp=pm, b_pm=pm),
                    plan=GWExecutionPlan(100., 0, 0, 1, 1))
        sigma, slope = make_map(data, e, 1, (0,), n, (0,), (1, 2), True, .003)(e)
        return sigma.real[0]+.4*slope[0]
    h = 2.e-4
    value = jax.jit(loss)
    grad = jax.jit(jax.grad(loss))
    assert abs(grad(0.)) > 1.e-5
    np.testing.assert_allclose(grad(0.), (value(h)-value(-h))/(2*h), rtol=1.e-6, atol=1.e-9)
    hvp = jax.jit(lambda t: jax.jvp(jax.grad(loss), (t,), (1.,))[1])(0.)
    np.testing.assert_allclose(hvp, (grad(h)-grad(-h))/(2*h), rtol=1.e-6, atol=1.e-9)


@pytest.mark.parametrize("spin", [False, True])
def test_poles_preserve_frozen_energies_and_weight_response(spin):
    data = _open_shell_inputs() if spin else _inputs()
    solve = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    original = jnp.asarray(data.pop("mo_energy"))
    def run(t):
        e = original.at[..., 1].add(t)
        return solve(**data, mo_energy=e, orbs=(0,), eta=.002, frequency="poles",
                     ev_solver="adaptive", update_w=False, differentiation=_AD)
    out = jax.jit(run)(0.)
    np.testing.assert_array_equal(out.mo_energy[..., 1:], original[..., 1:])
    assert not out.qp_computed_mask[..., 1:].any()
    assert jnp.isnan(out.qp_weight[..., 1:]).all()
    assert out.pole_iterations > 0
    def loss(t):
        return jnp.sum(run(t).mo_energy[..., 0])
    h = 1.e-4
    value = jax.jit(loss)
    derivative = jax.jit(jax.grad(loss))(0.)
    np.testing.assert_allclose(derivative, (value(h)-value(-h))/(2*h), atol=1.e-8, rtol=0.)


def test_pole_selection_and_absent_screening():
    opts = dict(_inputs(), frequency="poles")
    for bad in [dict(eta=0.), dict(wac=gw.WAC()), dict(continuation_steps=2),
                dict(ev_solver="adaptive", drpa_rank=1)]:
        with pytest.raises(ValueError):
            gw.evgw_cd_restricted(**opts, **bad)
    out = gw.evgw_cd_restricted(**opts, screening_virtual=())
    np.testing.assert_array_equal(out.sigma_qp, 0.)
    np.testing.assert_array_equal(out.qp_weight, 1.)


@pytest.mark.parametrize("spin", [False, True])
def test_analytic_path_never_reserves_contour_panels(spin, monkeypatch):
    from gradscf.gw import _memory
    from importlib import import_module

    def forbid(*args, **kw):
        pytest.fail("pole-only calculation requested a quadrature grid or a CD batch")

    monkeypatch.setattr(_memory, "_plan_retarded_batch", forbid)
    monkeypatch.setattr(import_module('gradscf.gw.g0w0'), 'scaled_legendre_grid', forbid)
    data = _open_shell_inputs() if spin else _inputs()
    solve = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    out = solve(**data, frequency="poles", diis_space=8, retarded_config=gw.RetardedBatch(8))
    assert out.converged and out.nw is None


@pytest.mark.parametrize('spin', [False, True])
@pytest.mark.parametrize('update', [False, True])
def test_streamed_solver_matches_physical_map(monkeypatch, spin, update):
    from gradscf.gw import _adaptive
    data = _open_shell_inputs() if spin else _inputs()
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    options = dict(frequency="poles", eta=.004, update_w=update, damping=.3)
    exact = driver(**data, **options, diis_space=8)
    monkeypatch.setattr(_adaptive, '_stream_pairs', lambda *a: True)
    def solve(guess):
        return driver(**data, **options, initial_guess=guess, ev_solver='adaptive')
    for guess in (None, exact.mo_energy+.0002*jnp.arange(exact.mo_energy.shape[-1])):
        result = jax.jit(solve)(guess)
        assert result.converged
        np.testing.assert_allclose(result.mo_energy, exact.mo_energy, atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(result.qp_weight, exact.qp_weight, atol=2.e-10, rtol=0.)


@pytest.mark.parametrize("counts", [(2, 1), (2, 0), 2])
def test_pole_shift_response(counts):
    from gradscf.gw._ev_poles import _mode_response
    from gradscf.gw._spin_conventional import transition_gaps
    from gradscf.gw.poles import _transition_operator

    occ = counts if isinstance(counts, tuple) else (counts,)
    energies = jnp.array([[-.9, -.6, .1, .4], [-.3, .1, .2, .8]])[:len(occ)]
    gaps = transition_gaps(energies, occ)
    v = jnp.asarray(np.random.default_rng(9).normal(size=(4, gaps.size)))*.12
    def modes(x):
        op, _ = _transition_operator(transition_gaps(x, occ), v.T@v)
        lam, u = jnp.linalg.eigh(op)
        return jnp.sqrt(lam), u
    omega, u = modes(energies)
    got = _mode_response(u, omega, gaps, counts, 4)
    ref = jax.jacfwd(lambda e: modes(e)[0])(energies)
    np.testing.assert_allclose(got, ref.reshape(got.shape), atol=1.e-11, rtol=0.)
