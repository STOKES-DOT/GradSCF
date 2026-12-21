"""CD-WAC numerical proposals and explicit fitted residuals in molecular GW."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradscf import gw
from test_gw_outer_response import _inputs, _open_shell_inputs, _AD


def arguments(spin, conventional=False):
    inputs = _open_shell_inputs() if spin else _inputs()
    if conventional:
        factors = inputs.pop("df_factors")
        inputs["eri"] = jnp.einsum("Qij,Qkl->ijkl", factors, factors)
    return inputs


def compare(result, exact, atol=1.e-9):
    assert result.converged and result.converged_mask.all()
    for field in ("mo_energy", "qp_weight", "sigma_qp"):
        np.testing.assert_allclose(getattr(result, field), getattr(exact, field),
                                   atol=atol, rtol=1.e-8, equal_nan=True)


@pytest.mark.parametrize("spin, conventional", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("verify", [False, True])
def test_graphical(spin, conventional, verify):
    inputs = arguments(spin, conventional)
    inputs.pop("max_iter")
    inputs.pop("tol")
    driver = gw.g0w0_cd_unrestricted if spin else gw.g0w0_cd_restricted
    options = dict(qp_tol=1.e-10, qp_scan=gw.QPScan(half_width=.4, points=401))
    plain = driver(**inputs, **options)
    wac = gw.WAC(n_imag=6, n_real=6, verify=verify, batch_size=3, refine=2)
    result = driver(**inputs, **options, wac=wac)
    assert result.wac == wac and plain.wac is None
    compare(result, plain)


@pytest.mark.parametrize("spin, update, verify, conventional", [
    (False, False, True, False), (False, True, False, False),
    (True, False, False, True), (True, True, True, False)])
def test_eigenvalue(spin, update, verify, conventional):
    inputs = arguments(spin, conventional)
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    options = dict(update_w=update, ev_solver="adaptive", differentiation=_AD)
    model = gw.WAC(n_imag=6, n_real=6, verify=verify, steps=2)
    result = driver(**inputs, **options, wac=model)
    assert result.wac == model
    compare(result, driver(**inputs, **options))


@pytest.mark.parametrize("method, verify, spin", [
    ("g0w0", True, False), ("g0w0", False, True),
    ("evgw0", False, False), ("evgw", True, True), ("evgw", False, False)])
def test_wac_implicit_derivatives(method, verify, spin):
    inp = arguments(spin)
    factors = inp.pop("df_factors")
    fit = gw.WAC(n_imag=5, n_real=4, steps=2, verify=verify)
    if method == "g0w0":
        inp.pop("max_iter")
        inp.pop("tol")
        inp.update(qp_solver="newton", qp_tol=1.e-11)
        driver = gw.g0w0_cd_unrestricted if spin else gw.g0w0_cd_restricted
    else:
        inp.update(update_w=method == "evgw", differentiation=_AD, ev_solver="adaptive")
        driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted

    def energy(t):
        result = driver(**inp, df_factors=(1+t)*factors, wac=fit)
        return jnp.sum(result.mo_energy**2)

    h = 1.e-4
    value = jax.jit(energy)
    fd = (value(h)-value(-h))/(2*h)
    jvp = jax.jit(lambda x: jax.jvp(energy, (x,), (1.,))[1])(0.)
    vjp = jax.jit(jax.grad(energy))(0.)
    np.testing.assert_allclose(jvp, fd, rtol=1.e-5, atol=1.e-8)
    np.testing.assert_allclose(jvp, vjp, rtol=1.e-7, atol=1.e-10)


def test_unverified_repairs_outside_window_and_subset_orbitals():
    inp = arguments(False)
    inp.pop("max_iter")
    inp.pop("tol")
    cfg = gw.WAC(n_imag=2, n_real=2, max_frequency=.00001, verify=False)
    kw = dict(inp, orbs=(1,), qp_solver="newton", qp_tol=1.e-10)
    compare(gw.g0w0_cd_restricted(**kw, wac=cfg), gw.g0w0_cd_restricted(**kw))


def test_verified_warm_start_does_not_build_or_move_a_fit(monkeypatch):
    from gradscf.gw import _wac
    data = arguments(False)
    control = gw.WAC()
    def unexpected(*args, **kw):
        raise AssertionError("A verified continuation must not build a fresh WAC seed")
    monkeypatch.setattr(_wac, "build", unexpected)
    for adaptive in ("standard", "adaptive"):
        result = gw.evgw_cd_restricted(**data, initial_guess=data["mo_energy"],
            update_w=False, wac=control, ev_solver=adaptive)
        assert result.converged and result.wac == control
    data.pop("max_iter")
    data.pop("tol")
    result = gw.g0w0_cd_restricted(**data, wac=control, qp_initial=data["mo_energy"])
    assert result.converged and result.wac == control
    evaluated = gw.g0w0_cd_restricted(**data, wac=control, evaluate_only=True)
    assert not evaluated.qp_computed_mask.any()


@pytest.mark.parametrize("conventional", [False, True])
def test_own_half_residue_uses_cd_one_sided_frequency_slope(conventional):
    data = arguments(False, conventional)
    data.pop("max_iter")
    data.pop("tol")
    kw = dict(data, eta=.1, evaluate_only=True)
    exact = gw.g0w0_cd_restricted(**kw)
    fit = gw.g0w0_cd_restricted(**kw, wac=gw.WAC(n_imag=4, n_real=3, verify=False))
    np.testing.assert_allclose(fit.sigma_qp, exact.sigma_qp, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(fit.qp_weight, exact.qp_weight, atol=1.e-12, rtol=0.)
