"""CD-WAC mode A must preserve orbital feedback and both ordered endpoints."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import qsgw
from gradscf.gw._wac import WAC
from gradscf.scf.autodiff import SCFDifferentiationConfig
from test_qsgw_conventional import _model
from test_qsgw_streaming import _inputs, _with_arrays, _full_reference, _array_shapes


def test_qsgw_wac_offdiagonal_and_eta_response():
    kw = _inputs(nw=5)
    fit = WAC(n_imag=8, n_real=6, verify=False)
    perturb = jnp.asarray(np.random.default_rng(77).normal(size=kw["b_mn"].shape))*.01
    shifts = jnp.array([.02, -.03, .01, -.02])
    weights = jnp.arange(1., 17.).reshape(4, 4)/16

    def potential(t, config):
        data = _with_arrays(kw, kw["mo_energy"]+t*shifts, kw["b_mn"]+t*perturb)
        return qsgw._static_self_energy(**dict(data, eta=.02+.01*t), wac=config)

    predicted = potential(0., fit)
    np.testing.assert_allclose(predicted, _full_reference(kw), atol=1.e-8, rtol=1.e-6)
    np.testing.assert_array_equal(predicted, predicted.T)
    loss = lambda t: jnp.sum(weights*potential(t, fit))
    tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (1.,))[1])(0.)
    reverse = jax.jit(jax.grad(loss))(0.)
    step = 1.e-4
    numeric = (loss(step)-loss(-step))/(2*step)
    np.testing.assert_allclose(reverse, tangent, atol=2.e-9, rtol=2.e-6)
    np.testing.assert_allclose(reverse, numeric, atol=2.e-8, rtol=2.e-5)


def test_qsgw_wac_reuses_screening_and_avoids_endpoint_cube():
    kw = _inputs(nw=5)
    wac = WAC(n_imag=8, n_real=6, verify=False)
    shapes = set(_array_shapes(jax.make_jaxpr(
        lambda e: qsgw._static_self_energy(**dict(kw, mo_energy=e), wac=wac))(kw["mo_energy"])))
    assert (14, 5, 5) in shapes
    assert not shapes.intersection({(14, 4, 4, 4), (4, 14, 4, 4), (4, 4, 4, 14)})
    with pytest.raises(ValueError, match="budget|memory"):
        qsgw._static_self_energy(**kw, wac=wac, max_memory=.02)


@pytest.mark.parametrize("conventional", [False, True])
def test_qsgw_wac_verifies_original_map_and_derivative(conventional):
    config = SCFDifferentiationConfig(tolerance=1e-10, max_iter=60)
    # An intentionally coarse fit makes a successful WAC endpoint alone
    # insufficient for claiming convergence of the physical CD equation.
    wac = WAC(n_imag=3, n_real=2, steps=2)
    weights = jnp.array([.2, -.15, .3, -.2, .4])

    def values(t, fit, implicit):
        kw, b, eri = _model(t)
        data = dict(eri=eri) if conventional else dict(df_factors=b)
        r = qsgw.qsgw_cd_restricted(**kw, **data, wac=fit, diis_space=5, damping=.25,
            differentiation=config if implicit else None)
        c = r.mo_coeff[:, :2]
        return jnp.append(r.mo_energy, (c@c.T)[0, 3])

    target = lambda t: weights @ values(t, wac, True)
    value, derivative = jax.jit(jax.value_and_grad(target))(0.)
    oracle = values(0., None, False)
    np.testing.assert_allclose(values(0., wac, False), oracle, atol=2.e-9, rtol=0)
    np.testing.assert_allclose(value, weights @ oracle, atol=2.e-9, rtol=0)
    step = 1.e-4
    fd = weights @ (values(step, None, False)-values(-step, None, False))/(2*step)
    np.testing.assert_allclose(derivative, fd, atol=2.e-8, rtol=2.e-6)


def test_refinement_and_exact_out_of_range_repair(monkeypatch):
    # Both active transfers are outside the user window. Their endpoint
    # rows must be evaluated directly even when a coarse fit is available.
    kw = _inputs()
    config = WAC(n_imag=4, n_real=3, refine=2, max_frequency=.5, batch_size=3, verify=False)
    reference = qsgw._static_self_energy(**kw)
    original = qsgw._response_solve_one
    calls = []

    def record(freq, *args, **kwargs):
        jax.debug.callback(lambda f: calls.append(complex(f)), freq, ordered=True)
        return original(freq, *args, **kwargs)

    monkeypatch.setattr(qsgw, "_response_solve_one", record)
    qsgw._static_self_energy_kernel.clear_cache()
    try:
        actual = qsgw._static_self_energy(**kw, wac=config)
        actual.block_until_ready()
        jax.effects_barrier()
        assert len(calls) == 1 + config.n_imag + config.n_real + config.refine + 2
        np.testing.assert_allclose(actual, reference, atol=2.e-12, rtol=0.)
    finally:
        qsgw._static_self_energy_kernel.clear_cache()


def test_qsgw_wac_gmres_reference_actions():
    from gradscf.solvers import LinearSolverConfig
    kw = _inputs(nw=5)
    wac = WAC(n_imag=8, n_real=6, verify=False)
    iterative = LinearSolverConfig(method="gmres", rtol=1.e-11, atol=1.e-13, restart=10, maxiter=30)
    actual = qsgw._static_self_energy(**kw, retarded_config=iterative, wac=wac)
    np.testing.assert_allclose(actual, _full_reference(kw), atol=1.e-8, rtol=1.e-6)


def test_qsgw_wac_unverified_fit_is_a_distinct_differentiable_equation():
    coarse = WAC(n_imag=3, n_real=2, verify=False)
    ad = SCFDifferentiationConfig(tolerance=1e-10, max_iter=60)

    def values(t, fit=coarse):
        kw, b, _ = _model(t)
        r = qsgw.qsgw_cd_restricted(**kw, df_factors=b, wac=fit,
                                     diis_space=5, damping=.25, differentiation=ad)
        return r.mo_energy

    fun = jax.jit(values)
    result, jvp = jax.jit(lambda t: jax.jvp(values, (t,), (1.,)))(0.)
    assert jnp.max(jnp.abs(result-values(0., None))) > 1.e-8
    fd = (fun(1.e-4)-fun(-1.e-4))/(2.e-4)
    np.testing.assert_allclose(jvp, fd, atol=3.e-8, rtol=2.e-6)


def test_bad_first_map_keeps_exact_diis_trajectory():
    kw, b, _ = _model()
    args = dict(**kw, df_factors=b, diis_space=5, damping=.25)
    options = WAC(n_imag=3, n_real=2, verify=True)
    histories = []
    for config in (None, options):
        trace = []
        qsgw.qsgw_cd_restricted(**args, wac=config,
                                _on_iteration=lambda **metrics: trace.append(float(metrics["residual_norm"])))
        histories.append(trace)
    np.testing.assert_allclose(histories[0], histories[1], atol=1.e-13, rtol=0.)


def test_trusted_mode_a_prediction_is_followed_by_exact_verification(monkeypatch):
    kw, b, _ = _model()
    original = qsgw._static_self_energy
    calls = []

    def note(**args):
        calls.append(args.get("wac") is not None)
        return original(**args)

    monkeypatch.setattr(qsgw, "_static_self_energy", note)
    wac = WAC(n_imag=8, n_real=6, steps=3, refine=2)
    result = qsgw.qsgw_cd_restricted(**kw, df_factors=b, wac=wac, diis_space=5, damping=.25)
    assert result.converged
    assert calls[:4] == [True, False, True, True]
    assert len(calls) > 4 and not any(calls[4:])


def test_two_level_system_does_not_reset_diis_for_empty_fit():
    from test_qsgw_diis import _inputs as two_level
    histories = []
    for wac in (None, WAC()):
        trace = []
        qsgw.qsgw_cd_restricted(**two_level(), wac=wac, diis_space=5,
                                _on_iteration=lambda **metrics: trace.append(float(metrics["residual_norm"])))
        histories.append(trace)
    np.testing.assert_array_equal(*histories)
