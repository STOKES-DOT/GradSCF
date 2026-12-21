"""Verified WAC predictions for the paired periodic CD drivers."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _wac
from gradscf.gw.pbc import (evgw_cd_gamma, g0w0_cd_gamma,
                            g0w0_cd_gamma_unrestricted, g0w0_cd_kpoints)


def _toy(nk=1):
    path = Path(__file__).with_name("pbc") / "test_kpoint_invariants.py"
    spec = importlib.util.spec_from_file_location("periodic_wac_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = module._toy(nk=nk, paired=True)
    data["nw"] = 5
    return data


def _gamma():
    d = _toy()
    c = d["mo_coeff_k"][0]*jnp.exp(1j*jnp.array([.3, -.7]))
    return dict(inputs=d["inputs"], mo_energy=d["mo_energy_k"][0], mo_coeff=c,
                nocc=1, fock_matrix=d["fock_k"][0], hcore_matrix=d["hcore_k"][0],
                density_spin=d["density_spin"][:, 0], mesh=d["mesh"], nw=d["nw"])


def _config():
    return _wac.WAC(n_imag=4, n_real=3, refine=1, steps=2)


def test_gamma_verified_prediction_and_implicit_derivative(monkeypatch):
    data = _gamma()
    seen = []
    original = _wac.propose

    def record(*args, **kwargs):
        seen.append(kwargs["correction"] is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(_wac, "propose", record)

    def run(t, opt):
        energy = data["mo_energy"]+t*jnp.array([.02, -.01])
        return g0w0_cd_gamma(**dict(data, mo_energy=energy), fc=True, wac=opt).mo_energy

    ref = jax.jvp(lambda t: run(t, None), (0.,), (1.,))
    actual = jax.jvp(lambda t: run(t, _config()), (0.,), (1.,))
    assert seen == [True]
    np.testing.assert_allclose(actual, ref, atol=2.e-8, rtol=1.e-8)


def test_gamma_unrestricted_and_eigenvalue_iteration():
    data = _gamma()
    spin = dict(data, nocc=(1, 1), mo_energy=(data["mo_energy"],)*2,
                mo_coeff=(data["mo_coeff"], data["mo_coeff"].conj()),
                fock_matrix=(data["fock_matrix"],)*2)
    for driver, args in ((g0w0_cd_gamma_unrestricted, spin), (evgw_cd_gamma, dict(data, fc=False))):
        ref = driver(**args)
        actual = driver(**args, wac=_config())
        assert actual.converged and ref.converged
        np.testing.assert_allclose(actual.mo_energy, ref.mo_energy, atol=2.e-6, rtol=0.)
        assert np.max(abs(actual.qp_residual)) < 1.e-6


def test_kpoint_verified_predictions_preserve_q_weights_and_head():
    data = _toy(3)
    args = dict(data, fc=True, qp_kpoints=[2], orbs=[1])
    ref = g0w0_cd_kpoints(**args)
    actual = g0w0_cd_kpoints(**args, wac=_config())
    assert actual.converged and ref.converged
    np.testing.assert_array_equal(actual.qp_computed_mask, ref.qp_computed_mask)
    np.testing.assert_allclose(actual.mo_energy, ref.mo_energy, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(actual.qp_weight, ref.qp_weight, atol=2.e-9, rtol=0.)
    assert np.max(abs(actual.qp_residual)) < 2.e-8


def test_paired_wac_guards():
    with pytest.raises(ValueError, match="verify"):
        g0w0_cd_gamma(**_gamma(), wac=_wac.WAC(verify=False))
    with pytest.raises(ValueError, match="transition"):
        g0w0_cd_kpoints(**_toy(2), frequency="cd-wac", screening_backend="dense")
    with pytest.raises(ValueError, match="positive"):
        g0w0_cd_kpoints(**_toy(2), eta=0., wac=_config())


def test_nontrivial_head_and_wings_match_before_cd_polishing(monkeypatch):
    """A physical endpoint alone cannot reveal an incorrectly normalized seed."""
    from gradscf.gw.pbc import _paired_wac, krgw
    from gradscf.gw.self_energy import sigma_cd

    e = jnp.array([-.6, .3, .8])
    b = jnp.array(np.random.default_rng(125).normal(size=(6, 3, 3))*.06)
    b = b + b.transpose(0, 2, 1)
    phase = jnp.exp(1j*jnp.array([.22, -.33, .49]))
    b = b*phase[None, None, :]*phase.conj()[None, :, None]
    q0 = (jnp.array([[2.e-4+.1e-4j, -2.e-4j]]), jnp.array([.001, 0., 0.]), 130.)
    freq, weights = jnp.array([.1, .4, 2.]), jnp.array([.1, .5, .8])
    eta = .003
    transition, pairs, body, head, wings = krgw._gamma_screening(
        ((e, b[:, :1, 1:], 2.),), (b,), freq, q0)
    orbs = (2, 0)
    probe = jnp.array([.91, -.72])
    sign = jnp.array([-1., 1., 1.])

    def inspect(start, base, shared, stacked, frame, steps, radius, *, correction):
        return _wac.sigma(probe, shared, stacked, frame)+correction(probe)

    _paired_wac.predict.clear_cache()
    try:
        monkeypatch.setattr(_wac, "propose", inspect)
        predicted, = _paired_wac.gamma(_config(), transition, pairs, body, (e,), (1,),
            (e,), orbs, freq, weights, eta, q0=(q0, head, wings))
    finally:
        _paired_wac.predict.clear_cache()
    reference = []
    for p, z in zip(orbs, probe):
        ctx = dict(mo_energy=e, b_mp=pairs[0][:, :, p], channels=(), conjugate=True,
                   wmn_p=body[0][1:, :, p], wmn_static=body[0][0, :, p], p_index=p,
                   ef=-.15, eta=eta, freqs=freq, wts=weights, occupation_sign=sign,
                   transition=transition, q0=dict(qij=q0[0], q_abs=q0[1], volume=q0[2]),
                   del_w=head[1:]+wings[1:, p], del_w_static=head[0]+wings[0, p])
        reference.append(sigma_cd(z, ctx))
    np.testing.assert_allclose(predicted, reference, atol=1.e-10, rtol=1.e-9)


def _signed_model():
    path = Path(__file__).with_name("pbc") / "test_self_consistency.py"
    spec = importlib.util.spec_from_file_location("signed_source_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._model(scale=.4)


def test_signed_source_wac_preserves_both_lehmann_branches():
    from gradscf.gw.pbc import source, qsgw

    model = _signed_model()
    cache = source.build_correlation(model, model.energy, nw=5, eta=.003)
    hartree, exchange = source.hartree_exchange(model, model.reference_density)
    config = _wac.WAC(n_imag=4, n_real=4, steps=1)
    _, full = source.signed_predict(cache, config, model.hcore+hartree+exchange)
    exact = qsgw.effective_fock(model, model.energy, model.coeff, nw=5, eta=.003)
    np.testing.assert_allclose(full, exact, atol=2.e-11, rtol=1.e-10)


@pytest.mark.parametrize("method", ["diagonal", "matrix", "evgw", "qsgw"])
def test_signed_source_exact_endpoint(method):
    from gradscf.gw.pbc import g0w0_model, evgw_cd_kpoints, qsgw_cd_kpoints

    model = _signed_model()
    config = _wac.WAC(n_imag=4, n_real=4, steps=2)
    run = {"evgw": evgw_cd_kpoints, "qsgw": qsgw_cd_kpoints}.get(method, g0w0_model)
    options = dict(self_energy=method) if run is g0w0_model else dict(tol=1.e-9)
    actual = run(model, nw=5, eta=.003, wac=config, **options)
    ref = run(model, nw=5, eta=.003, **options)
    assert actual.converged and ref.converged
    np.testing.assert_allclose(actual.mo_energy, ref.mo_energy, atol=5.e-9, rtol=0.)
    assert np.max(abs(actual.qp_residual)) < 1.e-9


def test_signed_nodes_do_not_identify_opposite_momentum_responses():
    from gradscf.gw.pbc import source

    model = _signed_model()
    eta = .007
    cache = source.build_correlation(model, model.energy, nw=3, eta=eta)
    block = cache["blocks"][1]
    gram, signs, d, vertex = (block[k] for k in ("gram", "signs", "differences", "projected"))
    nodes = jnp.array([.3+1j*eta, -.3-1j*eta])
    ref = []
    for z in nodes:
        chi = signs/(z+d+1j*eta*signs)
        b = vertex.reshape(len(d), -1)
        y = jnp.linalg.solve(jnp.eye(len(d))-chi[:, None]*gram, chi[:, None]*b)
        ref.append(jnp.einsum('rkmp,rkmv->kmpv', vertex.conj(), y.reshape(vertex.shape))/2)
    assert np.max(abs(np.asarray(ref[0]-ref[1]))) > 1.e-10
    for factor in (None, block["shifted_factor"]):
        actual = source._screening_frequencies(gram, d, signs, vertex, nodes, factor, nk=2,
            config=cache["linear_config"], residue_eta=eta)
        np.testing.assert_allclose(actual, ref, atol=1.e-13, rtol=1.e-10)


def test_signed_source_does_not_override_continuation_or_ignore_unsupported_modes():
    from gradscf.gw.pbc import g0w0_model, evgw_cd_kpoints, qsgw_cd_kpoints

    model = _signed_model()
    for fn in (g0w0_model, evgw_cd_kpoints):
        with pytest.raises(ValueError, match="initial_guess"):
            fn(model, frequency='cd-wac', initial_guess=model.energy)
    with pytest.raises(ValueError, match="refine"):
        qsgw_cd_kpoints(model, nw=3, wac=_config())
