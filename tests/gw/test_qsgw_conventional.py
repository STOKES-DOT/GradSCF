"""Actual four-center qsGW against independently generated exact RI data."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.scf.autodiff import SCFDifferentiationConfig
from gradscf.solvers import LinearSolverConfig


def _model(t=0.):
    e = jnp.array([-.78, -.37, .16, .65])
    c = jnp.linalg.qr(jnp.array(np.random.default_rng(17).normal(size=(5, 4))))[0]
    b = jnp.array(np.random.default_rng(18).normal(size=(6, 5, 5))) * .043
    b = (b + b.swapaxes(-1, -2)) * (1+.2*t)
    h = c @ jnp.diag(e) @ c.T + t*b[0]
    kw = dict(mo_energy=e, mo_coeff=c, hcore_matrix=h, nocc=2,
              nw=12, eta=.005, tol=1.e-10, tol_density=1.e-10, max_iter=48)
    eri = jnp.einsum('Pij,Pkl->ijkl', b, b)
    return kw, b, eri


def _packed(eri):
    i, j = jnp.tril_indices(eri.shape[0])
    return eri[i[:, None], j[:, None], i, j]


@pytest.mark.parametrize("diis,panel", [(0, None), (5, gw.RetardedBatch(3))])
def test_conventional_qsgw_no_factorization_or_complete_mo_eri(diis, panel, monkeypatch):
    kw, b, eri = _model()
    kw.update(diis_space=diis, retarded_config=panel)
    ref = gw.qsgw_cd_restricted(**kw, df_factors=b)
    from gradscf.gw import qsgw, _qs_conventional
    from gradscf.integrals.molecular import factorization
    transform = _qs_conventional.transform_eri_block
    requested = []

    def observe(coefficients, **kwargs):
        requested.append(tuple(c.shape[1] for c in coefficients))
        return transform(coefficients, **kwargs)

    monkeypatch.setattr(_qs_conventional, 'transform_eri_block', observe)

    def forbidden(*args, **kwargs):
        raise AssertionError('Unexpected RI transform')
    monkeypatch.setattr(factorization, 'eri_pair_matrix_to_df_factors', forbidden)
    monkeypatch.setattr(qsgw, 'transform_df_factors', forbidden)
    for source in (dict(eri=eri), dict(eri_pair_matrix=_packed(eri))):
        result = gw.qsgw_cd_restricted(**kw, **source)
        assert result.converged
        np.testing.assert_allclose(result.mo_energy, ref.mo_energy, rtol=0., atol=2.e-9)
        np.testing.assert_allclose(result.screening_energy, result.mo_energy)
        np.testing.assert_allclose(abs(result.mo_coeff.T @ ref.mo_coeff), np.eye(4), atol=2.e-9)
    assert set(requested) == {(2, 2, 4, 4)}


def test_conventional_qsgw_source_validation_and_budget():
    kw, b, eri = _model()
    for source in ({}, dict(eri=eri, df_factors=b), dict(eri=eri, eri_pair_matrix=_packed(eri))):
        with pytest.raises(ValueError, match='one'):
            gw.qsgw_cd_restricted(**kw, **source)
    with pytest.raises(ValueError, match='budget|memory'):
        gw.qsgw_cd_restricted(**kw, eri=eri, max_memory=.00001)


@pytest.mark.parametrize('packed', [False, True])
def test_conventional_qsgw_implicit_jvp_vjp_and_ri_oracle(packed):
    config = SCFDifferentiationConfig(tolerance=1.e-10, max_iter=60)

    def values(t, conventional):
        kw, b, eri = _model(t)
        if conventional:
            source = dict(eri_pair_matrix=_packed(eri)) if packed else dict(eri=eri)
        else:
            source = dict(df_factors=b)
        result = gw.qsgw_cd_restricted(**kw, **source, diis_space=5, damping=.25,
            differentiation=config, response_preconditioner=conventional,
            retarded_config=gw.RetardedBatch(3))
        c = result.mo_coeff[:, :2]
        return jnp.append(result.mo_energy, (c@c.T)[0, 3])

    weights = jnp.array([.2, -.15, .3, -.2, .4])
    target = lambda t: values(t, True)
    oracle = jax.jit(lambda t: values(t, False))
    value, tangent = jax.jit(lambda t: jax.jvp(target, (t,), (1.,)))(0.)
    grad = jax.jit(jax.grad(lambda t: weights @ target(t)))(0.)
    step = 1.e-4
    reference = (oracle(step)-oracle(-step))/(2*step)
    np.testing.assert_allclose(value, oracle(0.), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(tangent, reference, atol=3.e-8, rtol=1.e-6)
    np.testing.assert_allclose(grad, weights @ tangent, atol=1.e-10, rtol=1.e-8)


def test_conventional_qsgw_coupled_arclength_and_gmres():
    kw, b, eri = _model()
    kw.update(max_iter=60, damping=.25)
    reference = gw.qsgw_cd_restricted(**kw, df_factors=b)
    for options in (dict(continuation_method='arclength', continuation_steps=3, diis_space=4),
                    dict(screening_config=LinearSolverConfig(rtol=1.e-11, atol=1.e-13, restart=8)),
                    dict(retarded_config=gw.RetardedConfig(rtol=1.e-11, atol=1.e-13, restart=8))):
        result = gw.qsgw_cd_restricted(**kw, eri=eri, **options)
        assert result.converged
        np.testing.assert_allclose(result.mo_energy, reference.mo_energy, rtol=0., atol=2.e-9)


def test_direct_qsgw_native_centers_and_public_facade():
    """Only the two-electron source moves. Compare to separate slab evaluations."""
    from dataclasses import replace
    from gradscf import gto, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")
    mf = scf.RHF(mol, conv_tol=1.e-11).direct_scf().run()
    ref = mf.scf_result
    provider = mf._scf_inputs.direct_basis
    qp = gw.GW(mf, method="qsgw", nw=12, damp=.25, max_cycle=60,
               conv_tol=1.e-11).conventional().run()
    assert qp.converged and qp._ao_factors is None
    cfg = SCFDifferentiationConfig(tolerance=1.e-10, max_iter=50)
    weights = jnp.array([.3, .9])

    def values(t, implicit):
        param = provider.parameters
        direction = jnp.array([[0., 0., -.5], [0., 0., .5]])
        moved = replace(param, centers=param.centers+t*direction,
                        nuclear_coords=param.nuclear_coords+t*direction)
        return gw.qsgw_cd_restricted(
            mo_energy=ref.mo_energy, mo_coeff=ref.mo_coeff,
            direct_basis=replace(provider, parameters=moved),
            hcore_matrix=ref.hcore_matrix, nocc=1, nw=12,
            tol=1.e-11, tol_density=1.e-11, max_iter=60, damping=.25,
            diis_space=4, retarded_config=gw.RetardedBatch(2),
            differentiation=cfg if implicit else None,
            response_preconditioner=implicit).mo_energy

    value, tangent = jax.jit(lambda t: jax.jvp(lambda s: values(s, True), (t,), (1.,)))(0.)
    grad = jax.jit(jax.grad(lambda t: weights @ values(t, True)))(0.)
    h = 1.e-4
    fd = (values(h, False)-values(-h, False))/(2*h)
    np.testing.assert_allclose(value, qp.mo_energy, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(tangent, fd, atol=1.e-8)
    np.testing.assert_allclose(weights @ tangent, grad, atol=1.e-10, rtol=0.)
