"""DF response consumers must accept triangular AO factors independently of SCF."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.ao2mo import df_factors_to_mo_eri_slices
from gradscf.dft import pt2
from gradscf.integrals.molecular import density_fitting
from gradscf.tddft import unrestricted


def _case():
    rng = np.random.default_rng(192)
    ao = jnp.asarray(rng.normal(size=(9, 4)))
    coeff = jnp.asarray(np.linalg.qr(rng.normal(size=(2, 4, 4)))[0])
    occ = jnp.array([[1., 1., 0., 0.], [1., 0., 0., 0.]])
    eps = jnp.array([[-.8, -.3, .4, .9], [-.7, .2, .6, 1.]])
    packed = jnp.asarray(.03*rng.normal(size=(131, 10)))
    return packed, ao, coeff, occ, eps


def _eri(p):
    i, j = np.indices((4, 4))
    hi, lo = np.maximum(i, j), np.minimum(i, j)
    dense = p[:, hi*(hi+1)//2 + lo]
    return jnp.einsum("Qij,Qkl->ijkl", dense, dense)


def _check(fn, monkeypatch):
    packed, *_ = _case()
    sizes = []
    original = density_fitting.unpack_factors

    def unpack(block, n):
        sizes.append(len(block))
        return original(block, n)
    monkeypatch.setattr(density_fitting, "unpack_factors", unpack)

    def products(use_packed):
        def loss(p):
            result = fn(p, use_packed)
            return sum(jnp.sum(jnp.sin(x)) for x in jax.tree.leaves(result)), result
        return jax.jvp(jax.value_and_grad(loss, has_aux=True), (packed,), (jnp.cos(packed),))

    ref = products(False)
    got = products(True)
    for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
        np.testing.assert_allclose(x, y, atol=2.e-10, rtol=2.e-10)
    assert all(n < len(packed) for n in sizes)


def test_packed_df_mo_slices(monkeypatch):
    _, _, coeff, _, _ = _case()
    c = coeff[0]
    def slices(p, packed):
        if packed:
            return df_factors_to_mo_eri_slices(p, c, 2)
        g = jnp.einsum("pqrs,pi,qj,rk,sl->ijkl", _eri(p), c, c, c, c)
        return g[:2, 2:, :2, 2:], g[:2, 2:, 2:, :2], g[:2, :2, 2:, 2:]
    _check(slices, monkeypatch)


@pytest.mark.parametrize("spin", ["R", "U"])
def test_packed_pt2_grid_and_fock(spin, monkeypatch):
    _, ao, c, occ, eps = _case()

    def features(p, packed):
        options = {"df_factors": p} if packed else {"rep_tensor": _eri(p)}
        if spin == "U":
            return pt2._local_pt2_feature_from_unrestricted_orbitals(
                ao, c, occ, eps, return_total_energy=True, return_fock_response=True, **options)
        args = ao, c[0], 2*occ[0], eps[0]
        return (pt2._local_pt2_feature_from_restricted_orbitals(*args, nocc=2, **options),
                pt2._local_pt2_feature_and_fock_response_from_restricted_orbitals(
                    *args, nocc=2, **options))
    _check(features, monkeypatch)


@pytest.mark.parametrize("alpha,nbeta", [(0., 1), (.25, 1), (.25, 0)])
def test_packed_unrestricted_mo_response(alpha, nbeta, monkeypatch):
    _, ao, c, occ, eps = _case()
    if nbeta == 0:
        occ = occ.at[1].set(0.)
    trials = jnp.eye(4 + nbeta*(4-nbeta))
    density = (c*occ[:, None]) @ c.swapaxes(-1, -2)

    def response(p, packed):
        reference = SimpleNamespace(
            ao=ao, grid=SimpleNamespace(weights=jnp.ones(len(ao))),
            rep_tensor=jnp.zeros((0,)*4) if packed else _eri(p),
            df_factors=p if packed else None, mo_coeff=c, mo_occ=occ, mo_energy=eps,
            rdm1=density, exact_exchange_fraction=alpha, nocc_alpha=2, nocc_beta=nbeta)
        data = unrestricted._build_unrestricted_response_operator_data(reference)
        if packed:
            assert data.ao_mo_response_action_fn is not None
        return unrestricted._unrestricted_a_action(data, trials), unrestricted._unrestricted_b_action(
            data, trials)
    _check(response, monkeypatch)


@pytest.mark.parametrize("spin", ["R", "U"])
def test_packed_td_cisd_uses_selected_blocks(spin, monkeypatch):
    from gradscf.tddft import cisd

    _, _, c, occ, eps = _case()
    energies = jnp.array([.17, .28])
    alpha = jnp.arange(8.).reshape(2, 2, 2)/19.
    beta = jnp.arange(6.).reshape(2, 1, 3)/23.

    def correction(p, packed):
        options = {"df_factors": p} if packed else {"rep_tensor": _eri(p)}
        if spin == "R":
            ref = SimpleNamespace(mo_coeff=c[0], mo_occ=2*occ[0], mo_energy=eps[0], nocc=2, **options)
            return cisd.restricted_cisd_second_order_correction(ref, cisd.TDAResult(energies, alpha))
        ref = SimpleNamespace(mo_coeff=c, mo_occ=occ, mo_energy=eps, **options)
        roots = SimpleNamespace(excitation_energies=energies, amplitudes_alpha=alpha,
                                amplitudes_beta=beta)
        return cisd.unrestricted_cisd_second_order_correction(ref, roots)

    project = cisd.transform_eri_blocks
    calls = []
    def selected(spaces, requests, **kwargs):
        assert len(requests) == 3 and all(len(set(ids)) == 2 for ids in requests)
        calls.append(tuple(c.shape[1] for c in spaces))
        return project(spaces, requests, **kwargs)

    monkeypatch.setattr(cisd, "transform_eri_blocks", selected)
    _check(correction, monkeypatch)
    assert calls == ([(2, 2)] if spin == "R" else [(3, 5)])


def test_packed_pt2_keeps_precomputed_ovov_and_checks_workspace():
    from gradscf.tddft import cisd

    p, ao, c, occ, eps = _case()
    args = ao, c[0], 2*occ[0], eps[0]
    ovov, _, oovv = df_factors_to_mo_eri_slices(p, c[0], 2, include_oovv=False)
    assert oovv is None
    feature = pt2._local_pt2_feature_from_restricted_orbitals
    baseline = feature(*args, nocc=2, df_factors=p)
    got = jax.jit(lambda b: feature(*args, nocc=2, df_factors=b, eri_ovov=.4*ovov))(p)
    np.testing.assert_allclose(got, .4*baseline, atol=2.e-11, rtol=2.e-11)

    ref = SimpleNamespace(mo_coeff=c[0], mo_occ=2*occ[0], mo_energy=eps[0],
                          max_memory=.001, nocc=2, df_factors=p)
    result = cisd.TDAResult(jnp.ones(1), jnp.ones((1, 2, 2)))
    with pytest.raises(ValueError, match="workspace|budget|memory"):
        cisd.restricted_cisd_second_order_correction(ref, result)


@pytest.mark.parametrize("packed,exchange,nbeta", [(True, .25, 1), (True, 0., 0), (False, .25, 1)])
def test_unrestricted_xy_uses_one_ri_pass_and_matches_four_actions(
        monkeypatch, packed, exchange, nbeta):
    from gradscf.integrals.molecular import jk

    p, _, c, _, _ = _case()
    if not packed:
        # Keep the two orientations distinct in the dense representation.
        p = jnp.asarray(np.random.default_rng(55).normal(size=(7, 4, 4)))
    trials = tuple(jnp.asarray(v) for v in np.random.default_rng(5).normal(
        size=(2, 3, 4, 4)))
    visits = []
    original = jk._sum_packed_df

    def visit(*args, **kwargs):
        visits.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(jk, "_sum_packed_df", visit)

    def response(factors, x, y, *, joint):
        action = unrestricted._unrestricted_df_mo_response_action(
            factors, c[0, :, :2], c[0, :, 2:], c[1, :, :nbeta], c[1, :, nbeta:],
            exchange, include_exchange=bool(exchange), dtype=p.dtype)
        xa, xb = x[:, :2, 2:], x[:, :nbeta, nbeta:]
        ya, yb = y[:, :2, 2:], y[:, :nbeta, nbeta:]
        if joint:
            return action(xa, xb, y=(ya, yb))
        return tuple(jax.tree.map(
            jnp.add,
            action(xa, xb, bottom_density=False, bottom_projection=bottom),
            action(ya, yb, bottom_density=True, bottom_projection=bottom),
        ) for bottom in (False, True))

    args = (p, *trials)
    results = []
    for joint in (False, True):
        fn = lambda *a: response(*a, joint=joint)
        visits.clear()
        primal, tangent = jax.jvp(fn, args, tuple(.1 * v for v in args))
        assert len(visits) == ((1 if joint else 4) if packed else 0)
        pullback = jax.vjp(fn, *args)[1](primal)
        results.append((primal, tangent, pullback))
    for a, b in zip(*map(jax.tree.leaves, results)):
        np.testing.assert_allclose(a, b, atol=3e-11, rtol=3e-11)
