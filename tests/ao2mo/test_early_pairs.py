"""Small-pair native MO transforms against full four-index libcint oracles."""
from dataclasses import replace
import itertools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ao2mo, integrals
from gradscf.ao2mo import native
from gradscf.integrals.backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis


@pytest.fixture(autouse=True)
def _cpu():
    # Full AO references in this module require the CPU FFI.
    with jax.default_device(jax.devices('cpu')[0]):
        yield


def _problem(cart):
    top, params = integrals.prepare_basis(
        'H 0 0 0; He .47 -.26 1.35',
        {'H': [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]]],
         'He': [[2, [.66, 1.]]]}, unit='Bohr', cart=cart)
    plan = integrals.make_plan(top)
    rng = np.random.default_rng(821)
    coeff = tuple(jnp.asarray(rng.normal(scale=.2, size=(top.nao, n))) for n in (2, 4, 1, 5))
    return NativeDirectBasis(plan, params), coeff


def _early(monkeypatch):
    # Force the numerical branch on the CPU too, without changing the public API.
    monkeypatch.setattr(native, '_EARLY_MIN_AO', 0)
    monkeypatch.setattr(native, '_early_cuda', lambda device: True)


@pytest.mark.parametrize('cart', [True, False])
def test_early_pairs_restore_nonsymmetric_labels_and_duplicates(monkeypatch, cart):
    _early(monkeypatch)
    basis, cs = _problem(cart)
    eri = basis.plan.evaluate('eri', basis.parameters)
    # Every ordering of four independent subspaces. The common narrow
    # pair shares one density batch across J and K, including empty tails.
    requests = (*itertools.permutations(range(4)), (2, 0, 1, 3), (0, 1, 2, 4))
    cs = (*cs, cs[0][:, :0])
    calls = []
    original = native.direct_jk

    def record(atm, bas, env, density, **kwargs):
        calls.append((density.shape, kwargs['with_j'], kwargs['with_k']))
        return original(atm, bas, env, density, **kwargs)

    monkeypatch.setattr(native, 'direct_jk', record)
    fn = lambda c: ao2mo.transform_eri_blocks(c, requests, direct_basis=basis, max_memory=80.)
    result = jax.jit(fn)(cs)
    assert calls == [((2, basis.nao, basis.nao), True, True)]
    for r, block in zip(requests, result):
        reference = jnp.einsum('pqrs,pa,qb,rc,sd->abcd', eri, *(cs[i] for i in r),
                                precision='highest')
        np.testing.assert_allclose(block, reference, atol=3e-12, rtol=3e-11)


def test_early_projected_coordinate_and_coefficient_response(monkeypatch):
    _early(monkeypatch)
    basis, (a, b, *_) = _problem(False)
    p = basis.parameters
    requests = ((0,0,0,0), (1,0,0,0), (1,1,0,0), (1,0,0,1), (1,1,0,0))

    def loss(inputs, direct):
        coords, transform, ca, cb = inputs
        moving = NativeDirectBasis(basis.plan, replace(p, centers=coords))
        if direct:
            values = ao2mo.transform_eri_blocks((ca, cb), requests,
                direct_basis=ProjectedNativeDirectBasis(moving, transform), max_memory=80.)
        else:
            eri = moving.plan.evaluate('eri', moving.parameters)
            cs = (transform @ ca, transform @ cb)
            values = [jnp.einsum('pqrs,pa,qb,rc,sd->abcd', eri, *(cs[i] for i in r),
                                 precision='highest') for r in requests]
        return sum((i+1)*jnp.sin(g).sum() for i, g in enumerate(values))

    point = (p.centers, jnp.eye(basis.nao)[:, :-1]+.03, a[:-1], b[:-1])
    rng = np.random.default_rng(822)
    u = jax.tree.map(lambda x: jnp.asarray(rng.normal(scale=.03, size=x.shape)), point)

    def response(direct):
        f = jax.value_and_grad(lambda inp: loss(inp, direct))
        return jax.jit(lambda x, v: jax.jvp(f, (x,), (v,)))(point, u)

    got, want = response(True), response(False)
    for actual, expected in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
        np.testing.assert_allclose(actual, expected, atol=3e-10, rtol=3e-9)
    step = 1e-4
    plus = jax.tree.map(lambda x, d: x+step*d, point, u)
    minus = jax.tree.map(lambda x, d: x-step*d, point, u)
    np.testing.assert_allclose(got[1][0], (loss(plus, True)-loss(minus, True))/(2*step),
                               atol=3e-8, rtol=3e-7)


@pytest.mark.parametrize('field', ['coefficients', 'exponents'])
def test_early_rejects_primitive_derivatives(monkeypatch, field):
    _early(monkeypatch)
    basis, cs = _problem(True)
    p = basis.parameters
    values = getattr(p, field)

    def action(x):
        b = NativeDirectBasis(basis.plan, replace(p, **{field: (x, *values[1:])}))
        return ao2mo.transform_eri_block(cs, direct_basis=b, max_memory=80.).sum()

    with pytest.raises(NotImplementedError, match='basis exponent/coefficient'):
        jax.jvp(action, (values[0],), (jnp.zeros_like(values[0]),))


def test_early_eligibility_and_memory_bound(monkeypatch):
    basis, cs = _problem(False)
    top = basis.plan.topology
    sizes = tuple(c.shape[1] for c in cs)
    assert not native._early_cuda(jax.devices('cpu')[0])
    _early(monkeypatch)
    assert native._early_plan(top, (5, 10), ((0, 1, 0, 1),)) is not None
    assert native._early_plan(top, (6, 10), ((0, 1, 0, 1),)) is None
    assert native._early_plan(top, sizes, ((0,0,0,0), (2,2,2,2))) is None
    assert native._early_plan(top, sizes, ((0,1,2,3),))[0] == (0, 2)
    assert native._early_plan(top, sizes, ((0,2,1,3),))[1][0][0] is False
    monkeypatch.setattr(native, '_early_bytes', lambda *args: 100_000_000)
    monkeypatch.setattr(native, 'direct_jk', lambda *args, **kw: pytest.fail('exceeded budget'))
    actual = ao2mo.transform_eri_block(cs, direct_basis=basis, max_memory=80.)
    assert actual.shape == sizes


@pytest.mark.skipif(os.getenv('GRADSCF_TEST_GPU') != '1', reason='CUDA device required')
def test_early_cuda_spherical_joint_action(monkeypatch):
    gpu = jax.devices('gpu')[0]
    if not native._early_cuda(gpu):
        pytest.skip('Requires CUDA direct J/K v4')
    # Force the small-system route only to keep the independent dense oracle cheap.
    monkeypatch.setattr(native, '_EARLY_MIN_AO', 0)
    basis, cs = _problem(False)
    params = basis.parameters
    requests = ((0, 1, 2, 3), (1, 3, 0, 2), (0, 1, 2, 3))

    def loss(inputs, p, direct):
        r, cs = inputs
        moving = replace(p, centers=r)
        if direct:
            blocks = ao2mo.transform_eri_blocks(cs, requests,
                direct_basis=NativeDirectBasis(basis.plan, moving), max_memory=80.)
        else:
            eri = basis.plan.evaluate('eri', moving)
            blocks = [jnp.einsum('pqrs,pa,qb,rc,sd->abcd', eri, *(cs[i] for i in key),
                                 precision='highest') for key in requests]
        return sum((i+1)*jnp.sin(g).sum() for i, g in enumerate(blocks))

    def response(inputs, directions, p, direct):
        fn = jax.value_and_grad(lambda x: loss(x, p, direct))
        return jax.jvp(fn, (inputs,), (directions,))

    inputs = params.centers, cs
    direction = jax.tree.map(lambda x: jnp.cos(x+.1)*.05, inputs)
    expected = jax.jit(response, static_argnums=3)(inputs, direction, params, False)
    with jax.default_device(gpu):
        args = jax.device_put((inputs, direction, params), gpu)
        lowered = jax.jit(response, static_argnums=3).lower(*args, True)
        assert 'gradscf_libintx_jk_cuda_v4' in lowered.as_text()
        assert 'gradscf_libintx_slab_cuda' not in lowered.as_text()
        actual = lowered.compile()(*args)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert got.devices() == {gpu}
        np.testing.assert_allclose(got, want, atol=3e-10, rtol=3e-9)
