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


def test_wide_early_plan_limits_and_space_identity():
    # 100 Cartesian functions trigger the wide cost regime.
    basis, _ = _problem(False)
    top = replace(basis.plan.topology, contraction_counts=(40, 12, 4))
    ovov = ((0, 1, 0, 1),)
    assert native._early_plan(top, (10, 17), ovov)[2:] == (True, 55)
    assert native._early_plan(top, (12, 17), ovov) is None
    # Independent occupied spaces, or unequal free K legs with matching
    # shapes, cannot use the transpose relation after MO projection.
    assert native._early_plan(top, (8, 17, 8), ((0, 1, 2, 1),))[2:] == (False, 64)
    assert native._early_plan(top, (8, 17, 17), ((0, 1, 0, 2),))[2:] == (False, 64)
    # The latter free legs can remain different in a Coulomb contraction.
    assert native._early_plan(top, (8, 17, 17), ((0, 0, 1, 2),))[2:] == (True, 36)
    n = replace(basis.plan.topology, cart=True).nao
    fixed = native._early_bytes(basis)
    cost = 8*(10*n*n + 17*n)
    # Bound width even with ample memory, then shrink when space is tight.
    assert native._early_batch(basis, (10, 17), 55, fixed + 64*cost) == 28
    # 55 unique pairs split into three equal batches (two padded rows).
    assert native._early_batch(basis, (10, 17), 55, fixed + 20*cost) == 19
    assert not native._early_batch(basis, (10, 17), 55, fixed + 19*cost - 1)


def test_equal_untied_free_k_spaces_have_independent_adjoints(monkeypatch):
    _early(monkeypatch)
    monkeypatch.setattr(native, '_WIDE_MIN_AO', 0)
    monkeypatch.setattr(native, '_EARLY_TILE', 15)
    basis, _ = _problem(False)
    eri = basis.plan.evaluate('eri', basis.parameters)
    rng = np.random.default_rng(825)
    occupied, virtual = (jnp.asarray(rng.normal(scale=.2, size=(basis.nao, n))) for n in (6, 7))
    weight = jnp.asarray(rng.normal(size=(6, 7, 6, 7)))

    def loss(left, right, direct):
        if direct:
            block, = ao2mo.transform_eri_blocks((occupied, left, right), ((0, 1, 0, 2),),
                                                 direct_basis=basis, max_memory=80.)
        else:
            block = jnp.einsum('pqrs,pi,qa,rj,sb->iajb', eri, occupied, left, occupied, right,
                               precision='highest')
        return jnp.vdot(weight, block)

    fn = jax.jit(jax.value_and_grad(loss, (0, 1)), static_argnums=2)
    expected = fn(virtual, virtual, False)
    assert not np.allclose(*expected[1])
    actual = fn(virtual, virtual, True)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(got, want, atol=3e-11, rtol=3e-10)


@pytest.mark.parametrize('wide', [False, True])
@pytest.mark.parametrize('device', ['cpu', pytest.param('gpu', marks=pytest.mark.skipif(
    os.getenv('GRADSCF_TEST_GPU') != '1', reason='CUDA device required'))])
def test_early_spherical_joint_action(monkeypatch, wide, device):
    target = jax.devices(device)[0]
    if device == 'gpu' and not native._early_cuda(target):
        pytest.skip('Requires CUDA direct J/K v4')
    if device == 'cpu':
        _early(monkeypatch)
    # Force the small-system route only to keep the independent dense oracle cheap.
    monkeypatch.setattr(native, '_EARLY_MIN_AO', 0)
    basis, cs = _problem(False)
    params = basis.parameters
    if wide:
        monkeypatch.setattr(native, '_WIDE_MIN_AO', 0)
        monkeypatch.setattr(native, '_EARLY_TILE', 13)
        rng = np.random.default_rng(823)
        cs = tuple(jnp.asarray(rng.normal(scale=.2, size=(basis.nao, n))) for n in (7, 9))
        requests = ((0, 1, 0, 1), (0, 0, 1, 1), (1, 0, 1, 0), (0, 0, 0, 0))
    else:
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
        return sum((i+1)*jnp.vdot(jnp.cos(jnp.arange(g.size).reshape(g.shape)), jnp.sin(g))
                   for i, g in enumerate(blocks))

    def response(inputs, directions, p, direct):
        fn = jax.value_and_grad(lambda x: loss(x, p, direct))
        return jax.jvp(fn, (inputs,), (directions,))

    inputs = params.centers, cs
    direction = jax.tree.map(lambda x: jnp.cos(x+.1)*.05, inputs)
    expected = jax.jit(response, static_argnums=3)(inputs, direction, params, False)
    with jax.default_device(target):
        args = jax.device_put((inputs, direction, params), target)
        lowered = jax.jit(response, static_argnums=3).lower(*args, True)
        if device == 'gpu':
            assert 'gradscf_libintx_jk_cuda_v4' in lowered.as_text()
            assert 'gradscf_libintx_slab_cuda' not in lowered.as_text()
        if wide:
            # 28 independent pairs, three batches of ten. No all-pair AO action.
            n = replace(basis.plan.topology, cart=True).nao if device == 'gpu' else basis.nao
            assert f'tensor<10x{n}x{n}xf64>' in lowered.as_text()
        actual = lowered.compile()(*args)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert got.devices() == {target}
        np.testing.assert_allclose(got, want, atol=3e-10, rtol=3e-9)
