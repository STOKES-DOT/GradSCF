"""Ordered DF pair sharing across MO requests and their derivatives."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ao2mo


_CC = ((0, 0, 0, 0), (0, 1, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1),
       (0, 1, 1, 0), (0, 1, 1, 1), (1, 1, 1, 1))


def _inputs():
    # The auxiliary matrices deliberately lack p/q symmetry.
    rng = np.random.default_rng(7714)
    return tuple(jnp.asarray(rng.normal(scale=.3, size=s))
                 for s in ((11, 3, 3), (3, 1), (3, 2)))


def _reference(b, cs, requests):
    eri = jnp.einsum("Lpq,Lrs->pqrs", b, b, precision="highest")
    return tuple(jnp.einsum("pqrs,pP,qQ,rR,sS->PQRS", eri, *(cs[i] for i in r),
                            precision="highest", optimize="optimal") for r in requests)


def _pair_shapes(monkeypatch):
    calls = []
    original = jnp.einsum

    def observe(equation, *args, **kwargs):
        result = original(equation, *args, **kwargs)
        if equation.endswith("->LPQ"):
            calls.append(result.shape)
        return result

    monkeypatch.setattr(jnp, "einsum", observe)
    return calls


def test_reuse_ordered_pairs_including_identical_singular_halves(monkeypatch):
    b, o, v = _inputs()
    calls = _pair_shapes(monkeypatch)
    requests = (*_CC, _CC[0], (0, 2, 0, 1))
    spaces = (o, v, v[:, :0])
    actual = ao2mo.transform_eri_blocks(spaces, requests, df_factors=b)
    assert sorted(calls) == [(11, 1, 1), (11, 1, 2), (11, 2, 1), (11, 2, 2)]
    for got, expected in zip(actual, _reference(b, spaces, requests)):
        np.testing.assert_allclose(got, expected, atol=2e-12, rtol=2e-12)
    calls.clear()
    single = ao2mo.transform_eri_block((o, v, o, v), df_factors=b)
    assert calls == [(11, 1, 2)]
    np.testing.assert_allclose(single, actual[2], atol=2e-12, rtol=2e-12)


def test_reuse_tiled_nonphysical_df_with_nested_response():
    point = _inputs()
    directions = tuple(jnp.cos(x) * .07 for x in point)
    requests = (*_CC, _CC[2])

    def loss(inputs, batch):
        b, *cs = inputs
        # 2,600 usable bytes, 864 resident and 936 for three versions of
        # all outputs. The 11-row auxiliary axis has several tiles and a tail.
        blocks = (ao2mo.transform_eri_blocks(cs, requests, df_factors=b, max_memory=.00325)
                  if batch else _reference(b, cs, requests))
        return sum((i+.5)*jnp.sum(jnp.sin(x)) for i, x in enumerate(blocks))

    def evaluate(batch):
        f = jax.value_and_grad(lambda args: loss(args, batch))
        return jax.jit(lambda args, tangent: jax.jvp(f, (args,), (tangent,)))(point, directions)

    for got, expected in zip(jax.tree.leaves(evaluate(True)), jax.tree.leaves(evaluate(False))):
        np.testing.assert_allclose(got, expected, atol=2e-11, rtol=2e-10)


def test_tight_budget_retains_separate_execution_and_preflights_all(monkeypatch):
    b, *cs = _inputs()
    calls = _pair_shapes(monkeypatch)
    # 240 bytes left after resident arrays and outputs. Each independent
    # request fits a row, while the shared tile would need 264 bytes.
    actual = ao2mo.transform_eri_blocks(cs, _CC, df_factors=b,
                                        max_memory=.002675, reserved_bytes=100)
    assert calls and max(shape[0] for shape in calls) < len(b)
    for got, expected in zip(actual, _reference(b, cs, _CC)):
        np.testing.assert_allclose(got, expected, atol=2e-12, rtol=2e-12)
    calls.clear()
    with pytest.raises(ValueError, match="budget"):
        ao2mo.transform_eri_blocks(cs, _CC, df_factors=b,
                                   max_memory=.002675, reserved_bytes=180)
    assert not calls


def test_mixed_df_keeps_each_requests_dtype_and_axis_order():
    b, o, v = _inputs()
    b, o = b.astype(jnp.float32), o.astype(jnp.float32)
    for source in (b, b[:0]):
        actual = ao2mo.transform_eri_blocks((o, v), _CC, df_factors=source)
        for request, got in zip(_CC, actual):
            cs = tuple((o, v)[i] for i in request)
            expected = ao2mo.transform_eri_block(cs, df_factors=source)
            assert got.dtype == expected.dtype
            np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)
