"""Named MO panels, shared ordered contractions and preflight accounting."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ao2mo
from gradscf.ao2mo import MOIntegralProvider
from gradscf.integrals.molecular.density_fitting import unpack_factors


def _inputs():
    rng = np.random.default_rng(520)
    return tuple(jnp.asarray(rng.normal(size=s)*.25)
                 for s in ((67, 4, 4), (4, 1), (4, 3), (4, 2)))


@pytest.mark.parametrize("packed", [False, True])
def test_named_requests_with_live_inputs_and_tail(packed):
    b, o, v, a = _inputs()
    if packed:
        i, j = np.tril_indices(4)
        b = b[:, i, j]
    point = (b, o, v, a)
    directions = jax.tree.map(lambda t: .02*jnp.cos(t), point)

    def loss(x, reference):
        b, o, v, a = x
        if reference:
            if packed:
                b = unpack_factors(b, 4)
            ov = jnp.einsum("Lij,ip,jq->Lpq", b, o, v)
            vo = jnp.einsum("Lij,ip,jq->Lpq", b, v, o)
            oa = jnp.einsum("Lij,ip,jq->Lpq", b, o, a)
            g = jnp.einsum("Lpq,Lrs->pqrs", ov, oa)
            outputs = ov, vo, g, ov
        else:
            provider = MOIntegralProvider(dict(o=o, v=v, a=a), df_factors=b, max_memory=.024)
            outputs = provider.request_many("Qov", "Qvo", "ovoa", "Qov")
            assert outputs[0] is outputs[-1]
        return sum((i+1)*jnp.sin(value).sum() for i, value in enumerate(outputs))

    def response(reference):
        fn = jax.value_and_grad(lambda x: loss(x, reference))
        return jax.jit(lambda x, u: jax.jvp(fn, (x,), (u,)))(point, directions)
    for got, expected in zip(jax.tree.leaves(response(False)), jax.tree.leaves(response(True))):
        np.testing.assert_allclose(got, expected, atol=2e-11, rtol=2e-10)


def test_eager_panels_are_reused_and_released(monkeypatch):
    from gradscf.ao2mo import df

    b, o, v, a = _inputs()
    host = np.array(b)
    provider = MOIntegralProvider(dict(o=o, v=v, a=a), df_factors=host)
    calls = []
    transform = df._project_pairs
    df._transform_df_blocks.clear_cache()

    def record(block, cs, pairs):
        calls.append(pairs)
        return transform(block, cs, pairs)
    monkeypatch.setattr(df, "_project_pairs", record)
    host[:] = 0.
    ov = provider.request("Qov")
    assert provider.request("Qov") is ov
    g, oa = provider.request_many("ovoa", "Qoa")
    assert calls == [((0, 1),), ((0, 2),)]
    np.testing.assert_allclose(ov, jnp.einsum("Lij,ip,jq->Lpq", b, o, v), atol=1e-12)
    np.testing.assert_allclose(g, jnp.einsum("Lpq,Lrs->pqrs", ov, oa), atol=1e-12)
    provider.clear()
    regenerated = provider.request("Qov")
    assert regenerated is not ov
    np.testing.assert_allclose(regenerated, ov, atol=1e-12)
    # Clearing numerical data does not evict the compiled projection.
    assert len(calls) == 2
    # A provider captured by a transformation never retains traced outputs.
    provider.clear()
    with jax.checking_leaks():
        jax.jit(lambda x: provider.request("Qov")*x)(1.)
    assert not provider._cache


def test_joint_df_reuses_first_leg_and_preserves_precision(monkeypatch):
    b, o, v, a = _inputs()
    calls, einsum = [], jnp.einsum

    def record(eq, *arrays, **kw):
        if eq == "Lpq,pP->LPq":
            calls.append(eq)
        return einsum(eq, *arrays, **kw)
    monkeypatch.setattr(jnp, "einsum", record)
    mo = MOIntegralProvider(dict(o=o, v=v, a=a), df_factors=b)
    mo.request_many("Qov", "Qoa", "ovoa")
    assert len(calls) == 1
    b, o, a = (x.astype(jnp.float32) for x in (b, o, a))
    lo, hi = MOIntegralProvider(dict(o=o, v=v, a=a), df_factors=b).request_many("Qoa", "Qov")
    assert lo.dtype == jnp.float32 and hi.dtype == jnp.float64
    np.testing.assert_allclose(hi, einsum("Lij,ip,jq->Lpq", b, o, v), atol=2e-12, rtol=1e-12)


def test_preflight_covers_cached_outputs_and_all_new_requests(monkeypatch):
    from gradscf.ao2mo import df

    b, o, v, a = _inputs()
    mo = MOIntegralProvider(dict(o=o, v=v, a=a), df_factors=b, max_memory=.016)
    mo.request("Qov")
    monkeypatch.setattr(df, "_project_pairs", lambda *_: pytest.fail("late budget check"))
    with pytest.raises(ValueError, match="memory|budget|resident"):
        mo.request_many("Qoa", "Qva")
    with pytest.raises(ValueError, match="Unknown MO"):
        mo.request_many("Qoa", "ovxy")
    with pytest.raises(ValueError, match="four MO"):
        mo.request("ov")


def test_non_df_requests_retain_order_and_source_contract():
    rng = np.random.default_rng(21)
    _, o, v, _ = _inputs()
    for key, shape in (("eri", (4,)*4), ("eri_pair_matrix", (10, 10))):
        kw = {key: rng.normal(size=shape)}
        mo = MOIntegralProvider(dict(o=o, v=v), **kw)
        assert mo.request_many() == ()
        with pytest.raises(ValueError, match="require df_factors"):
            mo.request("Qov")
        blocks = mo.request_many("oovv", "vvoo", "oovv")
        assert blocks[0] is blocks[-1]
        for got, cs in zip(blocks, ((o,o,v,v), (v,v,o,o))):
            np.testing.assert_allclose(got, ao2mo.transform_eri_block(cs, **kw), atol=1e-12)
    with pytest.raises(ValueError, match="exactly one"):
        MOIntegralProvider({"o": o})
    with pytest.raises(ValueError, match="one-character"):
        MOIntegralProvider({"oo": o}, df_factors=jnp.ones((3,4,4)))
