"""Signed evGW0 pole projections respect the CD workspace and spin layout."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _adaptive as ad, _memory, RetardedBatch
from test_qsgw_streaming import _array_shapes


def test_bodipy_fixed_poles_cache_only_when_budgeted(monkeypatch):
    # Use the requested memory limit regardless of the CI worker's capacity.
    monkeypatch.setattr("gradscf._memory.available_memory_bytes", lambda device: None)
    n, no, q = 231, 49, 1184

    def shape(*dims):
        return jax.ShapeDtypeStruct(dims, jnp.float64)

    def layout(budget, rank=None):
        plan = _memory.plan_gw(shape(q, n, n), shape(n, n), nocc=no, n_targets=n,
                               n_g=n, screening_shape=(no, n-no), nw=100,
                               max_memory=budget, retarded_config=RetardedBatch(8))

        def prepare(e, ov, b, inverse):
            data = dict(plan=plan, vertices=dict(b_ov=ov, b_mp=b, b_pm=b),
                        fixed_ri=(ov, inverse))
            return ad._inputs(data, e, range(n), range(n), range(no), range(no, n), rank)[1]

        return jax.eval_shape(prepare, shape(n), shape(q, no, n-no), shape(q, n, n), shape(q, q))

    assert isinstance(layout(22500), ad._CacheablePair)
    assert type(layout(18000)) is tuple
    assert type(layout(22500, 1536)) is tuple
    with pytest.raises(ValueError, match="memory budget"):
        layout(14000)


@pytest.mark.parametrize("spin", [False, True])
def test_ev_fixed_projection_matches_streaming(monkeypatch, spin):
    n, no, q = 7, 2, 5
    occ = (no, 1) if spin else no
    e = jnp.linspace(-.6, .8, n)
    m = jnp.arange(n)
    if spin:
        e = jnp.concatenate([e, e+.12])
        m = jnp.arange(2*n).reshape(2, n)
    signs = jnp.where((m % n) < jnp.asarray(occ).reshape(-1, 1), -1., 1.).reshape(m.shape)
    v = np.random.default_rng(103).normal(size=(q, n, n)) * .025
    v = jnp.asarray(v+v.transpose(0, 2, 1))

    def vertex(b, count):
        return dict(b_ov=b[:, :count, count:], b_mp=b, b_pm=b)

    vertices = (vertex(v, no), vertex(v*.95, 1)) if spin else vertex(v, no)
    plan = _memory.GWExecutionPlan(500., 0, 0, 1, 1)
    data = dict(plan=plan, vertices=vertices)
    monkeypatch.setattr(ad, "_stream_pairs", lambda *a: True)
    rows = jnp.arange(e.size)
    matrix, pair, _ = ad._inputs(data, e, rows, range(n), occ if spin else range(no),
                                 None if spin else range(no, n))
    assert isinstance(pair, ad._CacheablePair)
    i, a = (None, None) if spin else (m[:no], m[no:])

    def solve(pair, update, sweeps):
        return ad._predict(e, e+.002, e, matrix, pair, rows, m, i, a, signs,
                           update, .001, sweeps, 1.e-10, occ)

    for update, sweeps in ((False, 12), (True, 12), (False, 1)):
        graph = jax.make_jaxpr(lambda p: solve(p, update, sweeps))(pair)
        cached_shape = (rows.size, matrix.shape[0], n)
        assert (cached_shape in set(_array_shapes(graph))) == (not update and sweeps > 1)
        expected = solve(tuple(pair), update, sweeps)
        actual = solve(pair, update, sweeps)
        for x, y in zip(actual, expected):
            np.testing.assert_allclose(x, y, atol=1.e-12, rtol=1.e-11)
