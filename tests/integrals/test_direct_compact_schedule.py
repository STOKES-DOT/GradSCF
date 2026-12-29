"""The screened GPU schedule must preserve the exact quartet mask."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.backends.native.autodiff import libintx_jk as jk
from gradscf.integrals.backends.native.autodiff.libintx_jk import _screened_schedule


@pytest.mark.parametrize("cutoff", [1.e-8, .25, 1., 2.])
def test_compact_schedule_keeps_every_surviving_pair_and_cache_offset(cutoff):
    # Multiple classes with unequal expansion lengths and an exact boundary.
    groups = np.array([0, 0, 1, 1, 1, 5, 5], np.uint32)
    bounds = np.array([.01, 1., np.nextafter(.25, 0.), .25, .125, 0., .5])
    starts = np.array([0, 1, 2, 8, 14, 20, 24])
    table = np.column_stack((np.arange(7), np.zeros(7), starts)).astype(np.int32)

    def schedule(b, compact):
        return _screened_schedule(jnp.asarray(table), groups, b, cutoff, compact=compact)

    active = np.any(bounds[:, None] * bounds >= cutoff, axis=1)
    legacy, compact = jax.jit(lambda b: (schedule(b, False), schedule(b, True)))(bounds)
    legacy = np.asarray(legacy)
    n = int(compact[-1, 0])
    assert n == active.sum()
    assert compact.shape == (len(table)+1, 3)
    np.testing.assert_array_equal(compact[:n], legacy[active[legacy[:, 0]]])
    np.testing.assert_array_equal(compact[:-1], table[np.asarray(compact[:-1, 0])])
    np.testing.assert_array_equal(np.sort(compact[:-1, 0]), np.arange(len(table)))


def _schedule(bounds, cutoff, lengths, **kwargs):
    n = len(bounds)
    table = np.column_stack((np.arange(n), np.zeros((n, 2)))).astype(np.int32)
    groups = np.arange(n, dtype=np.uint32) // 3
    ends = np.cumsum(lengths, dtype=np.int64)
    result, words = jax.jit(lambda b: jk._optimized_schedule(
        jnp.asarray(table), groups, b, cutoff, ends, 2, False, False, **kwargs))(bounds)
    assert result.shape == (n + 1 + (n + 2)//3, 3)
    assert result.dtype == jnp.int32
    result = np.asarray(result)
    return result[:n], result[n, 0], result[n+1:].ravel()[:n], int(words)


@pytest.mark.parametrize("cutoff", [1.e-12, .25, 1., 2.])
def test_bucketed_limits_preserve_dual_schwarz_masks(cutoff):
    # Nonmonotone within buckets, including an exact cutoff and its neighbors.
    rng = np.random.default_rng(637)
    full, lr = 10.**rng.uniform(-14., 0., (2, 131))
    full[:5] = [0., 1., .25, np.nextafter(.25, 0.), np.nextafter(.25, 1.)]
    lr[:5] = [0., 0., 0., 0., 0.]
    bound = np.maximum(full, lr)
    pairs, count, limits, _ = _schedule(bound, cutoff, np.ones(len(bound)))
    order = pairs[:, 0]
    np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
    np.testing.assert_array_equal(np.sort(order[:count]), np.flatnonzero(bound*bound.max() >= cutoff))
    candidates = np.arange(len(order)) < limits[:, None]
    for b in (full[order], lr[order]):
        keep = np.tril(b[:, None]*b >= cutoff)
        np.testing.assert_array_equal(keep & candidates, keep)
    assert np.all(limits <= np.arange(1, len(order)+1))
    assert np.all(limits[count:] == 0)
    if cutoff == 1.e-12:
        assert candidates.sum() < count*(count+1)//2


def test_rebase_complete_pairs_only_inside_budget(monkeypatch):
    # The original cumulative addresses overflow int32. After screening and
    # reordering only two pairs fit, even though one record is left unused.
    lengths = np.array([1 << 31, 2, 3, 2, 1], dtype=np.int64)
    b = np.array([0., .25, 1., .5, .125])
    width = jk._cache_width(2, False, False)
    monkeypatch.setattr(jk, "_PAIR_CACHE_BYTES", 8*6*width)
    pairs, count, _, words = _schedule(b, .125, lengths)
    assert count == 4 and words == 6*width
    np.testing.assert_array_equal(pairs[:, 0], [2, 3, 1, 4, 0])
    np.testing.assert_array_equal(pairs[:, 2], [0, 3, -1, -1, -1])
    assert _schedule(b, .125, lengths, cache=False)[-1] == 0
    monkeypatch.setattr(jk, "_PAIR_CACHE_BYTES", 0)
    assert _schedule(b, .125, lengths)[-1] == 0


def test_invalid_bounds_do_not_prune_and_largest_pair_table_traces():
    b = np.array([1., 0., np.nan, .01])
    _, active, limits, _ = _schedule(b, .125, np.ones(len(b), dtype=np.int64))
    assert active == len(b)
    np.testing.assert_array_equal(limits, np.arange(1, len(b) + 1))
    n = 65535*65536//2
    abstract = jax.ShapeDtypeStruct((n,), jnp.float64)
    out = jax.eval_shape(jk._ket_limits, abstract, 1.e-12)
    assert out.shape == (n,) and out.dtype == jnp.int32
