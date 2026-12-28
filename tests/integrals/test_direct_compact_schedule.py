"""The screened GPU schedule must preserve the exact quartet mask."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
