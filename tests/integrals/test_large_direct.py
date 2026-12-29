"""Large direct plans must respect the original masks, AO order and AD."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import _memory
from gradscf.integrals._native import register_integrals
from gradscf.integrals.backends.native.autodiff import libintx_jk as jk
from gradscf.integrals.basis.representation import _spherical_transform
from test_libintx_geometry_gpu import _inputs, devices
from test_cuda_fused_rsh import test_cam_exchange_masks_and_response as _check_cam


def _layout(cart, large):
    plan, _ = _inputs(cart)
    return jk._schedule(tuple(map(tuple, plan.atm)), tuple(map(tuple, plan.bas)), cart, large=large)


@pytest.mark.parametrize("cart", [True, False])
@pytest.mark.parametrize("cutoff", [0., .05, 1.e-12])
def test_device_generated_pairs_match_reference(cart, cutoff):
    ao, tags, _, offsets, _, _ = _layout(cart, True)
    _, (pairs, groups, ends), _, _, _, _ = _layout(cart, False)
    rng = np.random.default_rng(412)
    b = 10.**rng.uniform(-16, .3, (len(offsets)-1,)*2)
    b = np.maximum(b, b.T)
    b[0, 0], b[0, 1], b[1, 0] = 1., cutoff, cutoff
    capacity = 53
    actual, limits = jax.jit(lambda meta, b: jk._device_pairs(
        meta, tags, b, cutoff, capacity))(ao, b)
    if not cutoff:
        assert limits.size == 0
        np.testing.assert_array_equal(actual[:, :2], pairs)
        return
    a, c = ao[pairs, 7].T
    table = np.column_stack((pairs, np.zeros(len(pairs), np.int32)))
    ordered, _ = jk._optimized_schedule(jnp.asarray(table), groups, jnp.asarray(b[a, c]),
                                         cutoff, ends, 4, False, False)
    count = int(ordered[len(pairs), 0])
    assert actual[-1, 0] == count
    np.testing.assert_array_equal(actual[:count, :2], ordered[:count, :2])
    np.testing.assert_array_equal(limits, ordered[len(pairs)+1:].ravel()[:len(pairs)])
    lengths = np.prod(ao[np.asarray(actual[:count, :2]), 3], axis=1)
    end = np.cumsum(lengths)
    np.testing.assert_array_equal(actual[:count, 2], np.where(end <= capacity, end-lengths, -1))


def test_large_pair_plan_has_linear_host_metadata(monkeypatch):
    def forbidden(*args):
        pytest.fail("Quadratic host pair/transform construction")
    monkeypatch.setattr(jk, "_grouped_pairs", forbidden)
    monkeypatch.setattr(jk, "_spherical_transform", forbidden)
    # 1001 spherical d shells, 5005 physical AOs and 6006 Cartesian AOs.
    ao, tags, embed, offsets, project, _ = jk._schedule(
        ((0, 20),), ((0, 2, 1, 1, 0, 23, 24, 0),)*1001, False, large=True)
    assert (len(ao), len(tags), offsets[-1]) == (6006, 6006, 5005)
    assert embed[0].shape[0] == 6006 and project[0].shape[0] == 5005
    assert sum(x.nbytes for x in (*embed, *project, ao, tags, offsets)) < 1 << 20
    plan, limits = jax.eval_shape(lambda b: jk._device_pairs(
        jnp.asarray(ao), tags, b, 1.e-12, 4096), jax.ShapeDtypeStruct((1001, 1001), jnp.float64))
    assert plan.shape == (6006*6007//2+1, 3)
    assert limits.shape == (6006*6007//2,)


def test_sparse_projection_preserves_batch_and_ad():
    plan, _ = _inputs(False)
    _, _, embed, _, project, _ = _layout(False, True)
    t = jnp.asarray(_spherical_transform(plan.topology.angular_momenta, plan.topology.contraction_counts))
    rng = np.random.default_rng(991)
    for mapping, dense in [(embed, t.T), (project, t)]:
        d = jnp.asarray(rng.normal(size=(2, 3, len(dense), len(dense))))
        actual = lambda x: jk._project_matrix(x, mapping)
        reference = lambda x: dense.T @ x @ dense
        y, pull = jax.vjp(actual, d)
        ref, rev = jax.vjp(reference, d)
        np.testing.assert_allclose(y, ref, atol=1.e-12)
        np.testing.assert_allclose(pull(ref), rev(ref), atol=1.e-12)


@pytest.mark.parametrize("cart,cutoff,partial", [(False, 0., False), (True, .2, False),
                                                 (False, .05, True)])
def test_large_cam_response(devices, monkeypatch, cart, cutoff, partial):
    if not hasattr(register_integrals(), "GradSCFLibintXJKLargeCUDA"):
        pytest.skip("Rebuild the native CUDA extension for large J/K")
    # Force the actual GPU lowering on mixed s through g shells, so the
    # independent direct CPU reference fits in a unit test.
    monkeypatch.setattr(_memory, "LARGE_AO_THRESHOLD", 1)
    jax.clear_caches()
    try:
        _check_cam(devices, monkeypatch, cart, cutoff, partial)
    finally:
        jax.clear_caches()


def test_fused_screen_matches_independent_bounds(devices):
    """Check both masks in the physical basis, including underflow pairs."""
    if getattr(register_integrals(), "GradSCFLibintXJKLargeCUDA", lambda: 0)() < 2:
        pytest.skip("The CUDA library predates paired Schwarz bounds")
    with jax.default_device(devices[1]):
        plan, (params, d, *_) = _inputs(False)
        ao, _, _, offsets, proj, _ = _layout(False, True)
        shells = len(offsets)-1

        def calc(env, channels):
            rule = jax.ffi.ffi_call("gradscf_libintx_schwarz_cuda_v1",
                jax.ShapeDtypeStruct((shells, shells, channels), jnp.float64))
            return rule(jnp.asarray(ao), env, jnp.asarray(offsets),
                        *map(jnp.asarray, proj), jnp.abs(d), max_l=np.int32(4))

        for scale in (1., 100.):
            _, _, env = plan.pack(replace(params, centers=params.centers*scale))
            lr = env.at[8].set(.33)
            combined = calc(lr, 3)
            np.testing.assert_allclose(combined[..., :2], calc(env, 2), rtol=1.e-12, atol=1.e-13)
            np.testing.assert_allclose(combined[..., 2:0:-1], calc(lr, 2), rtol=1.e-12, atol=1.e-13)
