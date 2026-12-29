"""Restricted minimal-auxiliary actions against explicit four-index oracles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.molecular import jk
from gradscf.integrals.molecular.density_fitting import unpack_factors
from gradscf.tddft.lowrank_response import build_restricted_lowrank_mo_response_action


def _inputs():
    rng = np.random.default_rng(601)
    co, cv = np.split(np.linalg.qr(rng.normal(size=(8, 8)))[0], [3], axis=1)
    j, k = (rng.normal(scale=.1, size=(q, 36)) for q in (13, 7))
    x, y = rng.normal(size=(2, 3, 3, 5))
    return tuple(map(jnp.asarray, (j, k, co, cv, x, y, .22)))


def _explicit(args, window, shared, tda):
    j, k, co, cv, x, y, fraction = args
    c = jnp.concatenate((co, cv), axis=1)

    def eri(factors):
        mo = jnp.einsum("Qpq,pi,qj->Qij", unpack_factors(factors, 8), c, c)
        return jnp.einsum("Qij,Qkl->ijkl", mo, mo)

    jmat = 2*eri(j)[:3, 3:, :3, 3:]
    exchange = eri(j if shared else k)
    ka = exchange[:3, :3, 3:, 3:].transpose(0, 2, 1, 3)
    kb = exchange[:3, 3:, :3, 3:].transpose(0, 3, 2, 1)
    no, nv = window or (3, 5)
    keep = jnp.zeros((3, 5)).at[-no:, :nv].set(1.)
    weight = fraction * keep[:, :, None, None] * keep[None, None, :, :]
    a, b = jmat - weight*ka, jmat - weight*kb
    product = lambda mat, v: jnp.einsum("iajb,njb->nia", mat, v)
    if tda:
        return product(a, x)
    return jnp.stack((product(a, x) + product(b, y), product(a, y) + product(b, x)))


@pytest.mark.parametrize("packed,cache,shared,window,tda", [
    (False, False, False, (2, 3), True),
    (False, False, True, (2, 3), False),
    (True, False, False, (2, 3), False),
    (True, True, True, (1, 2), True),
    (True, True, False, None, False),
])
def test_tiled_ris_matches_explicit_energy_and_response(packed, cache, shared, window, tda):
    args = _inputs()
    direction = tuple(.03*jnp.cos(a) for a in args)

    def evaluate(args):
        j, k, co, cv, x, y, fraction = args
        if not packed:
            j, k = (unpack_factors(factor, 8) for factor in (j, k))
        kernel = build_restricted_lowrank_mo_response_action(
            j, j if shared else k, co, cv, fraction, dtype=x.dtype, include_exchange=True,
            cache_half=cache, need_b_terms=not tda, aux_chunk_size=3, exchange_window=window)
        if tda:
            assert not hasattr(kernel, "pair")
            return kernel(x, bottom_density=False, bottom_projection=False)
        return jnp.stack(kernel.pair(x, y))

    def check(fn):
        def values(params, delta):
            result, jvp = jax.jvp(fn, (params,), (delta,))
            _, pull = jax.vjp(fn, params)
            return result, jvp, pull(jnp.sin(result+.2))[0]
        return jax.jit(values)(args, direction)

    reference = check(lambda a: _explicit(a, window, shared, tda))
    actual = check(evaluate)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True):
        np.testing.assert_allclose(a, b, atol=3.e-12, rtol=3.e-12)


@pytest.mark.parametrize("packed", [True, False])
def test_ris_uses_bounded_tiles_for_j_and_reduced_k(monkeypatch, packed):
    j, k, co, cv, x, y, fraction = _inputs()
    if not packed:
        j, k = (unpack_factors(factor, 8) for factor in (j, k))
    seen = []
    original = jk._sum_df_tiles

    def record(factors, width, initial, *args, **kwargs):
        seen.append((len(factors), width, initial.shape[1]))
        return original(factors, width, initial, *args, **kwargs)

    monkeypatch.setattr(jk, "_sum_df_tiles", record)
    action = build_restricted_lowrank_mo_response_action(
        j, k, co, cv, fraction, dtype=x.dtype, include_exchange=True,
        aux_chunk_size=3, exchange_window=(2, 3))
    top, bottom = action.pair(x, y)
    assert {q for q, _, _ in seen} == {7, 13}
    assert all(width <= 3 and no == (3 if q == 13 else 2) for q, width, no in seen)
    a = action(x, bottom_density=False, bottom_projection=False)
    b = action(y, bottom_density=True, bottom_projection=False)
    np.testing.assert_allclose(top, a+b, atol=2.e-12, rtol=2.e-12)
    assert bottom.shape == y.shape


def test_ris_rejects_invalid_static_limits():
    j, k, co, cv, x, _, fraction = _inputs()
    for kwargs in (dict(aux_chunk_size=0), dict(exchange_window=(1, 6)),
                   dict(exchange_window=(4, 1)), dict(exchange_window=(1, -1))):
        with pytest.raises(ValueError):
            build_restricted_lowrank_mo_response_action(
                j, k, co, cv, fraction, dtype=x.dtype, include_exchange=True, **kwargs)
