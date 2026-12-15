"""Two independent Coulomb metrics in the real singlet response."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.scf.rsh import rsh_preset
from gradscf.tddft import response
from gradscf.tddft.response_options import plan_response_memory, normalize_response_kernel_options
from test_restricted_response_math import _reference


def _molecule(spec, scales, layout):
    m = _reference()
    rng = np.random.default_rng(430)
    tables = [jnp.asarray(.05 * (x+x.swapaxes(1, 2))) * scale
              for x, scale in zip((rng.normal(size=(7, 4, 4)), rng.normal(size=(5, 4, 4))), scales)]
    m.xc_spec = spec
    m.range_separated_coefficients = rsh_preset(spec).to_range_separated_hybrid_coefficients()
    m.df_omega = m.range_separated_coefficients[0]
    if layout == 'full':
        m.df_factors = None
        m.rep_tensor, m.eri_lr = (jnp.einsum("Qpq,Qrs->pqrs", b, b) for b in tables)
    else:
        if layout == 'packed':
            i,j = np.tril_indices(4)
            tables = [b[:, i, j] for b in tables]
        m.df_factors, m.df_factors_lr = tables
    return m


@pytest.mark.parametrize("spec", ["cam-b3lyp", "lc-wpbe", "hse06"])
@pytest.mark.parametrize("layout", ["dense", "packed"])
def test_complete_range_ri_rows_and_second_derivatives_match_four_centers(spec, layout):
    rng = np.random.default_rng(111)
    x, y = map(jnp.asarray, rng.normal(size=(2, 2, 2, 2)))

    def run(scales, storage):
        m = _molecule(spec, scales, storage)
        rsh = response._restricted_rsh_coefficients(m)
        c, v = m.mo_coeff[:, :2], m.mo_coeff[:, 2:]
        ao = response._restricted_ao_response_action(
            m, rsh[2], include_exchange=True, dtype=x.dtype)
        mo = None if storage == 'full' else response._restricted_lowrank_response_action_for_options(
            m, c, v, rsh[2], response_kernel_options=normalize_response_kernel_options(None),
            include_exchange=rsh[2] != 0., need_b_terms=True, dtype=x.dtype)
        data = response._RestrictedResponseOperatorData(jnp.ones((2, 2)), c, v, ao, mo)
        a, b = response._restricted_tdhf_action(data, x, y)
        return a, b, response._restricted_a_action(data, x), response._restricted_b_action(data, y)

    def check(storage):
        def loss(t):
            result = run(t, storage)
            return sum(jnp.sin(r).sum() for r in result), result
        fn = jax.value_and_grad(loss, has_aux=True)
        return jax.jit(lambda x: jax.jvp(fn, (x,), (jnp.array([.2, -.3]),)))(jnp.ones(2))

    for a,b in zip(jax.tree.leaves(check(layout)), jax.tree.leaves(check('full'))):
        np.testing.assert_allclose(a, b, atol=3e-11, rtol=3e-11)


def test_ri_operator_selection_and_static_range_guard():
    m = _molecule("cam-b3lyp", (1., 1.), "packed")
    for mode in ('auto','df'):
        response._validate_restricted_rsh_mode(m, mode)
    for mode in ('ris','direct'):
        with pytest.raises(NotImplementedError):
            response._validate_restricted_rsh_mode(m, mode)
    m.df_omega = .4
    with pytest.raises(ValueError, match="omega"):
        response._restricted_rsh_coefficients(m)
    m.df_omega = .33
    m.df_factors_lr = None
    with pytest.raises(ValueError, match="df_factors_lr"):
        response._restricted_rsh_coefficients(m)


def test_ri_half_panels_require_joint_space_and_can_be_disabled():
    args = (160, 1600, 3, jnp.float64, 128.)
    params = dict(max_subspace=40, rpa=True, ri_half_bytes=2_000_000)
    assert plan_response_memory(*args, **params).ri_half_cache_bytes == 2_000_000
    assert not plan_response_memory(*args, **params, integral_cache='none').ri_half_cache_bytes
    assert not plan_response_memory(*args, **{**params,'ri_half_bytes':100_000_000}).ri_half_cache_bytes


def test_cached_occupied_halves_are_distinct_differentiable_and_bounded(monkeypatch):
    from gradscf.integrals.molecular import jk
    from gradscf.tddft.lowrank_response import build_restricted_lowrank_mo_response_action
    rng = np.random.default_rng(74)
    full, lr = (jnp.asarray(rng.normal(scale=.1, size=(q, 15))) for q in (137, 69))
    co, cv = jnp.split(jnp.asarray(np.linalg.qr(rng.normal(size=(5, 5)))[0]), [2], axis=1)
    x, y = jnp.asarray(rng.normal(size=(2, 3, 2, 3)))
    visited = []
    reduce = jk._sum_df_tiles

    def counted(table, *args, companion=None):
        if companion is not None:
            visited.append(companion.shape)
        return reduce(table, *args, companion=companion)

    monkeypatch.setattr(jk, '_sum_df_tiles', counted)

    def products(cache):
        def loss(s):
            action = build_restricted_lowrank_mo_response_action(
                full, full, co*s[0], cv, .19, include_exchange=True, dtype=x.dtype,
                lr_factors=lr*s[1], lr_correction=.46, cache_half=cache)
            up, down = action.pair(x, y)
            return jnp.sin(up).sum() - .4*jnp.cos(down).sum()
        return jax.jit(lambda s: jax.jvp(jax.value_and_grad(loss), (s,), (s*.13,)))(jnp.ones(2))

    reference = products(False)
    assert not visited
    cached = products(True)
    assert visited == [(137, 5, 2), (69, 5, 2)]
    for a,b in zip(jax.tree.leaves(cached), jax.tree.leaves(reference)):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
