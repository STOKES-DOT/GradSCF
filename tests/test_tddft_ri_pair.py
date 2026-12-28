"""Restricted packed RI actions must agree with ordered dense factor contractions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.molecular import density_fitting, jk
from gradscf.tddft import response
from gradscf.tddft.lowrank_response import build_restricted_lowrank_mo_response_action


def _inputs():
    rng = np.random.default_rng(1831)
    co, cv = np.split(np.linalg.qr(rng.normal(size=(8, 8)))[0], [3], axis=1)
    x, y = rng.normal(size=(2, 3, 3, 5))
    return tuple(map(jnp.asarray, (rng.normal(scale=.07, size=(133, 36)), co, cv, x, y, .21)))


def _action(p, co, cv, x, y, fraction, *, packed, exchange):
    b = p if packed else density_fitting.unpack_factors(p, co.shape[0])
    k = b if exchange == "shared" else b[::2] if exchange == "distinct" else None
    fn = build_restricted_lowrank_mo_response_action(
        b, k, co, cv, fraction, include_exchange=k is not None, dtype=p.dtype)
    data = response._RestrictedResponseOperatorData(
        orbo=co, orbv=cv, delta_eps=jnp.arange(15.).reshape(3, 5)*.03,
        ao_response_action_fn=None, ao_mo_response_action_fn=fn,
        xc_response_action_fn=lambda z: .1*z, linear_xc_response=True, hybrid_fraction=fraction)
    if packed:
        return response._restricted_tdhf_action(data, x, y)
    return (response._restricted_a_action(data, x) + response._restricted_b_action(data, y),
            response._restricted_a_action(data, y) + response._restricted_b_action(data, x))


@pytest.mark.parametrize("exchange", ["shared", "none", "distinct"])
def test_ri_tdhf_one_pass_per_table_and_no_qvv(monkeypatch, exchange):
    args = _inputs()
    expected = _action(*args, packed=False, exchange=exchange)
    calls = []
    reduce = jk._sum_df_tiles

    def observe(factors, limit, *rest, **kw):
        calls.append((len(factors), limit))
        return reduce(factors, limit, *rest, **kw)

    monkeypatch.setattr(jk, "_sum_df_tiles", observe)
    fn = lambda *a: _action(*a, packed=True, exchange=exchange)
    jaxpr = jax.make_jaxpr(fn)(*args)
    assert len(calls) == (2 if exchange == "distinct" else 1)
    assert all(0 < width < q for q, width in calls)

    def inspect(graph):
        if hasattr(graph, "jaxpr"):
            inspect(graph.jaxpr)
        elif hasattr(graph, "eqns"):
            for eqn in graph.eqns:
                for var in eqn.outvars:
                    shape = getattr(var.aval, "shape", ())
                    assert len(shape) != 3 or shape[-2:] != (5, 5)
                inspect(eqn.params)
        elif isinstance(graph, dict):
            for v in graph.values():
                inspect(v)
        elif isinstance(graph, (list, tuple)):
            for v in graph:
                inspect(v)

    inspect(jaxpr)
    np.testing.assert_allclose(jax.jit(fn)(*args), expected, atol=2e-12, rtol=2e-12)


def test_packed_xy_joint_response_including_orbitals_and_fraction():
    args = _inputs()
    rng = np.random.default_rng(740)
    tangent = tuple(jnp.asarray(.02*rng.normal(size=a.shape)) for a in args)

    def derivatives(packed):
        def loss(*values):
            x, y = _action(*values, packed=packed, exchange="shared")
            return jnp.sum(jnp.sin(x) + .27*jnp.cos(y))
        grad = jax.value_and_grad(loss, argnums=tuple(range(len(args))))
        return jax.jit(lambda a, t: jax.jvp(grad, a, t))(args, tangent)
    for x, y in zip(*map(jax.tree.leaves, (derivatives(True), derivatives(False)))):
        np.testing.assert_allclose(x, y, atol=3e-11, rtol=2e-11)


@pytest.mark.parametrize("cache", [True, False])
def test_packed_pair_reuses_exchange_trace_for_charge_without_dividing_by_alpha(cache):
    packed, co, cv, x, y, _ = _inputs()

    def pair(t, alpha, exchange):
        f = build_restricted_lowrank_mo_response_action(
            packed, packed, co, cv, alpha, include_exchange=exchange,
            dtype=packed.dtype, cache_half=cache)
        return jnp.stack(f.pair(*t))

    # Both orientations of a packed table give the same charge even for
    # unequal X and Y. A zero mixing coefficient can itself be an AD input.
    t = jnp.stack([x, y])
    reference = pair(t, 0., False)
    fn = lambda a: pair(t, a, True)
    primal, slope = jax.jit(lambda a: jax.jvp(fn, (a,), (1.,)))(0.)
    np.testing.assert_allclose(primal, reference, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(slope, fn(1.) - reference, rtol=2e-12, atol=2e-12)
    assert jnp.linalg.norm(slope) > 1e-4
    np.testing.assert_allclose(pair((x, -x), 0., True), 0., atol=2e-12)


def test_large_packed_exchange_linearized_transpose():
    from gradscf.tddft.lowrank_response import _packed_exchange_a

    rng = np.random.default_rng(172)
    # Four X/Y rows cross the wide-panel threshold on CUDA. The reference
    # contracts each symmetric AO factor independently of the kernel.
    n, no, q = 384, 88, 3
    b = rng.normal(scale=.04, size=(q, n, n))
    b = jnp.asarray(b + b.swapaxes(1, 2))
    oo = jnp.asarray(rng.normal(scale=.03, size=(q, no, no)))
    x, w = jnp.asarray(rng.normal(size=(2, 4, no, n)))

    @jax.jit
    def check(b, oo, x, w):
        value, action = jax.linearize(lambda z: _packed_exchange_a(b, oo, z), x)
        return value, jax.linear_transpose(action, x)(w)[0]

    value, transpose = check(b, oo, x, w)
    expected = sum(left @ x @ right for left, right in zip(oo, b))
    dual = sum(left.T @ w @ right for left, right in zip(oo, b))
    np.testing.assert_allclose(value, expected, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(transpose, dual, atol=2e-12, rtol=2e-12)


def test_small_davidson_batch_leaves_room_for_orbital_fields():
    from gradscf.tddft.response_options import plan_response_memory

    # FP64, 1000 AO, 100 occupied, a triangular 2200-row table and a
    # padded four-component MO grid. Shape-only planning, no allocations.
    options = dict(rpa=True, max_subspace=80, resident_bytes=9_100_000_000,
                   grid_block_size=4096, orbital_grid_bytes=4_490_000_000)
    narrow = plan_response_memory(1000, 90000, 3, np.float64, 26000.,
                                  **options, batch_limit=3)
    generic = plan_response_memory(1000, 90000, 3, np.float64, 26000., **options)
    assert narrow.max_subspace == generic.max_subspace == 80
    assert narrow.batch_size == 3 and generic.batch_size == 32
    assert generic.orbital_grid_cache_bytes == 0
    assert narrow.orbital_grid_cache_bytes == options['orbital_grid_bytes']
    # The cache must be skipped if even a single grid point plus the
    # requested batch cannot coexist with it in the action budget.
    tight = plan_response_memory(1000, 90000, 3, np.float64, 21000.,
                                 **options, batch_limit=3)
    assert tight.orbital_grid_cache_bytes == 0 and tight.grid_block_size > 0


def test_only_known_linear_ri_operator_enables_residual_reuse():
    from test_restricted_response_math import _reference
    from gradscf.tddft._semilocal_response import SemilocalResponseFunctional

    m = _reference()
    i, j = np.tril_indices(4)
    m.df_factors = m.df_factors[:, i, j]
    vind = response.build_restricted_tdhf_operator(m, SemilocalResponseFunctional("hf"))
    assert vind.reuse_linear_action
    m.rep_tensor = jnp.zeros((4,)*4)
    m.df_factors = None
    assert not response.build_restricted_tdhf_operator(
        m, SemilocalResponseFunctional("hf")).reuse_linear_action


@pytest.mark.parametrize("fit", ["shared", "none", "distinct", "lr", "mixed"])
def test_ordered_ri_pair_matches_independent_rows_and_gradients(fit):
    # An ordered DF source need not be symmetric in the AO indices.
    rng = np.random.default_rng(489)
    inputs = tuple(jnp.asarray(.2*rng.normal(size=s)) for s in
                   [(17, 7, 7), (13, 7, 7), (7, 2), (7, 5), (3, 2, 5), (3, 2, 5), ()])
    directions = tuple(jnp.cos(x+.2) for x in inputs)

    def compute(paired):
        def loss(args):
            j, k, co, cv, x, y, alpha = args
            if fit == "mixed":
                i, a = np.tril_indices(7)
                k = k[:, i, a]
            action = build_restricted_lowrank_mo_response_action(
                j, k if fit in {"distinct", "mixed"} else j, co, cv, alpha,
                include_exchange=fit != "none", dtype=x.dtype,
                lr_factors=k if fit == "lr" else None, lr_correction=.3)

            def row(s, t):
                return (action(s, bottom_density=False, bottom_projection=False)
                        + action(t, bottom_density=True, bottom_projection=False))

            u, v = action.pair(x, y) if paired else (row(x, y), row(y, x))
            return jnp.sin(u).sum() + .37*jnp.cos(v).sum(), (u, v)

        return jax.jit(lambda a, d: jax.jvp(jax.value_and_grad(loss, has_aux=True),
                                           (a,), (d,)))(inputs, directions)

    for a, b in zip(jax.tree.leaves(compute(False)), jax.tree.leaves(compute(True)), strict=True):
        np.testing.assert_allclose(a, b, atol=2.e-11, rtol=2.e-11)


def test_dense_exchange_uses_bounded_tiles_including_overlapping_tail(monkeypatch):
    from gradscf.tddft import lowrank_response as ri

    width, scratch = ri.dense_response_layout(2601, 1000, 100, 32, 8)
    assert 1 <= width < 2601 and scratch <= 256 << 20
    # Force three panels (9, 9, 7) in a small problem with ordered factors.
    monkeypatch.setattr(ri, "dense_response_layout", lambda *a: (9, 0))
    rng = np.random.default_rng(372)
    arrays = tuple(jnp.asarray(rng.normal(size=s)) for s in
                   [(25, 2, 2), (25, 5, 5), (4, 2, 5)])

    def check(fn):
        def scalar(left, right, x):
            return jnp.sum(jnp.sin(.03 * fn(left, right, x)))
        return jax.jit(jax.value_and_grad(scalar, argnums=(0, 1, 2)))(*arrays)

    dense = check(lambda l, r, x: jnp.einsum("Qij,Qab,njb->nia", l, r, x))
    for a, b in zip(jax.tree.leaves(check(ri._dense_exchange)), jax.tree.leaves(dense), strict=True):
        np.testing.assert_allclose(a, b, atol=2.e-12, rtol=2.e-12)


def test_explicit_ri_rows_keep_their_own_tile_width_and_reserve_mapped_scratch():
    from gradscf.tddft.lowrank_response import packed_response_layout

    # A two-vector RPA block explicitly holds four X/Y rows. Only the
    # single-vector signature may hide eight parallel GMRES shifts.
    widths = [packed_response_layout(2000, 1000, 200, rows, 8) for rows in (2, 4, 16, 32)]
    mapped, explicit, full, maximum = widths
    assert explicit[0] > mapped[0] == full[0] >= maximum[0]
    assert max(w[1] for w in widths) == maximum[1] <= 256 << 20
    small = [packed_response_layout(15, 32, 4, n, 8) for n in (2, 4, 16)]
    assert small[0][1] <= small[1][1] <= small[2][1]


def test_packed_coulomb_cache_projects_once_and_differentiates(monkeypatch):
    from gradscf.integrals.molecular import jk

    args = _inputs()[:-1]

    def evaluate(cache):
        def loss(p, co, cv, x, y):
            action = build_restricted_lowrank_mo_response_action(
                p, None, co, cv, 0., include_exchange=False, dtype=p.dtype, cache_half=cache)
            a, b = action.pair(x, y)
            return jnp.sum(jnp.sin(a) + jnp.cos(b))
        return jax.jit(jax.value_and_grad(loss, argnums=tuple(range(len(args)))))(*args)

    expected = evaluate(False)

    def forbidden(*args, **kwargs):
        raise AssertionError("A cached Coulomb action must reuse its OV panel")

    monkeypatch.setattr(jk, "_sum_df_tiles", forbidden)
    for a, b in zip(jax.tree.leaves(evaluate(True)), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=2.e-11, rtol=2.e-11)


def test_packed_ri_casida_weighted_derivative_against_dense_and_reconverged_fd():
    from test_restricted_response_math import _reference
    from gradscf.tddft import casida
    from gradscf.tddft._semilocal_response import SemilocalResponseFunctional

    i, j = np.tril_indices(4)
    base = _reference().df_factors[:, i, j]
    direction = .07 * jnp.sin(jnp.arange(base.size).reshape(base.shape))
    weights = jnp.asarray([.31, -.47])

    def loss(t, packed):
        ref = _reference()
        raw = base + t*direction
        ref.df_factors = raw if packed else density_fitting.unpack_factors(raw, 4)
        vind = response.build_restricted_tdhf_operator(ref, SemilocalResponseFunctional("hf"))
        if not packed:
            # Compare with fresh residuals from the four ordered MO actions.
            vind.reuse_linear_action = False
        result = casida.solve_casida_from_tdhf_operator(
            vind.delta_eps, vind, nstates=2, davidson_tol=1.e-11)
        return jnp.where(result.converged, weights @ result.excitation_energies, jnp.nan)

    solve = jax.jit(lambda t: loss(t, True))
    val, fwd = jax.jvp(solve, (.0,), (1.,))
    rev = jax.grad(solve)(.0)
    ref, deriv = jax.jit(jax.value_and_grad(lambda t: loss(t, False)))(.0)
    h = 1.e-4
    fd = (solve(h) - solve(-h)) / (2*h)
    assert np.isfinite(val) and abs(float(deriv)) > 1.e-6
    np.testing.assert_allclose(val, ref, atol=2e-12, rtol=0.)
    np.testing.assert_allclose([fwd, rev], deriv, atol=2e-10, rtol=1e-8)
    np.testing.assert_allclose(rev, fd, atol=2e-9, rtol=2e-6)
