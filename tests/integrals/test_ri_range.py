"""Static erf-Coulomb RI, with geometry and basis products in bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from test_cuda_ri import gpu


ATOM = "H 0 0 0; H .1 .2 1.6"
OMEGA = .45


def _system(cart=False):
    top, p = integrals.prepare_basis(ATOM, "def2-svp", cart=cart, unit="Bohr")
    aux, a = integrals.prepare_basis(ATOM, "weigend", cart=cart, unit="Bohr")
    return top, aux, p, a


@pytest.mark.parametrize("cart", [False, True])
def test_range_metric_and_vertices_match_pyscf(cart):
    pytest.importorskip("pyscf")
    from pyscf import df, gto

    from test_cuda_ri import _case, _ATOM, _ORB, _AUX
    base, p, a = _case(cart)
    plan = replace(base, omega=OMEGA)
    assert plan.omega == OMEGA
    metric, three = plan.evaluate(p, a)
    kwargs = dict(atom=_ATOM, unit="Bohr", cart=cart, verbose=0)
    mol = gto.M(basis=_ORB, **kwargs)
    amol = gto.M(basis=_AUX, **kwargs)
    with mol.with_range_coulomb(OMEGA), amol.with_range_coulomb(OMEGA):
        np.testing.assert_allclose(metric, amol.intor("int2c2e"), rtol=2.e-11, atol=2.e-10)
        np.testing.assert_allclose(three, df.incore.aux_e2(mol, amol, aosym="s2ij").T,
                                   rtol=2.e-11, atol=2.e-10)


def test_static_range_and_metric_identity():
    top, aux, p, a = _system()
    bare = integrals.make_auxiliary_plan(top, aux)
    plan = replace(bare, omega=OMEGA)
    metric = plan.metric_factor(p, a)
    for other in (bare, replace(plan, omega=.35)):
        with pytest.raises(ValueError, match="signature"):
            other.factors(p, a, metric_factor=metric)
    b = plan.factors(p, a)
    np.testing.assert_allclose(plan.factors(p, a, metric_factor=metric), b, atol=2.e-10, rtol=2.e-10)
    cpu = replace(plan, integral_device="cpu")
    np.testing.assert_allclose(cpu.host_factors(p, a, max_rows=5), b, atol=2.e-10, rtol=2.e-10)
    np.testing.assert_allclose(cpu.factors(p, a), b, atol=2.e-10, rtol=2.e-10)
    assert not np.allclose(bare.evaluate(p, a)[0], plan.evaluate(p, a)[0])
    for invalid in (-.1, np.inf, np.nan, 1.e200, True, jnp.asarray(.3)):
        with pytest.raises((ValueError, TypeError), match="omega"):
            replace(plan, omega=invalid)
    with pytest.raises(NotImplementedError, match="static"):
        jax.jit(lambda w: replace(plan, omega=w).evaluate(p, a))(OMEGA)


def test_range_refuses_outdated_kernel(monkeypatch):
    from gradscf.integrals.backends.native import density_fitting as backend

    top, aux, p, a = _system()
    monkeypatch.setattr(backend, "register_integrals", lambda: object())
    with pytest.raises(NotImplementedError, match="positive omega"):
        integrals.make_auxiliary_plan(top, aux, omega=OMEGA, integral_device="gpu")
    with pytest.raises(RuntimeError, match="positive omega"):
        integrals.make_auxiliary_plan(top, aux, omega=OMEGA, integral_device="cpu").evaluate(p, a)


def test_range_fixed_metric_orbital_response():
    from test_ri_geometry import _case

    base, p, a = _case(False)
    plan = replace(base, omega=OMEGA)
    metric = plan.metric_factor(p, a)

    def loss(x):
        values = replace(p, coefficients=(p.coefficients[0].at[0, 0].add(x[0]), *p.coefficients[1:]),
                         exponents=(p.exponents[0].at[0].add(x[1]), *p.exponents[1:]))
        return jnp.sin(plan.factors(values, a, metric_factor=metric)).sum()

    x = jnp.zeros(2)
    g = jax.jit(jax.grad(loss))(x)
    for i, direction in enumerate(jnp.eye(2)):
        h = 1.e-4
        fd = (loss(h*direction)-loss(-h*direction))/(2*h)
        np.testing.assert_allclose(g[i], fd, rtol=3.e-7, atol=3.e-8)
        np.testing.assert_allclose(jax.jvp(loss, (x,), (direction,))[1], g[i], atol=1.e-10)


def test_range_geometry_and_mo_projection_response():
    from gradscf.ao2mo import transform_df_factors
    from test_ri_geometry import _case, _point, _bind

    base, p, a = _case(False)
    plan = replace(base, omega=OMEGA)
    x, u = _point(p, a)
    left = jnp.cos(jnp.arange(plan.orbital.nao * 2)).reshape(-1, 2)
    right = left[:, ::-1] * .4

    def projected(r):
        return plan.geometry_mo_factors(*_bind(p, a, r), left, right)

    def raw(r):
        return transform_df_factors(plan.factors(*_bind(p, a, r)), left, right)

    value, tangent = jax.jit(lambda r: jax.jvp(projected, (r,), (u,)))(x)
    np.testing.assert_allclose(value, raw(x), rtol=1.e-10, atol=1.e-10)
    h = 1.e-4
    np.testing.assert_allclose(tangent, (raw(x+h*u)-raw(x-h*u))/(2*h), atol=3.e-8, rtol=3.e-7)
    grad = jax.jit(jax.grad(lambda r: jnp.sin(projected(r)).sum()))
    g, hvp = jax.jvp(grad, (x,), (u,))
    np.testing.assert_allclose(jnp.vdot(g, u), jnp.vdot(jnp.cos(value), tangent), atol=3.e-9)
    np.testing.assert_allclose(hvp, (grad(x+h*u)-grad(x-h*u))/(2*h), atol=3.e-7, rtol=3.e-6)


@pytest.mark.parametrize("cart", [False, True])
def test_cuda_range_ri_spdfg(gpu, cart):
    from test_cuda_ri import _case

    with jax.default_device(jax.devices("cpu")[0]):
        plan, p, a = _case(cart)
        plan = replace(plan, omega=OMEGA)
        expected = jax.tree.map(np.asarray, plan.evaluate(p, a))
    with jax.default_device(gpu):
        strict = replace(plan, integral_device="gpu")
        p, a = jax.device_put((p, a), gpu)
        lowered = jax.jit(strict.evaluate).lower(p, a)
        ir = lowered.as_text()
        assert ir.count("gradscf_libintx_ri_cuda_v1") == 2 and "python" not in ir.lower()
        for got, ref in zip(lowered.compile()(p, a), expected):
            assert got.device == gpu
            np.testing.assert_allclose(got, ref, rtol=3.e-10, atol=3.e-10)


def test_cuda_range_ri_geometry_basis_and_projection(gpu):
    from test_ri_geometry import _case
    from test_ri_device_policy import _response

    with jax.default_device(jax.devices("cpu")[0]):
        base, p, a = _case(False)
        plan = replace(base, omega=OMEGA)
        expected = jax.tree.map(np.asarray, _response(plan, p, a)[1])
    with jax.default_device(gpu):
        p, a = jax.device_put((p, a), gpu)
        for route, reference in (("auto", expected), ("gpu", expected[0])):
            ir, actual = _response(replace(plan, integral_device=route), p, a)
            assert "gradscf_libintx_ri" in ir
            if route == "gpu":
                assert "python" not in ir.lower()
            for got, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True):
                assert got.device == gpu
                np.testing.assert_allclose(got, ref, atol=3.e-8, rtol=3.e-8)


def test_range_redundant_auxiliary_rows_use_identical_fixed_and_live_whitening():
    top, p = integrals.prepare_basis(ATOM, "sto-3g", unit="Bohr", cart=False)
    aux, a = integrals.prepare_basis(ATOM, {"H": [[0, [.71, 1.]], [0, [.71, 1.]]]},
                                     unit="Bohr", cart=False)
    plan = integrals.make_auxiliary_plan(top, aux, omega=.33)
    metric, three = plan.evaluate(p, a)
    values, vectors = np.linalg.eigh(metric)
    keep = values > 1.e-10
    assert keep.sum() == 2
    expected = (vectors[:, keep] / np.sqrt(values[keep])) @ vectors[:, keep].T @ three
    live = plan.geometry_factors(p, a, lindep=1.e-10)
    cache = plan.metric_factor(p, a, lindep=1.e-10)
    for factors in (live, plan.factors(p, a, lindep=1.e-10),
                    plan.host_factors(p, a, lindep=1.e-10, max_rows=1),
                    plan.factors(p, a, lindep=1.e-10, metric_factor=cache)):
        np.testing.assert_allclose(factors, expected, atol=3.e-11, rtol=3.e-11)

    def loss(t):
        moved = replace(a, centers=a.centers.at[:2, 0].add(t))
        return jnp.sin(plan.geometry_factors(p, moved, lindep=1.e-10)).sum()

    grad = jax.jit(jax.grad(loss))
    h = 1.e-4
    g, hvp = jax.jvp(grad, (0.,), (1.,))
    np.testing.assert_allclose(g, (loss(h)-loss(-h))/(2*h), atol=2.e-8, rtol=1.e-7)
    np.testing.assert_allclose(hvp, (grad(h)-grad(-h))/(2*h), atol=2.e-7, rtol=1.e-6)


def test_range_spectral_response_allows_internal_degeneracies():
    from gradscf.integrals.molecular.density_fitting import _range_whitener

    rng = np.random.default_rng(44)
    x = jnp.diag(jnp.array([.02, .02, .5, .5, 2.]))
    u, w = (jnp.asarray(rng.normal(size=(5, 5))) for _ in range(2))
    u = .02 * (u+u.T)
    weight = w + w.T

    def value(y):
        return jnp.vdot(weight, _range_whitener(y, .1))

    g = jax.jit(jax.grad(value))
    h = 1.e-4
    grad, hvp = jax.jvp(g, (x,), (u,))
    np.testing.assert_allclose(jnp.vdot(grad, u), (value(x+h*u)-value(x-h*u))/(2*h),
                               rtol=1.e-8, atol=1.e-9)
    np.testing.assert_allclose(hvp, (g(x+h*u)-g(x-h*u))/(2*h), rtol=2.e-7, atol=2.e-8)
    np.testing.assert_allclose(jax.grad(lambda y: jax.jvp(value, (y,), (u,))[1])(x), hvp,
                               rtol=2.e-10, atol=2.e-10)
    boundary = x.at[0, 0].set(.1)
    assert not np.isfinite(g(boundary)).all()
    with pytest.raises(ValueError, match="cutoff"):
        jax.grad(value)(boundary)


def test_range_truncation_keeps_static_shape_across_ranks():
    from gradscf.integrals.molecular.density_fitting import _range_whitener

    eig = jnp.array([[.01, .02, 4.], [.25, .02, 4.], [.25, 1., 4.]])
    batch = jax.vmap(jnp.diag)(eig)
    apply = jax.jit(jax.vmap(lambda x: _range_whitener(x, .1)))
    actual = apply(batch)
    assert actual.shape == batch.shape
    assert actual.device == batch.device
    expected = jax.vmap(jnp.diag)(jnp.where(eig > .1, 1/jnp.sqrt(eig), 0.))
    np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=1.e-12)
    with pytest.raises(ValueError, match="retained mode"):
        _range_whitener(jnp.zeros((3, 3)), .1)
    assert jnp.isnan(apply(jnp.zeros_like(batch))).all()
