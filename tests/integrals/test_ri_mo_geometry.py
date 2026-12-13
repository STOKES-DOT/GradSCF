"""Joint RI coordinate and MO response in FP64 with shell centers in Bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ao2mo, integrals
from test_cuda_ri import gpu
from test_ri_geometry import _bind, _case, _point


def _program(cart, reference=False):
    plan, p, a = _case(cart, high=True)
    centers, velocity = _point(p, a)
    n, m = plan.orbital.nao, plan.auxiliary.nao
    rng = np.random.default_rng(303)
    # Exercise both orientations of the smaller MO panel.
    widths = (2, 3) if cart else (3, 2)
    l, r = (jnp.asarray(rng.normal(scale=.12, size=(n, w))) for w in widths)
    point = (centers, l, r)
    direction = (velocity, .02*jnp.sin(l+1.), .1*jnp.cos(r-1.))

    def loss(args):
        coords, left, right = args
        orb, aux = _bind(p, a, coords)
        if reference:
            factors = ao2mo.transform_df_factors(plan.geometry_factors(orb, aux), left, right)
        else:
            factors = plan.geometry_mo_factors(orb, aux, left, right)
        assert factors.shape == (m, *widths)
        weights = jnp.cos(.31*jnp.arange(factors.size)).reshape(factors.shape)
        return jnp.vdot(weights, jnp.sin(factors)), factors

    op = jax.value_and_grad(loss, has_aux=True)
    lowered = jax.jit(lambda x, u: jax.jvp(op, (x,), (u,))).lower(point, direction)
    if centers.device.platform == "gpu":
        hlo = lowered.as_text()
        calls = [s for s in hlo.splitlines() if "gradscf_libintx_ri_project_geometry_cuda_v1" in s]
        for order, transpose in ((5, 0), (5, 2), (6, 2)):
            assert any(f"derivative = {order}" in s and f"transpose = {transpose}" in s for s in calls)
        assert "gradscf_libintx_ri_geometry_cuda_v1" in hlo
        assert f"tensor<{m}x{n*(n+1)//2}xf64>" not in hlo
    return lowered.compile(), point, direction


@pytest.mark.parametrize("cart", [True, False])
@pytest.mark.parametrize("platform", ["cpu", "gpu"])
def test_ri_mo_response_matches_whiten_first(request, platform, cart):
    device = jax.devices("cpu")[0] if platform == "cpu" else request.getfixturevalue("gpu")
    with jax.default_device(jax.devices("cpu")[0]):
        reference, x, u = _program(cart, reference=True)
        expected = reference(x, u)
    with jax.default_device(device):
        run, point, direction = _program(cart)
        actual = run(point, direction)
        for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            assert got.devices() == {device} and got.dtype == jnp.float64
            np.testing.assert_allclose(got, want, atol=3e-8, rtol=3e-8)

        # Differentiate the displaced primal and both center and MO gradients.
        h = 1e-4
        plus, minus = (run(jax.tree.map(lambda x, u: x+s*h*u, point, direction), direction)[0]
                       for s in (1., -1.))
        fd = jax.tree.map(lambda a, b: (a-b)/(2*h), plus, minus)
        for got, want in zip(jax.tree.leaves(actual[1]), jax.tree.leaves(fd)):
            np.testing.assert_allclose(got, want, atol=3e-7, rtol=3e-6)


def test_ri_mo_rank_and_unsupported_derivatives():
    atom = "H 0 0 0; H 0 0 1.4"
    top, p = integrals.prepare_basis(atom, "sto-3g", unit="Bohr")
    aux, a = integrals.prepare_basis(atom, {"H": [[0, [.8, 1.]]]}, unit="Bohr")
    plan = integrals.make_auxiliary_plan(top, aux)
    left = jnp.array([[.7], [.2]])
    right = jnp.eye(2)

    def factors(p, a):
        return plan.geometry_mo_factors(p, a, left, right)

    singular = replace(a, centers=jnp.zeros_like(a.centers))
    with pytest.raises(ValueError, match="full-rank"):
        factors(p, singular)
    compiled = jax.jit(lambda r: factors(p, replace(a, centers=r)))
    assert jnp.isfinite(compiled(a.centers)).all()
    assert jnp.isnan(compiled(singular.centers)).all()
    with pytest.raises(NotImplementedError, match="exponent|coefficient|basis"):
        jax.grad(lambda c: factors(replace(p, coefficients=c), a).sum())(p.coefficients)
    with pytest.raises(NotImplementedError, match="exponent|coefficient|basis"):
        jax.grad(lambda e: factors(p, replace(a, exponents=e)).sum())(a.exponents)
    x, u = _point(p, a)
    loss = lambda t: factors(*_bind(p, a, x+t*u)).sum()
    with pytest.raises(NotImplementedError, match="Third RI"):
        jax.jacfwd(jax.jacfwd(jax.jacfwd(loss)))(0.)


@pytest.mark.parametrize("platform", ["cpu", "gpu"])
def test_ri_mo_second_directions_and_separate_pullbacks(request, platform):
    """Isolate both cross terms and the transpose of the joint JVP."""
    device = jax.devices("cpu")[0] if platform == "cpu" else request.getfixturevalue("gpu")
    with jax.default_device(device):
        plan, p, a = _case(False)
        x, u = _point(p, a)
        c = jnp.sin(jnp.arange(plan.orbital.nao, dtype=x.dtype))[:, None]
        v = .03*jnp.cos(c)
        right = jnp.concatenate((c, v), axis=1)

        def loss(r, left, reference):
            q, b = _bind(p, a, r)
            if reference:
                y = ao2mo.transform_df_factors(plan.geometry_factors(q, b), left, right)
            else:
                y = plan.geometry_mo_factors(q, b, left, right)
            return jnp.sin(y).sum()

        def products(r, left, reference):
            f = lambda s, z: loss(s, z, reference)
            df = lambda s, z: jax.jvp(f, (s, z), (u, v))[1]
            second = jax.jvp(df, (r, left), (.37*u, -.28*v))[1]
            mixed = jax.jvp(lambda s: jax.grad(f, 1)(s, left), (r,), (u,))[1]
            cross = jax.jvp(lambda z: jax.grad(f, 0)(r, z), (left,), (v,))[1]
            return second, mixed, cross, jax.grad(df, (0, 1))(r, left)

        op = jax.jit(products, static_argnums=2)
        expected = op(x, c, True)
        candidate = op.lower(x, c, False)
        if platform == "gpu":
            calls = [line for line in candidate.as_text().splitlines()
                     if "gradscf_libintx_ri_project_geometry_cuda_v1" in line]
            for order, mode in ((6, 0), (3, 1), (3, 2)):
                assert any(f"derivative = {order}" in s and f"transpose = {mode}" in s for s in calls)
        observed = candidate.compile()(x, c)
        for got, want in zip(jax.tree.leaves(observed), jax.tree.leaves(expected)):
            np.testing.assert_allclose(got, want, atol=3.e-9, rtol=3.e-9)
        np.testing.assert_allclose(jnp.vdot(observed[1], v), jnp.vdot(observed[2], u), atol=2.e-10)
