"""Analytic RI geometry products in Bohr, with fixed primitive parameters."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


def _case(cart, *, high=False):
    atom = "H 0 0 0; He .3 -.5 1.6"
    orbital = {"H": [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]]],
               "He": [[2, [.66, 1.]]]}
    auxiliary = {"H": [[1, [.86, 1.]], [2, [.6, 1.]]], "He": [[0, [.95, 1.]]]}
    if high:
        orbital["He"].extend([[3, [.84, 1.]], [4, [.47, 1.]]])
        auxiliary["H"].extend([[3, [.76, 1.]], [4, [.78, 1.]]])
    top, p = integrals.prepare_basis(atom, orbital, unit="Bohr", cart=cart)
    aux, a = integrals.prepare_basis(atom, auxiliary, unit="Bohr", cart=cart)
    return integrals.make_auxiliary_plan(top, aux), p, a


def _point(p, a):
    centers = jnp.concatenate((p.centers, a.centers))
    # Separate nominally coincident centers to exercise individual shell responses.
    x = jnp.arange(centers.size).reshape(centers.shape)
    return centers + .07*jnp.sin(x), .2*jnp.cos(1.+x)


def _bind(p, a, x):
    n = len(p.centers)
    return replace(p, centers=x[:n]), replace(a, centers=x[n:])


@pytest.mark.parametrize("cart", [True, False])
def test_ri_raw_geometry_first_and_second_products(cart):
    plan, p, a = _case(cart, high=True)
    x, u = _point(p, a)
    f = lambda r: plan.evaluate_geometry(*_bind(p, a, r))
    reference = lambda r: plan.evaluate(*_bind(p, a, r))
    v = jnp.sin(jnp.arange(x.size).reshape(x.shape)) * .1
    product = lambda r: jax.jvp(f, (r,), (v,))[1]
    primal, tangent = jax.jit(lambda r: jax.jvp(f, (r,), (u,)))(x)
    second = jax.jit(lambda r: jax.jvp(product, (r,), (u,))[1])(x)
    h = 1.e-4
    finite = jax.tree.map(lambda hi, lo: (hi-lo)/(2*h), reference(x+h*u), reference(x-h*u))
    mixed = jax.tree.map(lambda hi, lo: (hi-lo)/(2*h), product(x+h*u), product(x-h*u))
    for value, expected in zip(primal, reference(x)):
        np.testing.assert_allclose(value, expected, atol=2e-11, rtol=2e-11)
    for value, expected in zip(tangent+second, finite+mixed):
        np.testing.assert_allclose(value, expected, atol=3e-8, rtol=3e-7)

    # Distinct metric weights on opposite sides of the diagonal.
    weights = jax.tree.map(lambda t: jnp.cos(jnp.arange(t.size)).reshape(t.shape), primal)
    loss = lambda r: sum(jnp.vdot(w, z) for w, z in zip(weights, f(r)))
    grad, hvp = jax.jit(lambda r: jax.jvp(jax.grad(loss), (r,), (u,)))(x)
    for g, direction, values in ((grad, u, tangent), (hvp, v, second)):
        expected = sum(jnp.vdot(w, z) for w, z in zip(weights, values))
        np.testing.assert_allclose(jnp.vdot(g, direction), expected, atol=3e-9, rtol=3e-9)
        np.testing.assert_allclose(g.sum(axis=0), 0., atol=3e-9)


@pytest.mark.parametrize("cart", [True, False])
def test_ri_cholesky_response_tracks_auxiliary_centers(cart):
    plan, p, a = _case(cart)
    x, u = _point(p, a)
    # Move only auxiliary centers. A frozen metric gives the wrong response.
    u = u.at[:len(p.centers)].set(0.)
    factors = lambda r: plan.geometry_factors(*_bind(p, a, r))
    reference = lambda r: plan.factors(*_bind(p, a, r))
    loss = lambda r: jnp.sin(factors(r)).sum()
    grad = jax.jit(jax.grad(loss))
    h = 1.e-4
    value, tangent = jax.jit(lambda r: jax.jvp(factors, (r,), (u,)))(x)
    g, hvp = jax.jvp(grad, (x,), (u,))
    np.testing.assert_allclose(value, reference(x), atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(tangent, (reference(x+h*u)-reference(x-h*u))/(2*h),
                               atol=3e-8, rtol=3e-7)
    np.testing.assert_allclose(jnp.vdot(g, u), jnp.vdot(tangent, jnp.cos(value)),
                               atol=3e-9, rtol=3e-9)
    np.testing.assert_allclose(hvp, (grad(x+h*u)-grad(x-h*u))/(2*h), atol=3e-7, rtol=3e-6)
    # Reverse over forward exercises transposition of the bilinear second product.
    reverse = jax.grad(lambda r: jax.jvp(loss, (r,), (u,))[1])(x)
    np.testing.assert_allclose(reverse, hvp, atol=3e-8, rtol=3e-8)


def test_ri_geometry_rank_and_unsupported_ad():
    plan, p, a = _case(False)
    with pytest.raises(ValueError, match="full-rank"):
        plan.geometry_factors(p, a, lindep=1.e3)
    failed = jax.jit(lambda r: plan.geometry_factors(p, replace(a, centers=r), lindep=1.e3))(a.centers)
    assert jnp.all(jnp.isnan(failed))
    with pytest.raises(NotImplementedError, match="exponent/coefficient"):
        jax.grad(lambda e: plan.geometry_factors(p, replace(a, exponents=e)).sum())(a.exponents)
    with pytest.raises(NotImplementedError, match="exponent/coefficient"):
        jax.grad(lambda c: plan.geometry_factors(replace(p, coefficients=c), a).sum())(p.coefficients)
    x, u = _point(p, a)
    f = lambda t: plan.evaluate_geometry(*_bind(p, a, x+t*u))[1].sum()
    with pytest.raises(NotImplementedError, match="Third RI"):
        jax.jacfwd(jax.jacfwd(jax.jacfwd(f)))(0.)


def test_ri_geometry_batched_pullback_and_moving_rank():
    atom = "H 0 0 0; H 0 0 1.4"
    top, p = integrals.prepare_basis(atom, "sto-3g", unit="Bohr")
    aux, a = integrals.prepare_basis(atom, {"H": [[0, [.8, 1.]]]}, unit="Bohr")
    plan = integrals.make_auxiliary_plan(top, aux)
    factors = lambda r: plan.geometry_factors(p, replace(a, centers=r))
    value, pull = jax.vjp(factors, a.centers)
    weights = jnp.stack((value, jnp.cos(value)))
    batch = jax.jit(jax.vmap(pull))(weights)[0]
    for i in range(2):
        np.testing.assert_allclose(batch[i], pull(weights[i])[0], atol=2e-10, rtol=2e-10)
    # A physical rank change in the same trace must invalidate the fit.
    repeated = jnp.zeros_like(a.centers)
    compiled = jax.jit(factors)
    assert jnp.all(jnp.isfinite(compiled(a.centers)))
    assert jnp.all(jnp.isnan(compiled(repeated)))
    with pytest.raises(ValueError, match="full-rank"):
        factors(repeated)


@pytest.mark.parametrize("cart", [True, False])
def test_cuda_ri_geometry_high_shell_parity(cart):
    from gradscf.integrals._native import register_integrals

    if not hasattr(register_integrals(), "GradSCFLibintXRIGeometryCUDA"):
        pytest.skip("CUDA RI geometry extension required")
    try:
        gpu = jax.devices("gpu")[0]
    except RuntimeError as error:
        if "Unknown backend" in str(error) or "No visible GPU devices" in str(error):
            pytest.skip("No CUDA device visible to JAX")
        raise
    if "rocm" in gpu.client.platform_version.lower():
        pytest.skip("CUDA required")

    def run(device):
        with jax.default_device(device):
            plan, p, a = _case(cart, high=True)
            x, u = _point(p, a)
            raw = lambda r: plan.evaluate_geometry(*_bind(p, a, r))
            tangent = lambda r: jax.jvp(raw, (r,), (u,))[1]
            loss = lambda r: jnp.sin(plan.geometry_factors(*_bind(p, a, r))).sum()

            def products(r):
                return (jax.jvp(tangent, (r,), (u,)),
                        jax.jvp(jax.value_and_grad(loss), (r,), (u,)))

            lowered = jax.jit(products).lower(x)
            if device == gpu:
                calls = [line for line in lowered.as_text().splitlines()
                         if "gradscf_libintx_ri_geometry_cuda_v1" in line]
                for order in (3, 4):
                    for transpose in (0, 1):
                        # Both the metric and the 3c rows must reach this mode.
                        assert sum(f"derivative = {order}" in line and f"transpose = {transpose}" in line
                                   for line in calls) >= 2
            return jax.tree.leaves(lowered.compile()(x))

    expected = run(jax.devices("cpu")[0])
    observed = run(gpu)
    for got, want in zip(observed, expected):
        assert got.devices() == {gpu}
        np.testing.assert_allclose(got, want, atol=3e-8, rtol=3e-8)
