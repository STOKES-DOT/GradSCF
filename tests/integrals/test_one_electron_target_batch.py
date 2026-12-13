"""Multi-target one-electron coordinate pullbacks, FP64 and bohr."""
from dataclasses import replace
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


def _problem(operator, cart, count):
    top, p = integrals.prepare_basis(
        "H 0 0 0; He .2 -.1 1.7", unit="Bohr", cart=cart,
        basis={"H": [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]], [2, [.6, 1.]]],
               "He": [[3, [.66, 1.]], [4, [.58, 1.]]]})
    plan = integrals.make_plan(top)
    x = jnp.concatenate((p.nuclear_coords, p.centers, jnp.array([[.13, .25, .06]])))

    def value(r):
        moving = replace(p, nuclear_coords=r[:2], centers=r[2:-1])
        origin = r[-1] if operator in ("dipole", "rinv") else None
        return plan.evaluate(operator, moving, origin=origin)

    rng = np.random.default_rng(392)
    u = jnp.asarray(rng.normal(size=x.shape) * .07)
    weights = jnp.asarray(rng.normal(size=(count, *value(x).shape)) * .1)
    return value, x, u, weights


@pytest.mark.parametrize("cart", [False, True])
@pytest.mark.parametrize("operator", ["overlap", "kinetic", "nuclear", "dipole", "rinv"])
def test_shared_geometry_targets(operator, cart):
    value, x, u, weights = _problem(operator, cart, 9)

    def pull(r, w):
        return jax.vmap(jax.vjp(value, r)[1])(w)[0]

    def paired(r, w):
        return jax.jvp(lambda q: pull(q, w), (r,), (u,))

    lowered = jax.jit(paired).lower(x, weights)
    g, hv = lowered.compile()(x, weights)
    serial = jax.jit(lambda w: jax.grad(lambda q: jnp.vdot(w, value(q)))(x))
    np.testing.assert_allclose(g, jnp.stack([serial(w) for w in weights]), atol=2e-10, rtol=2e-10)
    h = 1.e-4
    fd = (pull(x+h*u, weights) - pull(x-h*u, weights)) / (2*h)
    np.testing.assert_allclose(hv, fd, atol=3e-8, rtol=3e-7)
    # Transposing a grouped adjoint must leave one answer per independent weight.
    grad_w = jax.grad(lambda w: jnp.sum(pull(x, w)*u))(weights)
    expected = jax.jvp(value, (x,), (u,))[1]
    np.testing.assert_allclose(grad_w, jnp.broadcast_to(expected, weights.shape), atol=2e-10)
    if g.device.platform != "cpu":
        return  # CUDA goes through the host bridge, not a visible CPU FFI call.
    for name in ("geometry_vjp", "geometry_hessian_vjp"):
        calls = [s for s in lowered.as_text().splitlines() if f"gradscf_{name}_cpu" in s]
        assert any("-> tensor<8x" in s for s in calls), calls


@pytest.mark.skipif(os.getenv("GRADSCF_EXPECT_DIAGNOSTICS") != "1", reason="diagnostic library only")
@pytest.mark.parametrize("operator", ["overlap", "kinetic", "nuclear", "dipole", "rinv"])
def test_one_electron_traversal_count(operator, monkeypatch):
    from gradscf.integrals._native.diagnostics import get_counts, reset_counts

    monkeypatch.setenv("GRADSCF_NATIVE_THREADS", "2")
    value, x, _, weights = _problem(operator, False, 4)

    def combined(r, w):
        return jax.vmap(jax.vjp(value, r)[1])(w)[0]

    execute = jax.jit(combined).lower(x, weights).compile()
    reset_counts()
    jax.block_until_ready(execute(x, weights))
    counts = get_counts()["families"]["one_electron"]
    # Five shells. Nuclear uses one Rinv derivative per nonzero charge,
    # dipole also needs the overlap for its origin derivative.
    assert counts["evaluations"] == 5**2 * (2 if operator in ("dipole", "nuclear") else 1)


def test_grouped_hessian_shared_direction_and_outer_geometry():
    value, x, u, weights = _problem("overlap", True, 3)

    def group(r, direction):
        def push(q):
            return jax.jvp(value, (q,), (direction,))[1]
        return jax.vmap(jax.vjp(push, r)[1])(weights)[0]

    # The common direction receives the sum of the target adjoints.
    seed = jnp.sin(jnp.arange(3 * x.size).reshape((3, *x.shape)))
    observed = jax.jit(jax.grad(lambda v: jnp.sum(group(x, v)*seed)))(u)
    expected = sum(jax.jvp(jax.grad(lambda r: jnp.vdot(w, value(r))), (x,), (v,))[1]
                   for w, v in zip(weights, seed))
    np.testing.assert_allclose(observed, expected, atol=2e-10)
    higher = jax.jit(lambda r: jax.jvp(lambda q: group(q, u), (r,), (u,))[1])(x)
    step = 1e-4
    fd = (group(x+step*u, u) - group(x-step*u, u)) / (2*step)
    np.testing.assert_allclose(higher, fd, atol=3e-8, rtol=3e-7)
