"""Fixed positive-omega direct J/K on s–g shells, FP64 and Bohr."""
from dataclasses import replace
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.backends.native.autodiff import libintx_jk
from test_libintx_geometry_gpu import _inputs, _SCHWARZ, _TARGET, devices


@pytest.mark.parametrize("cart", [True, False], ids=["cartesian", "spherical"])
@pytest.mark.parametrize("screened", [False, True], ids=["bare", "schwarz"])
def test_long_range_jk_geometry(cart, screened):
    """J/K and coordinate JVP, with gradient and HVP isolated to gggg."""
    cpu = jax.devices("cpu")[0]
    mode = os.getenv("GRADSCF_MATRIX_MODE", "strict" if jax.default_backend() == "gpu" else "cpu")
    target = cpu if mode == "cpu" else jax.devices("gpu")[0]
    route = {"cpu": "cpu", "strict": "gpu", "hybrid": "cpu"}[mode]
    cutoff = (.2 if cart else .05) if screened else 0.
    omega = .33

    with jax.default_device(cpu):
        plan, (p, d, u, weights, mask) = _inputs(cart, screened=screened)
        assert set(plan.topology.angular_momenta) == set(range(5))
        inputs = p, d, u, weights[-1], mask

    def build(device, threshold, *, finite=False):
        def action(p, d, u, w, mask):
            def loss(x):
                moving = replace(p, nuclear_coords=x, centers=x[jnp.array([0, 0, 0, 0, 1, 1])])
                jk = jnp.stack(plan.get_jk(moving, d, omega=omega, workers=2,
                    screening_threshold=threshold, screen_density=mask, integral_device=device))
                return jnp.vdot(w, jk), jk
            gradient = jax.grad(loss, has_aux=True)
            if finite:
                return gradient(p.nuclear_coords)
            return jax.jvp(gradient, (p.nuclear_coords,), (u,))
        return jax.jit(action)

    with jax.default_device(cpu):
        cpu_run = build("cpu", cutoff)
        (grad, jk), (hvp, djk) = cpu_run(*inputs)
        assert np.linalg.norm(grad) > 1.e-8 and np.linalg.norm(hvp) > 1.e-8
        if screened:
            full = build("cpu", 0.)(*inputs)[0][1]
            assert np.max(np.abs(full - jk)) > 1.e-6
        else:
            eri = plan.evaluate("eri", p, omega=omega)
            dense = jnp.stack((jnp.einsum("pqrs,brs->bpq", eri, d),
                               jnp.einsum("prqs,brs->bpq", eri, d)))
            np.testing.assert_allclose(jk, dense, atol=3.e-10, rtol=3.e-10)
        h = 1.e-4
        gradient = build("cpu", cutoff, finite=True)
        plus, minus = [gradient(replace(p, nuclear_coords=p.nuclear_coords+h*sign*u),
                                *inputs[1:]) for sign in (1, -1)]
        fd = {}
        for name, hi, lo, ref in zip(("hvp", "jvp"), plus, minus, (hvp, djk)):
            derivative = (hi-lo)/(2*h)
            np.testing.assert_allclose(derivative, ref, atol=3.e-8, rtol=3.e-7)
            fd[name] = float(np.max(np.abs(np.asarray(derivative-ref))))
        expected = tuple(map(np.asarray, (grad, jk, hvp, djk)))

    with jax.default_device(target):
        args = jax.device_put(inputs, target)
        lowered = build(route, cutoff).lower(*args)
        hlo = lowered.as_text().lower()
        assert (_TARGET in hlo) == (mode == "strict")
        assert (_SCHWARZ in hlo) == (mode == "strict" and screened)
        assert ("callback" in hlo) == (mode == "hybrid")
        actual = jax.tree.leaves(lowered.compile()(*args))
        errors = {}
        for name, got, ref in zip(("grad", "jk", "hvp", "jvp"), actual, expected, strict=True):
            assert got.device == target
            np.testing.assert_allclose(got, ref, atol=3.e-9, rtol=3.e-9)
            errors[name] = float(np.max(np.abs(np.asarray(got) - ref)))
    print("RANGE", json.dumps(dict(mode=mode, cart=cart, cutoff=cutoff, omega=omega,
                                   errors=errors, cpu_fd=fd)), flush=True)


def test_positive_range_and_zero_sentinel():
    """For a normalized same-center s quartet the exact ratio is omega/sqrt(omega²+alpha)."""
    mode = os.getenv("GRADSCF_MATRIX_MODE", "strict" if jax.default_backend() == "gpu" else "cpu")
    target = jax.devices("cpu" if mode == "cpu" else "gpu")[0]
    route = {"cpu": "cpu", "strict": "gpu", "hybrid": "cpu"}[mode]
    with jax.default_device(target):
        alpha = .71
        top, p = integrals.prepare_basis("He 0 0 0", [[0, [alpha, 1.]]], unit="Bohr")
        plan = integrals.make_plan(top)
        for omega in (0., 1.e-5, .33, 10.):
            actual = plan.get_jk(p, jnp.ones((1, 1)), omega=omega, integral_device=route)
            ratio = omega / np.sqrt(omega**2+alpha) if omega else 1.
            expected = 2*np.sqrt(alpha / np.pi)*ratio
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-14)


def test_legacy_v4_routes_nonzero_omega_to_host(devices, monkeypatch):
    """Even a range-aware GPU must select the host arm under a legacy capability."""
    from test_direct_device_policy import _system

    _, gpu = devices
    monkeypatch.setattr(libintx_jk, "cuda_range_available", lambda: False)
    with jax.default_device(gpu):
        basis, dm = _system()
        plan, p = basis.plan, basis.parameters
        with pytest.raises(NotImplementedError, match="omega"):
            plan.get_jk(p, dm, omega=.21, integral_device="gpu")

        # A sentinel makes the branch choice observable even if the installed
        # CUDA kernel is capable of returning the correct long-range value.
        atoms, shells, env = plan.pack(p)
        lower = libintx_jk.cuda_jk_rule(tuple(map(tuple, atoms)), tuple(map(tuple, shells)),
                                        plan.topology.cart, 0., True, True)
        def host(env, density):
            return jnp.full((2, *density.shape), jnp.nan, density.dtype)
        action = jax.jit(lambda e: lower(False, host, e, dm[None]))
        assert np.isfinite(action(env)).all()
        assert np.isnan(action(env.at[8].set(.21))).all()
