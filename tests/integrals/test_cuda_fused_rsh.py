"""Strict GPU CAM exchange against separate CPU contractions and derivatives."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals._native import register_integrals
from gradscf.integrals.backends.native.autodiff import libintx_jk
from gradscf.integrals.backends.native.jk import NativeDirectBasis
from gradscf.scf.rsh import _direct_rsh_jk
from test_libintx_geometry_gpu import _inputs, devices


@pytest.mark.parametrize("cart,cutoff,partial", [(False, 0., False), (True, .2, False),
                                                 (False, .05, True)])
def test_cam_exchange_masks_and_response(devices, monkeypatch, cart, cutoff, partial):
    cpu, gpu = devices
    if not hasattr(register_integrals(), "GradSCFLibintXJKRSHCUDA"):
        pytest.skip("Build the optional joint full-range and erf CUDA kernel")
    if partial:
        monkeypatch.setattr(libintx_jk, "_PAIR_CACHE_BYTES", 4096)
    with jax.default_device(cpu):
        plan, (p, d, u, weights, screen) = _inputs(cart, screened=bool(cutoff))

    def calc(device):
        def evaluate(p, d, u, w, screen):
            def loss(x, dm):
                moving = replace(p, nuclear_coords=x, centers=x[jnp.array([0, 0, 0, 0, 1, 1])])
                basis = NativeDirectBasis(plan, moving, integral_device=device)
                jk = _direct_rsh_jk(basis, dm, (.33, .65, .19),
                                    screening_threshold=cutoff, screen_density=screen)
                values = jnp.stack(jk)
                return jnp.vdot(w, values), values

            derivative = jax.grad(loss, argnums=(0, 1), has_aux=True)
            return jax.jvp(derivative, (p.nuclear_coords, d), (u, .12*d))
        return jax.jit(evaluate)

    args = p, d, u, weights[1], screen
    with jax.default_device(cpu):
        expected = jax.device_get(calc("cpu")(*args))
    with jax.default_device(gpu):
        values = jax.device_put(args, gpu)
        lowered = calc("gpu").lower(*values)
        hlo = lowered.as_text().lower()
        assert "gradscf_libintx_jk_rsh_cuda_v1" in hlo and "callback" not in hlo
        result = lowered.compile()(*values)
    errors = []
    for got, ref in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        assert got.device == gpu and np.linalg.norm(ref) > 1.e-9
        np.testing.assert_allclose(got, ref, atol=3.e-9, rtol=3.e-9)
        errors.append(float(np.max(np.abs(np.asarray(got) - ref))))
    print("RSH max errors (dR, dD, JK, HVP_R, HVP_D, JVP)", errors)
