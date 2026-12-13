"""Opt-in GPU AO2MO against a CPU dense oracle and bounded window checks.

Set GRADSCF_TEST_GPU=1 and explicitly select a permitted CUDA device. Geometry
is in Bohr; all arrays are float64. This tests correctness, not a speedup.
"""
from dataclasses import replace
import os

import pytest

if os.environ.get('GRADSCF_TEST_GPU') != '1':
    pytest.skip('Explicit GPU selection is required.', allow_module_level=True)

import jax
import jax.numpy as jnp
import numpy as np

from gradscf import ao2mo, integrals
from gradscf.integrals.backends.native.jk import NativeDirectBasis


@pytest.mark.parametrize("high,cart", [(False, False), (True, False), (True, True)])
def test_native_ao2mo_cuda_coefficient_and_coordinate_hvp(high, cart, monkeypatch):
    # Exercise the bounded slab itself even when narrow MO pairs are eligible.
    from gradscf.ao2mo import native
    monkeypatch.setattr(native, "_EARLY_PAIR_LIMIT", 0)
    cpu, gpu = jax.devices('cpu')[0], jax.devices('gpu')[0]
    with jax.default_device(cpu):
        # Distinct g centers, multiple contractions, and all angular momenta.
        basis = ({"H": [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]],
                        [2, [.66, 1.]], [4, [.58, 1.]]],
                  "He": [[3, [.62, 1.]], [4, [.81, 1.]]]} if high else "3-21g")
        top, parameters = integrals.prepare_basis('H 0 0 0; He .2 -.1 1.4',
                                                   basis=basis, cart=cart, unit="Bohr")
        plan = integrals.make_plan(top)
        rng = np.random.default_rng(220)
        coefficients = tuple(jnp.asarray(rng.normal(scale=.2, size=(top.nao, n)))
                             for n in (2, 3, 1, 2))
        coordinates = jnp.concatenate((parameters.nuclear_coords, parameters.centers))
        inputs = coordinates, coefficients
        direction = jax.tree.map(lambda a: jnp.asarray(rng.normal(scale=.03, size=a.shape)), inputs)

        def loss(r, cs, params, direct):
            moving = replace(params, nuclear_coords=r[:2], centers=r[2:])
            if direct:
                g = ao2mo.transform_eri_block(cs,
                    direct_basis=NativeDirectBasis(plan, moving), max_memory=512. if high else .12)
            else:
                g = jnp.einsum('pqrs,pP,qQ,rR,sS->PQRS',
                    plan.evaluate('eri', moving), *cs, precision='highest', optimize='optimal')
            return jnp.sum(jnp.sin(.2*g) + .03*g*g)

        dense = lambda r, cs: loss(r, cs, parameters, False)
        expected = jax.jit(jax.value_and_grad(dense, argnums=(0, 1)))(*inputs)
        expected_hvp = jax.jit(lambda r, cs, d: jax.jvp(
            jax.grad(dense, argnums=(0, 1)), (r, cs), d)[1])(*inputs, direction)
        jax.block_until_ready((expected, expected_hvp))

    with jax.default_device(gpu):
        gpu_parameters = jax.tree.map(lambda a: jax.device_put(a, gpu), parameters)
        gpu_inputs = jax.tree.map(lambda a: jax.device_put(a, gpu), inputs)
        gpu_direction = jax.tree.map(lambda a: jax.device_put(a, gpu), direction)
        direct = lambda r, cs: loss(r, cs, gpu_parameters, True)
        eager = direct(*gpu_inputs)
        lowered = jax.jit(jax.value_and_grad(direct, argnums=(0, 1))).lower(*gpu_inputs)
        from gradscf.integrals._native import register_integrals
        if hasattr(register_integrals(), "GradSCFLibintXSlabCUDA"):
            calls = [line for line in lowered.as_text().splitlines() if "gradscf_libintx_slab_cuda" in line]
            assert any("transpose = 0" in line for line in calls)
            assert any("transpose = 1" in line for line in calls)
        actual = lowered.compile()(*gpu_inputs)
        actual_hvp = jax.jit(lambda r, cs, d: jax.jvp(
            jax.grad(direct, argnums=(0, 1)), (r, cs), d)[1])(*gpu_inputs, gpu_direction)
        assert eager.devices() == {gpu}
        np.testing.assert_allclose(eager, expected[0], atol=3e-11, rtol=3e-10)
        for a, e in zip(jax.tree.leaves((actual, actual_hvp)),
                        jax.tree.leaves((expected, expected_hvp))):
            assert a.devices() == {gpu}
            np.testing.assert_allclose(a, e, atol=3e-10, rtol=3e-9)


def test_cuda_traced_capacity_is_shared_by_blocks_and_solver(monkeypatch):
    from gradscf import _memory
    from gradscf.solvers import solve_tensor_sum

    cpu, gpu = jax.devices('cpu')[0], jax.devices('gpu')[0]
    rng = np.random.default_rng(225)
    with jax.default_device(cpu):
        factors = jnp.asarray(rng.normal(scale=.1, size=(17, 4, 4)))
        coefficients = tuple(jnp.asarray(rng.normal(scale=.2, size=(4, n)))
                             for n in (2, 3, 2, 1))
        expected = jnp.einsum('Qpq,Qrs,pi,qj,rk,sl->ijkl', factors, factors,
                              *coefficients, precision='highest')
        expected = expected / 4.

    capacity = _memory.available_memory_bytes(gpu)
    assert capacity is not None and capacity > 4500
    observed = []

    def limited_capacity(device=None):
        observed.append(device)
        assert device is gpu, 'A traced planner fell back to host capacity'
        return 4500

    monkeypatch.setattr(_memory, 'available_memory_bytes', limited_capacity)

    @jax.jit
    def action(b, cs):
        block = ao2mo.transform_eri_block(cs, df_factors=b, max_memory=60.)
        return solve_tensor_sum(tuple(jnp.eye(n) for n in block.shape), block,
                                max_memory=60.).solution

    with jax.default_device(gpu):
        inputs = jax.tree.map(lambda x: jax.device_put(x, gpu), (factors, coefficients))
        actual = action(*inputs)
        assert actual.devices() == {gpu}
        assert bool(jnp.all(jnp.isfinite(actual)))
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-11)
    assert len(observed) >= 2 and all(device is gpu for device in observed)


def test_cuda_window_keeps_padding_and_repeated_pair_weights():
    from gradscf.integrals._native import register_integrals
    from gradscf.integrals.backends.native.autodiff.geometry import evaluate_eri_slab

    if not hasattr(register_integrals(), "GradSCFLibintXSlabCUDA"):
        pytest.skip("LibintX CUDA slab extension not built")
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    rng = np.random.default_rng(842)
    with jax.default_device(cpu):
        top, p = integrals.prepare_basis("H 0 0 0; H .2 -.1 1.4", "3-21g", cart=True, unit="Bohr")
        plan = integrals.make_plan(top)
        atm, bas, env = plan.pack(p)
        r = jnp.concatenate((p.nuclear_coords, p.centers))
        shape = (4, 3, 3, 4)
        weights = jnp.asarray(rng.normal(size=shape))
        u = jnp.asarray(rng.normal(scale=.1, size=r.shape))
        q = (r, u, env, weights)

        def program(r, u, env, weights, bounds):
            def value(r):
                return evaluate_eri_slab(atm, bas, env, r, bounds, shape)
            def loss(r):
                return jnp.vdot(value(r), weights)
            return (jax.jvp(value, (r,), (u,)),
                    jax.jvp(jax.grad(loss), (r,), (u,)))

        windows = [(0, 4, 0, 3, 1, 4, 0, 4), (1, 3, 1, 2, 1, 2, 1, 3)]
        inputs = [(*q, jnp.asarray(row, dtype=jnp.int32)) for row in windows]
        # Changing only the range parameter must dispatch the existing CPU
        # implementation without changing the same compiled slab signature.
        inputs.append((r, u, env.at[8].set(.23), weights, inputs[0][-1]))
        oracle = [jax.tree.map(np.asarray, jax.jit(program)(*args)) for args in inputs]
    with jax.default_device(gpu):
        rows = [jax.device_put(args, gpu) for args in inputs]
        lowered = jax.jit(program).lower(*rows[0])
        assert "gradscf_libintx_slab_cuda_v1" in lowered.as_text()
        execute = lowered.compile()
        for args, ref in zip(rows, oracle):
            actual = execute(*args)
            for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(ref)):
                np.testing.assert_allclose(got, want, atol=3e-10, rtol=3e-9)
            np.testing.assert_array_equal(np.asarray(actual[0][0])[ref[0][0] == 0.], 0.)
