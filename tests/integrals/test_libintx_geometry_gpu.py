"""CUDA J/K values and geometry derivatives against CPU libcint, FP64 and bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals._native import register_integrals
from gradscf.integrals.backends.native.autodiff import libintx_jk


_TARGET = "gradscf_libintx_jk_cuda_v4"
_SCHWARZ = "gradscf_libintx_schwarz_cuda_v1"


@pytest.fixture(scope="module")
def devices():
    try:
        gpus = jax.devices("gpu")
    except RuntimeError as error:
        message = str(error)
        if ("Unknown backend" in message and "gpu" in message) or "No visible GPU devices" in message:
            pytest.skip("No CUDA device visible to JAX")
        raise
    if not gpus or "rocm" in gpus[0].client.platform_version.lower():
        pytest.skip("No CUDA device visible to JAX")
    handle = register_integrals()
    if not hasattr(handle, "GradSCFLibintXJKCUDAV4"):
        if hasattr(handle, "GradSCFLibintXSchwarzCUDA") or hasattr(handle, "GradSCFLibintXJKGeometryCUDA"):
            pytest.fail("Rebuild the CUDA extension for the v4 J/K interface")
        pytest.skip("Native library was built without LibintX geometry")
    assert jax.config.x64_enabled
    return jax.devices("cpu")[0], gpus[0]


def _inputs(cart, *, screened=False):
    # Two distinct g centers require Boys orders 17 and 18 for geometry AD.
    # Include multiple contractions and unequal primitive counts on the s shell.
    top, params = integrals.prepare_basis(
        "H 0 0 0; Li .47 -.26 1.35",
        {"H": [[0, [1.3, .7, .2], [.42, -.1, .6]], [1, [.77, 1.]],
               [2, [.66, 1.]], [4, [.58, 1.]]],
         "Li": [[3, [.62, 1.]], [4, [.81, 1.]]]},
        unit="Bohr", cart=cart)
    rng = np.random.default_rng(813734)
    direction = jnp.asarray([[.07, -.03, .02], [-.11, .12, .05]])
    density = rng.normal(scale=.15, size=(2, top.nao, top.nao))
    weights = rng.normal(scale=.2, size=(3, 2, *density.shape))

    # The last target has support only on (g_A g_B | g_A g_B) for J and
    # (g_A g_A | g_B g_B) for K. An omitted high-angular block must fail.
    ng = 15 if cart else 9
    start = 2 + 3 + (6 if cart else 5)
    ga, gb = slice(start, start + ng), slice(-ng, None)
    density[1] = 0.
    density[1, ga, gb] = rng.normal(scale=.15, size=(ng, ng))
    weights[-1] = 0.
    weights[-1, :, 1, ga, gb] = rng.normal(scale=.2, size=(2, ng, ng))
    screen = None
    if screened:
        # A single non-symmetric shell pair. Retention of the gggg term
        # requires the full L1 sum, not the largest single matrix element.
        screen = jnp.zeros_like(density).at[1, -1, start:start+2].set(jnp.array([.06, -.07]))
    return integrals.make_plan(top), (params, jnp.asarray(density), direction, jnp.asarray(weights), screen)


def _functions(plan, with_j, with_k, *, dense, cutoff=0., screen=None):
    def action(params, density, coords):
        moving = replace(params, nuclear_coords=coords, centers=coords[jnp.array([0, 0, 0, 0, 1, 1])])
        if not dense:
            return jnp.stack(plan.get_jk(moving, density, with_j=with_j, with_k=with_k,
                                         screening_threshold=cutoff, screen_density=screen, workers=2))
        eri = plan.evaluate("eri", moving)
        zero = jnp.zeros_like(density)
        return jnp.stack((jnp.einsum("pqrs,brs->bpq", eri, density) if with_j else zero,
                          jnp.einsum("prqs,brs->bpq", eri, density) if with_k else zero))

    def value(params, density):
        return action(params, density, params.nuclear_coords)

    def product(params, density, coords, fixed):
        if fixed is None:
            return action(params, density, coords)
        return jax.jvp(lambda r: action(params, density, r), (coords,), (fixed,))[1]

    def jvp(params, density, direction, fixed=None):
        return jax.jvp(lambda r: product(params, density, r, fixed),
                       (params.nuclear_coords,), (direction,))[1]

    def vjp(params, density, weights, fixed=None):
        _, pull = jax.vjp(lambda r: product(params, density, r, fixed), params.nuclear_coords)
        return jax.vmap(pull)(weights)[0]

    return jax.jit(value), jax.jit(jvp), jax.jit(vjp)


@pytest.mark.parametrize("cart", [True, False], ids=["cartesian", "spherical"])
@pytest.mark.parametrize("with_j,with_k,order,mask", [
    (True, False, 1, None), (False, True, 1, None),
    (True, True, 1, None), (True, True, 2, None),
    (True, True, 1, "basis"), (True, True, 1, "density"), (True, True, 2, "density"),
], ids=["J", "K", "JK", "JK-order2", "Schwarz", "fixed", "fixed-order2"])
def test_libintx_jk_geometry_jvp_and_target_vjp(devices, cart, with_j, with_k, order, mask):
    cpu, gpu = devices
    with jax.default_device(cpu):
        plan, inputs = _inputs(cart, screened=mask == "density")
        p, d, u, w, screen = inputs
        # Both cutoffs drop some quartets but retain (g_A g_B | g_A g_B).
        cutoff = (.2 if cart else .05) if mask else 0.
        fixed = jnp.asarray([[.09, .11, -.04], [.01, -.12, .13]]) if order == 2 else None
        value, jvp, vjp = _functions(plan, with_j, with_k, dense=(not mask and order == 1),
                                     cutoff=cutoff, screen=screen)
        expected = value(p, d), jvp(p, d, u, fixed), vjp(p, d, w, fixed)
        assert all(a.devices() == {cpu} for a in expected)
        expected = tuple(map(np.asarray, expected))
        assert np.linalg.norm(expected[2][-1]) > 1e-7  # isolated gggg term
        if mask:
            looser = plan.get_jk(p, d, screening_threshold=cutoff if screen is not None else 0.)
            assert np.linalg.norm(expected[0] - np.stack(looser)) > 1e-6
        if order == 2:
            h = 1.e-4
            plus = replace(p, nuclear_coords=p.nuclear_coords + h*fixed)
            minus = replace(p, nuclear_coords=p.nuclear_coords - h*fixed)
            for fn, vec, ref in zip((jvp, vjp), (u, w), expected[1:]):
                fd = (fn(plus, d, vec) - fn(minus, d, vec)) / (2*h)
                np.testing.assert_allclose(fd, ref, atol=2e-8, rtol=2e-7)

    with jax.default_device(gpu):
        p, d, u, w, screen, fixed = jax.device_put((*inputs, fixed), gpu)
        value, jvp, vjp = _functions(plan, with_j, with_k, dense=False, cutoff=cutoff, screen=screen)
        observed = []
        for fn, extra, payload in ((value, (), "0xf64>"),
                                   (jvp, (u, fixed), f"{plan.env_size}xf64>"),
                                   (vjp, (w, fixed), f"{len(w)}x")):
            lowered = fn.lower(p, d, *extra)
            # The final operands identify the derivative order and target count.
            hlo = lowered.as_text()
            calls = [line for line in hlo.splitlines() if _TARGET in line]
            tangent = plan.env_size if fn is not value and order == 2 else 0
            assert any(f"tensor<{tangent}xf64>, tensor<{payload}" in line for line in calls), calls
            if cutoff:
                assert _SCHWARZ in hlo
            result = lowered.compile()(p, d, *extra)
            assert result.devices() == {gpu} and result.dtype == jnp.float64
            observed.append(np.asarray(result))

    for actual, reference in zip(observed, expected):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, reference, atol=3e-9, rtol=3e-9)
    np.testing.assert_allclose(np.einsum("tobij,obij->t", np.asarray(w), observed[1]),
                               np.einsum("tac,ac->t", observed[2], np.asarray(u)),
                               atol=3e-9, rtol=3e-9)


@pytest.mark.parametrize("with_j,with_k,omega", [(True, False, 0.), (False, True, 0.),
                                                  (True, True, 0.), (True, True, .3)])
def test_complex_reference_is_independent_of_live_density(devices, with_j, with_k, omega):
    from test_direct_density_screen import CUTOFF, oracle, system

    def bundle(action, d, s):
        value, tangent = jax.jvp(action, (d, s), (jnp.cos(d), jnp.ones_like(s)))
        _, pull = jax.vjp(action, d, s)
        return value, tangent, pull((jnp.sin(d), jnp.cos(d)))

    cpu, gpu = devices
    with jax.default_device(cpu):
        case = system.__wrapped__()
        # Require a partial mask derived from the unsplit complex reference.
        masked = oracle(case, case.screen, omega, with_j=with_j, with_k=with_k)
        expected = jax.tree.map(np.asarray, bundle(lambda d, _: masked(d), case.density, case.screen))

    with jax.default_device(gpu):
        p, d, s = jax.device_put((case.parameters, case.density, case.screen), gpu)

        def action(dm, ref):
            return case.plan.get_jk(p, dm, with_j=with_j, with_k=with_k, omega=omega,
                                    screening_threshold=CUTOFF, screen_density=ref, workers=2)

        program = jax.jit(lambda dm, ref: bundle(action, dm, ref)).lower(d, s)
        if not omega:
            assert _TARGET in program.as_text() and _SCHWARZ in program.as_text()
        execute = program.compile()
        actual = execute(d, s)
        for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            assert got.devices() == {gpu}
            np.testing.assert_allclose(got, want, atol=3e-9, rtol=3e-9)
        for zero in jax.tree.leaves(execute(d, jnp.zeros_like(s))):
            np.testing.assert_array_equal(zero, 0.)


@pytest.mark.parametrize("cart", [True, False])
def test_joint_density_pullback_batches_independent_weights(devices, cart):
    cpu, gpu = devices
    with jax.default_device(cpu):
        plan, (p, d, _, weights, screen) = _inputs(cart, screened=True)
        cutoff = .2 if cart else .05

        def action(params, dm, ref):
            return jnp.stack(plan.get_jk(params, dm, screening_threshold=cutoff,
                                         screen_density=ref, workers=2))

        # J and K are individually self-adjoint for the same fixed joint mask.
        expected = np.stack([action(p, j, screen)[0] + action(p, k, screen)[1]
                             for j, k in weights])

    def pull(params, dm, ref, w):
        _, backward = jax.vjp(lambda x: action(params, x, ref), dm)
        return jax.vmap(backward)(w)[0]

    with jax.default_device(gpu):
        inputs = jax.device_put((p, d, screen, weights), gpu)
        program = jax.jit(pull).lower(*inputs)
        calls = [line for line in program.as_text().splitlines() if _TARGET in line]
        assert len(calls) == 1 and "transpose = 2" in calls[0]
        # Three targets, two nonsymmetric densities, one combined output each.
        n = sum((l+1)*(l+2)//2 * c for l, c in zip(
            plan.topology.angular_momenta, plan.topology.contraction_counts))
        assert f"-> (tensor<6x{n}x{n}xf64>" in calls[0]
        actual = program.compile()(*inputs)
        np.testing.assert_allclose(actual, expected, atol=3e-9, rtol=3e-9)


def test_zero_screen_cannot_hide_invalid_exponents(devices):
    from gradscf.integrals.backends.native.jk import direct_jk

    cpu, gpu = devices
    with jax.default_device(cpu):
        plan, (p, dm, *_) = _inputs(cart=True)
        atoms, basis, env = plan.pack(p)
    with jax.default_device(gpu):
        env, dm = jax.device_put((env, dm), gpu)
        bad = env.at[int(basis[0, 5])].set(0.)

        def evaluate(x):
            return direct_jk(atoms, basis, x, dm, cart=True, cutoff=.05, workers=1,
                             screen_density=jnp.zeros_like(dm))

        with pytest.raises((ValueError, RuntimeError), match="exponents must be positive"):
            jax.block_until_ready(jax.jit(evaluate)(bad))


@pytest.mark.parametrize("cart", [False, True])
def test_grouped_pairs_and_physical_projection(cart):
    plan, _ = _inputs(cart)
    meta, (pairs, groups, ends), transform, offsets, projection, _ = libintx_jk._schedule(
        tuple(map(tuple, plan.atm)), tuple(map(tuple, plan.bas)), cart)
    hi, lo = np.sort(pairs, axis=1).T[::-1]
    np.testing.assert_array_equal(np.sort(hi*(hi+1)//2 + lo), np.arange(len(meta)*(len(meta)+1)//2))
    assert np.all(groups[1:] >= groups[:-1])
    counts = meta[pairs, 3]
    np.testing.assert_array_equal(np.diff(ends, prepend=0), counts.prod(axis=1))
    # Reordering inside a class must preserve every primitive span.
    same = groups[1:] == groups[:-1]
    np.testing.assert_array_equal(counts[1:][same], counts[:-1][same])
    bounds = np.random.default_rng(935).lognormal(size=len(groups))
    order = libintx_jk._screened_order(groups, jnp.asarray(bounds))
    np.testing.assert_array_equal(order, np.lexsort((-bounds, groups)))
    assert offsets[-1] == plan.topology.nao

    # The same coefficients must screen the physical orbitals and contract J/K.
    indices, coefficients = projection
    rows, cols = np.nonzero(indices >= 0)
    dense = np.zeros((len(meta), offsets[-1]))
    dense[indices[rows, cols], rows] = coefficients[rows, cols]
    np.testing.assert_array_equal(dense, np.eye(len(meta)) if cart else transform)


def test_pair_cache_budget(monkeypatch):
    monkeypatch.setattr(libintx_jk, "_PAIR_CACHE_BYTES", 2 * 45 * 8)
    assert libintx_jk._cache_size(2, 2, True, True) == 90
    assert libintx_jk._cache_size(2, 4, True, True) == 0
    assert libintx_jk._cache_size(2, 4, True, False) == 64
    assert libintx_jk._cache_size(2, 4, False, False) == 42


def test_pair_cache_tracks_geometry_and_tangent(devices, monkeypatch):
    """Compare precomputed and on-demand g-shell products with one compiled shape."""
    _, gpu = devices
    with jax.default_device(gpu):
        plan, (p, d, u, w, _) = _inputs(cart=False)
        moved = replace(p, nuclear_coords=p.nuclear_coords + u)
        samples = [(p, u), (moved, jnp.roll(u, 1, axis=1))]
        outputs = []
        for budget in (libintx_jk._PAIR_CACHE_BYTES, 0):
            monkeypatch.setattr(libintx_jk, "_PAIR_CACHE_BYTES", budget)
            _, _, vjp = _functions(plan, True, True, dense=False, cutoff=.05)
            lowered = vjp.lower(p, d, w, u)
            calls = [line for line in lowered.as_text().splitlines() if _TARGET in line]
            assert calls and all(("tensor<0xf64>" in line) == (budget == 0) for line in calls)
            execute = lowered.compile()
            outputs.append(np.stack([execute(x, d, w, t) for x, t in samples]))
        assert np.linalg.norm(outputs[0][0] - outputs[0][1]) > 1e-5
        np.testing.assert_allclose(*outputs, atol=3e-9, rtol=3e-9)
