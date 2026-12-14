"""FP64 s–g shell blocks against CPU libcint on displaced floating centers (Bohr).

Set GRADSCF_MATRIX_MODE=cpu, strict or hybrid to select a route. The
quartet check contracts each ordered density shell pair independently.
"""
from dataclasses import replace
import json
import os

import jax
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.backends.native.one_electron import one_electron
from test_cuda_ri import _case


def _labels(top):
    angular = np.array(top.angular_momenta)
    assert set(angular) == set(range(5)) and np.count_nonzero(angular == 4) == 2
    width = (angular+1)*(angular+2)//2 if top.cart else 2*angular+1
    labels = np.repeat(angular, width*np.array(top.contraction_counts))
    assert len(labels) == top.nao
    return labels


def _reference(plan, fit, p, a, dm):
    """Use raw CPU values and dense ERIs, independent of the direct contractions."""
    one = plan.evaluate_scf_one_electron(p, include_dipole=True)
    two, three = fit.evaluate(p, a)
    eri = np.asarray(plan.evaluate("eri", p))
    j = np.einsum("pqrs,brs->bpq", eri, dm, optimize=True)
    k = np.einsum("prqs,brs->bpq", eri, dm, optimize=True)
    return tuple(map(np.asarray, (*one, two, three, j, k)))


def _compare(got, ref, ids, count, *, tangent):
    # Base-5 labels encode the angular momenta, with gggg at index 624.
    assert got.shape == ref.shape and got.dtype == np.float64
    ids = np.broadcast_to(ids, ref.shape)
    magnitude, errors = np.zeros((2, count))
    np.maximum.at(magnitude, ids, np.abs(ref))
    np.maximum.at(errors, ids, np.abs(np.asarray(got) - ref))
    if not tangent:
        assert np.all(magnitude > 1.e-10), np.flatnonzero(magnitude <= 1.e-10)
    elif count == 625:
        assert magnitude[-1] > 1.e-7  # distinct g centers must contribute
    atol, rtol = (3.e-8, 3.e-7) if tangent else (3.e-10, 3.e-10)
    np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)
    return dict(blocks=count, max_abs=float(errors.max()), g_only_abs=float(errors[-1]))


@pytest.mark.parametrize("cart", [True, False], ids=["cartesian", "spherical"])
def test_spdfg_blocks_and_geometry(cart):
    mode = os.getenv("GRADSCF_MATRIX_MODE", "cpu")
    route = {"cpu": "cpu", "strict": "gpu", "hybrid": "cpu"}[mode]
    cpu = jax.devices("cpu")[0]
    target = cpu if mode == "cpu" else jax.devices("gpu")[0]
    assert jax.config.jax_enable_x64
    rng = np.random.default_rng(37594)
    with jax.default_device(cpu):
        fit, p, a = _case(cart)
        plan = integrals.make_plan(fit.orbital)
        orb, aux = _labels(fit.orbital), _labels(fit.auxiliary)
        pair = 5*orb[:, None]+orb
        metric = 5*aux[:, None]+aux
        # Restore the two orientations of each packed orbital pair.
        n = len(orb)
        x = np.arange(n)
        hi = np.maximum(x[:, None], x)
        packed = hi*(hi+1)//2 + np.minimum(x[:, None], x)
        triple = 25*aux[:, None, None] + pair
        quartet = 25*np.arange(25)[:, None, None] + pair
        dm = rng.normal(scale=.2, size=(n, n)) * (pair == np.arange(25)[:, None, None])
        # Break parity zeros for pairs on the same atom; move the two g
        # centers independently so the gggg directional test is nontrivial.
        centers = np.concatenate((p.centers, a.centers, p.nuclear_coords))
        centers += rng.normal(scale=.17, size=centers.shape)
        direction = rng.normal(scale=.12, size=centers.shape)

        def bind(p, a, coords):
            i = len(p.centers)
            j = i + len(a.centers)
            return (replace(p, centers=coords[:i], nuclear_coords=coords[j:]),
                    replace(a, centers=coords[i:j], nuclear_coords=coords[j:]))

        def reference(point):
            return _reference(plan, fit, *bind(p, a, point), dm)

        expected = reference(centers)
        h = 1.e-4
        finite = jax.tree.map(lambda hi, lo: (hi-lo)/(2*h),
                              reference(centers+h*direction), reference(centers-h*direction))

    chosen = replace(fit, integral_device=route)

    def compute(p, a, dm, coords, u):
        def evaluate(point):
            op, ap = bind(p, a, point)
            if mode == "hybrid":
                one = plan.evaluate_scf_one_electron(op, include_dipole=True)
            else:
                one = one_electron(plan, op, include_dipole=True)
            ri = chosen.evaluate_geometry(op, ap)
            jk = plan.get_jk(op, dm, integral_device=route, workers=2)
            return (*one, *ri, *jk)

        return jax.jvp(evaluate, (coords,), (u,))

    with jax.default_device(target):
        args = jax.device_put((p, a, dm, centers, direction), target)
        lowered = jax.jit(compute).lower(*args)
        hlo = lowered.as_text().lower()
        assert ("gradscf_libintx_jk_cuda_v4" in hlo) == (mode == "strict")
        assert ("gradscf_libintx_ri_geometry_cuda_v1" in hlo) == (mode == "strict")
        assert ("callback" in hlo) == (mode == "hybrid")
        value, tangent = lowered.compile()(*args)
        assert all(v.device == target for v in value+tangent)

    result = dict(mode=mode, cart=cart, nao=n, naux=len(aux), device=str(target))
    names = ("S", "T", "V", "dipole", "2c", "3c", "J", "K")
    indices = (pair, pair, pair, pair, metric, triple, quartet, quartet)
    counts = (25, 25, 25, 25, 25, 125, 625, 625)
    for kind, observed, oracle in (("value", value, expected), ("jvp", tangent, finite)):
        result[kind] = {}
        for key, actual, ref, ids, count in zip(names, observed, oracle, indices, counts, strict=True):
            if key == "3c":
                actual, ref = np.asarray(actual)[:, packed], ref[:, packed]
            result[kind][key] = _compare(actual, ref, ids, count, tangent=kind == "jvp")
    print("SHELL", json.dumps(result), flush=True)


@pytest.mark.parametrize("cart", [True, False], ids=["cartesian", "spherical"])
def test_rinv_high_shell_point_and_gaussian(cart):
    """All 25 angular pairs, independent source motion and radial smoothing."""
    mode = os.getenv("GRADSCF_MATRIX_MODE", "cpu")
    route = {"strict": "gpu", "cpu": "cpu", "hybrid": "cpu"}[mode]
    cpu = jax.devices("cpu")[0]
    target = cpu if mode == "cpu" else jax.devices("gpu")[0]
    with jax.default_device(cpu):
        fit, p, _ = _case(cart)
        plan = integrals.make_plan(fit.orbital)
        orb = _labels(fit.orbital)
        pairs = 5*orb[:, None] + orb
        rng = np.random.default_rng(914)
        x = np.vstack((p.centers, np.array([.3, -.4, .2])))
        x += rng.normal(scale=.12, size=x.shape)
        u = rng.normal(scale=.1, size=x.shape)

        def evaluate(p, y, device="cpu"):
            updated = replace(p, centers=y[:-1])
            return tuple(plan.evaluate("rinv", updated, origin=y[-1], zeta=z, integral_device=device)
                         for z in (None, .16))

        values = evaluate(p, x)
        h = 1.e-4
        slope = jax.tree.map(lambda plus, minus: (plus-minus)/(2*h),
                             evaluate(p, x+h*u), evaluate(p, x-h*u))
    with jax.default_device(target):
        fn = jax.jit(lambda p, y, v: jax.jvp(lambda z: evaluate(p, z, route), (y,), (v,)))
        args = jax.device_put((p, x, u), target)
        lowered = fn.lower(*args)
        hlo = lowered.as_text().lower()
        assert ("callback" in hlo) == (mode == "hybrid")
        assert ("gradscf_integrals_cpu" in hlo) == (mode == "cpu")
        actual, direction = lowered.compile()(*args)
    for op, val, ref, jv, fd in zip(("point", "gaussian"), actual, values, direction, slope, strict=True):
        assert val.device == jv.device == target
        print("RINV", json.dumps(dict(mode=mode, cart=cart, operator=op,
              value=_compare(val, ref, pairs, 25, tangent=False),
              jvp=_compare(jv, fd, pairs, 25, tangent=True))), flush=True)
