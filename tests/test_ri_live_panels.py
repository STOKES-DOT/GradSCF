"""Native RI panel values and live center responses without a full 3c table."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals


def _case(cart, omega):
    atoms = "C 0 0 0; H .3 -.5 1.6; O 1.3 -.2 -.7; H .5 .4 -1.2; N -2. .1 .3"
    auxiliary = {label: [[0, [x, 1.]], [1, [x+.11, 1.]], [2, [x+.21, 1.]]]
                 for label, x in zip(("C", "O", "N"), (.77, .85, .99))}
    auxiliary["H"] = [[0, [.7, .4, .8], [.2, .6, -.2]]]
    top, p = integrals.prepare_basis(atoms, "sto-3g", unit="Bohr", cart=cart)
    aux, a = integrals.prepare_basis(atoms, auxiliary, unit="Bohr", cart=cart)
    return integrals.make_auxiliary_plan(top, aux, omega=omega), p, a


@pytest.mark.parametrize("cart,omega", [(False, .33), (True, 0.)])
def test_traced_panel_reads_geometry_products_and_padding(cart, omega):
    plan, p, a = _case(cart, omega)
    centers = jnp.concatenate((p.centers, a.centers))
    direction = jnp.sin(jnp.arange(centers.size)).reshape(centers.shape)
    x = centers + .05*direction
    groups = plan.geometry_panels(p, a, max_rows=6)
    ids = np.concatenate([np.asarray(g.indices).ravel() for g in groups])
    assert np.any(ids == -1) and all(g.indices.shape[1] <= 6 for g in groups)
    np.testing.assert_array_equal(np.sort(ids[ids >= 0]), np.arange(plan.auxiliary.nao))
    for g in groups:
        np.testing.assert_array_equal(g.read(len(g.indices)-1)[g.indices[-1] == -1], 0.)

    def rows(q, tiled):
        orb = replace(p, centers=q[:len(p.centers)])
        aux = replace(a, centers=q[len(p.centers):])
        if not tiled:
            return plan.evaluate_geometry(orb, aux)
        m = plan.geometry_metric(orb, aux)
        n = plan.orbital.nao
        table = jnp.zeros((m.shape[0], n*(n+1)//2))
        for group in plan.geometry_panels(orb, aux, max_rows=6):
            values = jax.lax.map(jax.checkpoint(group.read), jnp.arange(len(group.indices)))
            table = table.at[group.indices].add(values)
        return m, table

    def derivatives(tiled):
        def loss(q):
            metric, vertices = rows(q, tiled)
            return jnp.sin(metric).sum()+jnp.cos(vertices).sum()
        return jax.jit(lambda q: (
            jax.jvp(lambda r: rows(r, tiled), (q,), (direction,)),
            jax.jvp(jax.grad(loss), (q,), (direction,))))(x)

    base, blocked = derivatives(False), derivatives(True)
    for r, s in zip(jax.tree.leaves(base), jax.tree.leaves(blocked)):
        np.testing.assert_allclose(r, s, atol=2.e-9, rtol=2.e-9)
    assert jnp.linalg.norm(blocked[1][0][len(p.centers):]) > 1.e-4


def test_panel_reader_requests_only_the_selected_native_layout(monkeypatch):
    from gradscf.integrals.backends.native.autodiff import geometry

    plan, p, a = _case(False, 0.)
    requested = []
    evaluate = geometry.evaluate_ri_geometry

    def record(*args, **kwargs):
        requested.append((kwargs["layout"], args[5]))
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(geometry, "evaluate_ri_geometry", record)
    plan.geometry_metric(p, a)
    assert requested == [(2, plan.auxiliary.nao)]
    for bucket in plan.geometry_panels(p, a, max_rows=5):
        jax.jit(bucket.read)(jnp.int32(0))
    assert len(requested) > 1
    assert all(layout == 3 and width <= 5 for layout, width in requested[1:])
    for cap in (0, 4, True, 5.1):
        with pytest.raises(ValueError, match="max_rows"):
            plan.geometry_panels(p, a, max_rows=cap)

    def value(exponents):
        groups = plan.geometry_panels(p, replace(a, exponents=exponents), max_rows=5)
        return groups[0].read(0).sum()

    with pytest.raises(NotImplementedError, match="exponent/coefficient"):
        jax.grad(value)(a.exponents)


def test_cuda_panel_scan_matches_native_metric_and_vertices():
    from gradscf.integrals.backends.native.density_fitting import cuda_ri_range_available

    if jax.default_backend() != "gpu" or not cuda_ri_range_available():
        pytest.skip("Requires the range-aware CUDA RI extension")
    plan, p, a = _case(False, .33)
    plan = replace(plan, integral_device="gpu")

    def loss(r, *, tiled):
        u = replace(a, centers=r)
        if not tiled:
            metric, table = plan.evaluate_geometry(p, u)
            return jnp.square(metric).sum() + jnp.square(table).sum()
        total = jnp.square(plan.geometry_metric(p, u)).sum()
        for group in plan.geometry_panels(p, u, max_rows=6):
            def accumulate(i, s):
                return s + jnp.square(group.read(i)).sum()
            total = jax.lax.fori_loop(0, len(group.indices), jax.checkpoint(accumulate), total)
        return total

    evaluate = jax.jit(jax.value_and_grad(loss), static_argnames=("tiled",))
    reference = evaluate(a.centers, tiled=False)
    actual = evaluate(a.centers, tiled=True)
    for output, expected in zip(actual, reference):
        assert output.device.platform == "gpu"
        np.testing.assert_allclose(output, expected, atol=2.e-8, rtol=2.e-10)
