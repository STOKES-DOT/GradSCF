"""Early G/W/QP windows preserve raw independent factor products and AD."""
from importlib import import_module, util
import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("targets,green", [
    ((4, 1), (3, 0, 2)),           # One exchange orbital outside G
    ((2, 0, 4, 3, 1), (4, 3, 2)),  # Same extended space in a different order
    ((4, 2), ()),                  # Empty G, but exchange and W remain live
])
def test_joint_vertex_request_preserves_order_and_exchange(monkeypatch, packed, targets, green):
    from gradscf.ao2mo import MOIntegralProvider
    from gradscf.gw.integrals import prepare_selected_factors

    calls = []
    original = MOIntegralProvider.request_many

    def request(self, *names):
        calls.append(names)
        return original(self, *names)

    monkeypatch.setattr(MOIntegralProvider, "request_many", request)
    rng = np.random.default_rng(47)
    b = jnp.asarray(rng.normal(size=(3, 5, 5))*.1)
    c = jnp.asarray(rng.normal(size=(5, 5))*.2)
    oi, va = (1, 0), (4, 2)
    i, j = np.tril_indices(5)

    def loss(b, c, reference):
        if packed:
            b = b + b.swapaxes(1, 2)
        if reference:
            full = jnp.einsum("Qij,ip,jm->Qpm", b, c, c)
            select = lambda x, y: full[:, jnp.array(x, dtype=int)[:, None], jnp.array(y, dtype=int)]
            exchange = -jnp.einsum("Qpi,Qip->p", select(targets, (0, 1)), select((0, 1), targets))
            pm, mp, ov = select(targets, green), select(green, targets).swapaxes(1, 2), select(oi, va)
        else:
            vertices = prepare_selected_factors(b[:, i, j] if packed else b, c, nocc=2,
                orbs=targets, g_orbitals=green, screening_occupied=oi, screening_virtual=va)
            pm, mp, ov, exchange = (vertices[k] for k in ("b_pm", "b_mp", "b_ov", "exchange"))
            if packed:
                assert pm is mp
        panels = pm, mp, ov, exchange
        return sum((k+1)*jnp.sin(x).sum() for k, x in enumerate(panels)), panels

    run = jax.jit(jax.value_and_grad(loss, (0, 1), has_aux=True), static_argnums=2)
    actual, expected = run(b, c, False), run(b, c, True)
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(x, y, atol=3e-12, rtol=3e-12)
    assert len(calls) == 1
    if len(targets) == c.shape[1]:
        assert len(calls[0]) == 1  # both orientations, exchange and OV from one panel
    elif not green:
        assert "Qov" not in calls[0]  # OV is covered by the reverse vertex


def test_selected_factors_equal_full_then_slice_and_preserve_array_ad():
    assert util.find_spec("gradscf.gw.integrals") is not None, "GW needs selected factor preparation"
    prepare = import_module("gradscf.gw.integrals").prepare_selected_factors
    from gradscf.gw.g0w0 import _mo_factors, _exchange_mo
    rng = np.random.default_rng(13)
    factors = jnp.asarray(rng.normal(size=(5, 5, 5))*.1)  # intentionally nonsymmetric
    coeff = jnp.asarray(np.linalg.qr(rng.normal(size=(5, 5)))[0])
    target, green, occupied, virtual = (4, 1), (3, 0, 2), (1, 0), (4, 2)
    def run(t, reference=False):
        b, c = factors*(1+.1*t), coeff+t*.01
        if reference:
            full = _mo_factors(b, c)
            return dict(b_ov=full[:, jnp.array(occupied)[:, None], jnp.array(virtual)[None, :]],
                b_pm=full[:, jnp.array(target)[:, None], jnp.array(green)[None, :]],
                b_mp=full[:, jnp.array(green)[:, None], jnp.array(target)[None, :]].transpose(0, 2, 1),
                exchange=jnp.diag(_exchange_mo(full, 2))[jnp.array(target)])
        return prepare(b, c, nocc=2, orbs=target, g_orbitals=green,
                       screening_occupied=occupied, screening_virtual=virtual,
                       max_memory=10.)
    actual, tangent = jax.jit(lambda t: jax.jvp(run, (t,), (jnp.ones_like(t),)))(0.)
    expected, derivative = jax.jvp(lambda t: run(t, True), (0.,), (1.,))
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(tangent[name], derivative[name], atol=1e-11, rtol=1e-9)


def test_packed_ri_bounds_ao_unpacking_and_preserves_ad(monkeypatch):
    from gradscf.gw.integrals import prepare_selected_factors
    from gradscf.integrals.molecular import density_fitting
    from gradscf.integrals.molecular.jk import build_j_from_df

    rng = np.random.default_rng(18)
    i, j = np.tril_indices(5)
    packed = jnp.asarray(.05 * rng.standard_normal((67, len(i))))
    coeff = jnp.asarray(np.linalg.qr(rng.standard_normal((5, 5)))[0])
    density = jnp.asarray(rng.standard_normal((5, 5)))  # not symmetric
    unpack = density_fitting.unpack_factors
    widths = []

    def measured_unpack(block, nao):
        widths.append(block.shape[0])
        return unpack(block, nao)

    monkeypatch.setattr(density_fitting, "unpack_factors", measured_unpack)

    def evaluate(t, packed_input):
        values = packed * (1 + .02*t)
        factors = values if packed_input else unpack(values, 5)
        c, d = coeff + .03*t, density - .01*t
        vertices = prepare_selected_factors(factors, c, nocc=2, orbs=(4, 1),
            g_orbitals=(3, 0, 2), screening_occupied=(1, 0), screening_virtual=(4, 2))
        return vertices, build_j_from_df(factors, d)

    t = jnp.asarray(.2)
    actual = jax.jit(lambda t: jax.jvp(lambda x: evaluate(x, True), (t,), (jnp.ones_like(t),)))(t)
    expected = jax.jvp(lambda x: evaluate(x, False), (t,), (jnp.ones_like(t),))
    for result, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-12)
    assert widths and max(widths) < packed.shape[0]

    def loss(t, packed_input):
        return sum(jnp.sum(x**2) for x in jax.tree.leaves(evaluate(t, packed_input)))

    actual_gradient = jax.jit(jax.grad(lambda t: loss(t, True)))(t)
    expected_gradient = jax.grad(lambda t: loss(t, False))(t)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12)


def test_native_streamed_windows_and_screening_match_whiten_first(monkeypatch):
    from gradscf import integrals
    from gradscf.gw.integrals import prepare_restricted, prepare_streamed_restricted, screen_restricted

    atom = "O 0 0 0; H 0 .75 .58; H 0 -.75 .58"
    orbital, parameters = integrals.prepare_basis(atom, "sto-3g", cart=False)
    auxiliary, aux_parameters = integrals.prepare_basis(atom, "weigend", cart=False)
    ri = integrals.make_auxiliary_plan(orbital, auxiliary)
    n = orbital.nao
    rng = np.random.default_rng(72)
    c = jnp.asarray(np.linalg.qr(rng.standard_normal((n, n)))[0])
    e = jnp.linspace(-1., 1., n)
    v_mf = jnp.diag(e/3)
    # G deliberately omits two reference occupied orbitals used in exchange.
    controls = dict(nocc=3, orbs=(6, 1), g_orbitals=(5, 2, 4),
                    screening_occupied=(2, 0), screening_virtual=(6, 4),
                    nw=8, v_mf=v_mf)
    packed = prepare_restricted(ri.factors(parameters, aux_parameters), c, e,
                                 fock=v_mf, hcore=v_mf, density=v_mf, **controls)
    # One binding for the metric and the entire auxiliary stream.
    from gradscf.gw import integrals as gw_integrals
    calls = []
    original_pack = type(ri)._pack

    def pack(self, *args):
        calls.append(self)
        return original_pack(self, *args)

    monkeypatch.setattr(type(ri), "_pack", pack)
    streamed = prepare_streamed_restricted(ri, parameters, aux_parameters, c, e, **controls)
    assert calls == [ri]
    # Force a permuted shared-column mapping even on CPU.
    monkeypatch.setattr(gw_integrals, "_projection_columns", lambda *args: (6, 2, 0, 1))
    merged = prepare_streamed_restricted(ri, parameters, aux_parameters, c, e, **controls)
    assert calls == [ri, ri]
    for actual, expected in zip(jax.tree.leaves(merged["vertices"]), jax.tree.leaves(packed["vertices"])):
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-11)
    np.testing.assert_allclose(merged["delta_v"], packed["delta_v"], atol=2e-12, rtol=1e-11)
    for name in packed["vertices"]:
        np.testing.assert_allclose(streamed["vertices"][name], packed["vertices"][name],
                                   atol=2e-12, rtol=1e-11)
    np.testing.assert_allclose(streamed["delta_v"], packed["delta_v"], atol=2e-12, rtol=1e-11)

    def screened(t, data):
        pairs = e[jnp.array([2, 0])] + .03*t, e[jnp.array([6, 4])] - .02*t
        return screen_restricted(data, pairs, jnp.array([0., .3, 1.2]))

    expected = jax.jvp(lambda t: screened(t, packed), (0.,), (1.,))
    actual = jax.jvp(lambda t: screened(t, streamed), (0.,), (1.,))
    for lhs, rhs in zip(actual, expected):
        np.testing.assert_allclose(lhs, rhs, atol=2e-12, rtol=1e-10)
