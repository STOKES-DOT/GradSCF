"""Tiled, source-backed four-center BSE actions and response."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse
from gradscf.solvers import LinearSolverConfig


def model():
    rng = np.random.default_rng(432)
    q = jnp.array([-1.15, -.7, .25, .6, .86, 1.59])
    b = rng.normal(size=(7, 6, 6))*.035
    b = b+b.transpose(0, 2, 1)
    c = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    d = rng.normal(size=(3, 6, 6))*.12
    eri = np.einsum("Pij,Pkl->ijkl", b, b)
    return tuple(map(jnp.asarray, (q, q*.82, c, eri, d+d.transpose(0, 2, 1))))


@pytest.mark.parametrize("tda,singlet", [(True, True), (False, False), (False, True)])
def test_tiled_matches_full_oracle(tda, singlet):
    q, e, c, v, d = model()
    space = bse.make_bse_space(6, 2, occupied=(1, 0), virtual=(5, 2, 3))
    screen = bse.make_bse_space(6, 2, occupied=(0,), virtual=(3, 5))
    src = bse.ConventionalSource(c, eri=v)
    cfg = bse.BSEConfig(tda=tda, singlet=singlet, nroots=2, solver="davidson",
                        conv_tol=1.e-10, max_factor_elements=64, block_size=2)
    out = bse.run_bse(q, e, None, space, mo_eri=src, screening_space=screen, config=cfg)
    eri = jnp.einsum("mnrs,mi,nj,rk,sl->ijkl", v, c, c, c, c)
    ref = bse.run_bse(q, e, None, space, mo_eri=eri, screening_space=screen,
                      config=bse.BSEConfig(tda=tda, singlet=singlet, nroots=2, solver="dense"))
    assert out.screening_valid and np.all(out.converged & out.response_valid)
    np.testing.assert_allclose(out.excitation_energies, ref.excitation_energies, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(bse.oscillator_strengths(out, d, space),
                               bse.oscillator_strengths(ref, d, space), atol=1.e-9, rtol=0.)


def pack(v):
    i, j = np.tril_indices(v.shape[0])
    return v[i[:, None], j[:, None], i[None, :], j[None, :]]


@pytest.mark.parametrize("packed", [True, False])
def test_joint_optical_gradient_includes_ao_eri_coefficients_and_gaps(packed):
    q, e, c, v, d = model()
    space = bse.make_bse_space(6, 2, virtual=(4, 2))
    cfg = bse.BSEConfig(nroots=1, tda=False, solver="davidson", max_factor_elements=64,
                        conv_tol=1.e-10, block_size=1)
    def loss(t, tiled):
        coeff = c + t*.01*jnp.sin(c)
        ao = v*(1.+.08*t)
        if tiled:
            source = dict(eri_pair_matrix=pack(ao)) if packed else dict(eri=ao)
            eri = bse.ConventionalSource(coeff, **source)
            config = cfg
        else:
            eri = jnp.einsum("mnrs,mi,nj,rk,sl->ijkl", ao, coeff, coeff, coeff, coeff)
            config = bse.BSEConfig(nroots=1, tda=False, solver="dense")
        state = bse.run_bse(q*(1+.03*t), e*(1-.08*t), None, space, mo_eri=eri, config=config)
        return state.excitation_energies[0]+bse.oscillator_strengths(state, d, space)[0]

    trial = lambda t: loss(t, True)
    y, g = jax.jit(jax.value_and_grad(trial))(0.)
    _, tangent = jax.jit(lambda t: jax.jvp(trial, (t,), (jnp.ones_like(t),)))(0.)
    oracle = jax.jit(lambda t: loss(t, False))
    h = 1.e-4
    np.testing.assert_allclose(y, oracle(0.), atol=2.e-9, rtol=0)
    np.testing.assert_allclose(tangent, g, atol=1.e-9, rtol=0)
    np.testing.assert_allclose(g, (oracle(h)-oracle(-h))/(2*h), atol=2.e-8, rtol=2.e-6)


@pytest.mark.parametrize("empty", [True, False])
def test_swapped_order_and_matrix_free_screening(empty):
    q, e, c, v, _ = model()
    space = bse.make_bse_space(6, 2, occupied=(1, 0), virtual=(3,))
    screen = bse.make_bse_space(6, 2, occupied=() if empty else (0, 1))
    src = bse.ConventionalSource(c, eri_pair_matrix=pack(v))
    cfg = bse.BSEConfig(tda=False, nroots=1, conv_tol=1.e-10, max_factor_elements=24)
    actual = bse.run_bse(q, e, None, space, mo_eri=src, screening_space=screen, config=cfg)
    eri = jnp.einsum("mnrs,mi,nj,rk,sl->ijkl", v, c, c, c, c)
    expected = bse.run_bse(q, e, None, space, mo_eri=eri, screening_space=screen,
                           config=bse.BSEConfig(tda=False, nroots=1, solver="dense"))
    assert np.all(actual.converged)
    np.testing.assert_allclose(actual.excitation_energies, expected.excitation_energies,
                               atol=2.e-10, rtol=0.)


def test_native_direct_coordinate_response():
    from dataclasses import replace
    from gradscf import integrals
    from gradscf.integrals.backends.native.jk import NativeDirectBasis

    top, data = integrals.prepare_basis("H 0 0 0; H 0 0 .74", "sto-3g")
    plan = integrals.make_plan(top)
    space = bse.make_bse_space(2, 1)
    c = jnp.array([[.56, 1.15], [.56, -1.15]])
    e = jnp.array([-.9, 1.1])
    cfg = bse.BSEConfig(nroots=1, tda=True, max_factor_elements=1)
    def loss(t):
        r = data.centers.at[1, 2].add(t)
        basis = NativeDirectBasis(plan, replace(data, centers=r, nuclear_coords=r))
        source = bse.ConventionalSource(c, direct_basis=basis, max_memory=64.)
        state = bse.run_bse(e, e, None, space, mo_eri=source, config=cfg)
        return state.excitation_energies[0]
    grad = jax.jit(jax.grad(loss))(0.)
    tangent = jax.jit(lambda t: jax.jvp(loss, (t,), (jnp.ones_like(t),))[1])(0.)
    assert abs(grad) > 1.e-5
    h = 1.e-4
    np.testing.assert_allclose(grad, tangent, atol=1.e-9)
    np.testing.assert_allclose(grad, (loss(h)-loss(-h))/(2*h), atol=2.e-7)


def test_tile_caps_and_matvec_do_not_materialize_the_optical_matrix(monkeypatch):
    from gradscf.bse import conventional
    q, e, c, v, _ = model()
    space = bse.make_bse_space(6, 2)
    screen = bse.make_bse_space(6, 2, occupied=(1,), virtual=(2, 4))
    src = bse.ConventionalSource(c, eri_pair_matrix=pack(v))
    cfg = bse.BSEConfig(tda=False, nroots=2, block_size=1, max_factor_elements=32)
    shapes = []
    original = conventional.transform_eri_blocks
    def observe(spaces, requests, **kwargs):
        for request in requests:
            shape = tuple(spaces[i].shape[1] for i in request)
            assert np.prod(shape) <= cfg.max_factor_elements
            shapes.append(shape)
        return original(spaces, requests, **kwargs)
    monkeypatch.setattr(conventional, "transform_eri_blocks", observe)
    def apply(c, x):
        source = bse.ConventionalSource(c, eri_pair_matrix=src.eri_pair_matrix)
        a, b, *_ = conventional.build_tiled_operators(q, e, source, space, screen, cfg)
        return a.apply(x) + b.apply(x)
    x = jnp.arange(space.size, dtype=float)
    def inspect(value):
        if hasattr(value, "jaxpr"):
            inspect(value.jaxpr)
        elif hasattr(value, "eqns"):
            for equation in value.eqns:
                for var in equation.outvars:
                    shape = getattr(getattr(var, "aval", None), "shape", ())
                    assert shape not in ((space.size, space.size), (space.nmo,)*4,
                                         (2, 4, 2, 4), (2, 2, 4, 4))
                inspect(equation.params)
        elif isinstance(value, dict):
            for x in value.values():
                inspect(x)
        elif isinstance(value, (tuple, list)):
            for x in value:
                inspect(x)
    inspect(jax.make_jaxpr(apply)(c, x))
    inspect(jax.make_jaxpr(jax.grad(lambda c: apply(c, x).sum()))(c))
    assert shapes
    with pytest.raises(ValueError, match="max_factor_elements"):
        bse.run_bse(q, e, None, space, mo_eri=src,
                    config=bse.BSEConfig(max_factor_elements=1))
    with pytest.raises(ValueError, match="memory|budget"):
        bse.run_bse(q, e, None, space, mo_eri=bse.ConventionalSource(
            c, eri=v, max_memory=1.e-6), config=cfg)


def test_tight_budget_streams_both_sides_and_static_screen():
    q, e, c, v, _ = model()
    space = bse.make_bse_space(6, 3)
    source = bse.ConventionalSource(c, eri_pair_matrix=pack(v))
    # Each panel has 27 elements. The dielectric, small-pair cache and
    # optical matrices would each require 81.
    opts = bse.BSEConfig(tda=False, nroots=1, max_factor_elements=27)
    out = bse.run_bse(q, e, None, space, mo_eri=source, config=opts)
    eri = jnp.einsum("mnrs,mi,nj,rk,sl->ijkl", v, c, c, c, c)
    ref = bse.run_bse(q, e, None, space, mo_eri=eri,
                      config=bse.BSEConfig(tda=False, nroots=1, solver="dense"))
    assert np.all(out.response_valid)
    np.testing.assert_allclose(out.excitation_energies, ref.excitation_energies,
                               atol=2.e-9, rtol=0.)


def test_facade_uses_one_integral_layout_and_invalidates_changed_policy():
    from gradscf import gw, bse, scf, gto
    mf = scf.RHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")).run()
    qp = gw.GW(mf, nw=12).conventional().run()
    tiled = bse.BSE(qp, nroots=1, tda=False, matrix_free=True).run()
    full = bse.BSE(qp, nroots=1, tda=False, matrix_free=False).run()
    assert isinstance(tiled.reference.mo_eri, bse.ConventionalSource)
    assert not isinstance(full.reference.mo_eri, bse.ConventionalSource)
    np.testing.assert_allclose(tiled.e, full.e, atol=1.e-10)
    np.testing.assert_allclose(tiled.oscillator_strength(), full.oscillator_strength(), atol=1.e-10)
    tiled.matrix_free = False
    with pytest.raises(RuntimeError):
        tiled.oscillator_strength()
    with pytest.raises(ValueError, match="Davidson"):
        bse.BSE(qp, nroots=1, solver="dense", matrix_free=True).run()
