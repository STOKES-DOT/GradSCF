"""Reuse ordered four-center GW transition blocks in matrix-free optical response."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse
from gradscf.bse import conventional
from gradscf.gw.conventional import prepare
from gradscf.solvers import LinearSolverConfig
from test_conventional_matrix_free import model, pack


def _source(c, e, v, screen, *, packed=False):
    # Use the GW driver's real ordered transform, including its G/P transpose.
    source = dict(eri_pair_matrix=pack(v)) if packed else dict(eri=v)
    full = tuple(range(c.shape[1]))
    data = prepare(c, e, source=source, nocc=screen.nocc, orbs=full, gi=full,
                   oi=screen.occupied, va=screen.virtual, nw=8, fock=None,
                   hcore=None, density=jnp.eye(len(c)), v_mf=jnp.eye(len(c)),
                   max_memory=64., reserved_bytes=0, config=None)
    return bse.ConventionalSource(c, **source, transition_matrix=data["matrix"],
        transition_vertices=data["right"].transpose(1, 2, 0),
        screening_window=(screen.occupied, screen.virtual))


def _actions(q, e, source, space, screen, cfg):
    a, b, valid, _ = conventional.build_tiled_operators(q, e, source, space, screen, cfg)
    trial = jnp.linspace(-.6, .4, space.size)
    return a.apply(trial), b.apply(trial), valid


@pytest.mark.parametrize("iterative", [False, True])
def test_reuse_skips_screening_transforms_but_keeps_bare_attraction(monkeypatch, iterative):
    q, e, c, v, _ = model()
    screen = bse.make_bse_space(6, 2, occupied=(1, 0), virtual=(4, 3, 5, 2))
    # More occupied than virtual levels in this optical window.
    space = bse.make_bse_space(6, 2, virtual=(4,))
    cfg = bse.BSEConfig(nroots=1, tda=False, block_size=1, screening_config=LinearSolverConfig(
        method="gmres" if iterative else "direct", rtol=1.e-11, atol=1.e-13))
    cached = _source(c, e, v, screen)
    reference = _actions(q, e, bse.ConventionalSource(c, eri=v), space, screen, cfg)
    original = conventional.transform_eri_blocks
    requests = []

    def observed(coefficients, blocks, **kwargs):
        requests.extend(blocks)
        return original(coefficients, blocks, **kwargs)

    monkeypatch.setattr(conventional, "transform_eri_blocks", observed)
    values = jax.jit(lambda src: _actions(q, e, src, space, screen, cfg))(cached)
    assert values[-1] and reference[-1]
    assert requests and set(requests) == {(0, 0, 1, 2)}
    for x, expected in zip(values[:2], reference[:2]):
        np.testing.assert_allclose(x, expected, atol=2.e-11, rtol=0.)


def test_ordered_window_match_shape_finite_and_memory_checks():
    q, e, c, v, _ = model()
    space = bse.make_bse_space(6, 2)
    screen = bse.make_bse_space(6, 2, virtual=(4, 3))
    source = _source(c, e, v, screen)
    bad = replace(source, transition_vertices=jnp.full_like(source.transition_vertices, jnp.nan))
    cfg = bse.BSEConfig(nroots=1, tda=False)
    assert not _actions(q, e, bad, space, screen, cfg)[-1]
    reverse = bse.make_bse_space(6, 2, virtual=(3, 4))
    values = _actions(q, e, bad, space, reverse, cfg)
    assert values[-1]
    expected = _actions(q, e, bse.ConventionalSource(c, eri=v), space, reverse, cfg)
    np.testing.assert_allclose(values[:2], expected[:2], atol=1.e-11)
    with pytest.raises(ValueError, match="together"):
        replace(source, transition_matrix=None)
    with pytest.raises(ValueError, match="full MO frame"):
        _actions(q, e, replace(source, transition_vertices=source.transition_vertices[:, :-1]),
                 space, screen, cfg)
    with pytest.raises(ValueError, match="memory|budget"):
        _actions(q, e, replace(source, max_memory=1.e-6), space, screen, cfg)


@pytest.mark.parametrize("packed", [False, True])
def test_cached_response_tracks_live_orbitals_integrals_and_screening_gaps(packed):
    q, e, c, v, d = model()
    space = bse.make_bse_space(6, 2, virtual=(3, 2, 4))
    screen = bse.make_bse_space(6, 2, occupied=(1,), virtual=(4, 3))
    cfg = bse.BSEConfig(nroots=1, tda=False, block_size=1, conv_tol=1.e-11)

    def loss(t, share):
        coeff = c + .01*t*jnp.sin(c)
        ao = v*(1.+.2*t)
        if share:
            src = _source(coeff, e, ao, screen, packed=packed)
        else:
            src = bse.ConventionalSource(coeff, eri=ao)
        result = bse.run_bse(q, e*(1+.03*t), None, space, mo_eri=src,
                             screening_space=screen, config=cfg)
        return result.excitation_energies[0]+bse.oscillator_strengths(result, d, space)[0]

    cached = lambda t: loss(t, True)
    value, grad = jax.jit(jax.value_and_grad(cached))(0.)
    reference, tangent = jax.jit(lambda t: jax.jvp(
        lambda z: loss(z, False), (t,), (1.,)))(0.)
    np.testing.assert_allclose(value, reference, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(grad, tangent, atol=1.e-9, rtol=1.e-8)
    h = 1.e-4
    forward = jax.jit(cached)
    np.testing.assert_allclose(grad, (forward(h)-forward(-h))/(2*h), atol=1.e-8, rtol=1.e-6)
