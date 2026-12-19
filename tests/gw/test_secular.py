"""Dominant secular seeds, with the full shared arrowhead solve as oracle."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import branches


def _model():
    rng = np.random.default_rng(19)
    b = rng.normal(size=(5, 4, 4)) * .24
    return dict(base_energy=np.array([-.82, -.35, .6, 1.8]),
                mo_energy=np.array([-.9, -.23, .53, 1.4]), nocc=2,
                poles=np.array([.32, .32, .43, 1.1, 2.]),
                couplings=b+b.swapaxes(-1, -2))


def test_matches_shared_dense_with_repeated_poles_and_rotations():
    model = _model()
    order = (3, 0, 1, 2)
    ref = branches.pole_seeds(**model, orbs=order)
    assert ref.valid.all()
    for angle in (0., .673):
        c, s = np.cos(angle), np.sin(angle)
        b = model["couplings"].copy()
        b[:2] = np.einsum("ij,jmn->imn", np.array([[c, -s], [s, c]]), b[:2])
        phases = np.array([1., -1., 1., -1.])
        b *= phases[None, :, None] * phases[None, None, :]
        actual = branches.dominant_pole_seeds(**dict(model, couplings=b), orbs=order)
        assert actual.orbs == order and actual.valid.all()
        np.testing.assert_allclose(actual.seeds, ref.seeds, rtol=0, atol=2e-12)
        np.testing.assert_allclose(actual.weights, ref.weights, rtol=0, atol=2e-12)
        np.testing.assert_allclose(actual.pole_gap, ref.pole_gap, rtol=0, atol=2e-12)
        assert np.all(actual.weight_gap <= ref.weight_gap + 1.e-12)
        assert np.all(actual.residual_norms <= 1e-10)
        assert np.any(actual.weights < .5)


def test_dark_pole_and_exact_tie_do_not_get_a_seed():
    model = dict(base_energy=np.array([-2., 0.]), mo_energy=np.array([-1., 1.]), nocc=1,
                 poles=np.array([1.]), couplings=np.zeros((1, 2, 2)))
    out = branches.dominant_pole_seeds(**model)
    np.testing.assert_array_equal(out.valid, [False, True])
    assert np.isnan(out.seeds[0]) and out.seeds[1] == 0.
    model["couplings"][0, 0, 0] = np.sqrt(2.)
    tie = branches.dominant_pole_seeds(**model, orbs=(0,))
    assert not tie.valid[0] and np.isnan(tie.seeds[0])
    np.testing.assert_allclose(tie.weights, .5, atol=1e-13)


def test_close_competing_group_must_not_be_pruned_as_individual_roots():
    # Invert a three-peak spectral measure. Neither 0.30 satellite outranks
    # the 0.40 singleton, but the combined unresolved group does.
    x = np.array([0., 1.e-6, 2.])
    weights = np.array([.3, .3, .4])
    poles = np.sort(np.roots(sum(w*np.poly(np.delete(x, j)) for j, w in enumerate(weights))))
    r = 1 / np.sum(weights / (poles[:, None]-x)**2, axis=1)
    b = np.sqrt(.2*r)
    model = dict(base_energy=np.array([weights@x, 0.]),
                 mo_energy=poles + np.array([.1, -.1]), nocc=1, poles=np.array([.1]),
                 couplings=np.array([[[b[0], b[1]], [b[1], 0.]]]), orbs=(0,))
    ref = branches.pole_seeds(**model, gap_tol=1e-5)
    assert not ref.valid[0] and ref.candidates.sizes[0, 0] == 2
    out = branches.dominant_pole_seeds(**model, gap_tol=1e-5)
    assert not out.valid[0] and np.isnan(out.seeds[0])
    single = branches.dominant_pole_seeds(**model, gap_tol=1e-10)
    assert single.valid[0]
    np.testing.assert_allclose(single.seeds, 2., atol=1e-11)


def test_linear_workspace_and_early_termination(monkeypatch):
    model = dict(base_energy=np.array([-.3, .5]), mo_energy=np.array([-.3, .5]), nocc=1,
                 poles=np.linspace(1., 2., 4096), couplings=np.full((4096, 2, 2), 1e-6))
    with pytest.raises(ValueError, match="max_dense"):
        branches.pole_seeds(**model)
    with pytest.raises(ValueError, match="max_memory"):
        branches.dominant_pole_seeds(**model, max_memory=.5)
    monkeypatch.setattr(branches, "solve_hermitian", lambda *a, **k: pytest.fail("dense"))
    out = branches.dominant_pole_seeds(**model, max_memory=8.)
    assert out.valid.all()
    assert (out.intervals_solved == 1).all()
    assert (out.weights > .99).all()


def test_secular_selection_outside_ad_and_shape_contract():
    model = _model()
    f = lambda a: branches.dominant_pole_seeds(**dict(model, base_energy=a)).seeds[0]
    with pytest.raises(TypeError, match="host-only"):
        jax.jit(f)(jnp.asarray(model["base_energy"]))
    with pytest.raises(TypeError, match="host-only"):
        jax.grad(f)(jnp.asarray(model["base_energy"]))
    with pytest.raises(ValueError, match="orbs"):
        branches.dominant_pole_seeds(**model, orbs=(0, 0))
    with pytest.raises(ValueError, match="couplings"):
        branches.dominant_pole_seeds(**dict(model, couplings=np.tril(model["couplings"])))


def test_scalar_solver_failure_never_claims_a_seed(monkeypatch):
    from types import SimpleNamespace
    from scipy import optimize

    monkeypatch.setattr(optimize, "brentq",
                        lambda *a, **kw: (0., SimpleNamespace(converged=False)))
    out = branches.dominant_pole_seeds(**_model())
    assert not out.valid.any() and np.isnan(out.seeds).all()
