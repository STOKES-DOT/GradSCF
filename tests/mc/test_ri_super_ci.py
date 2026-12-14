"""Small RI Super-CI blocks compared with the mixed AO derivative."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.mc import csf, orbitals


def _model(nmo, ncore, electrons, packed):
    rng = np.random.default_rng(612)
    # Noncontiguous partitions in a rectangular orthonormal MO frame.
    nao = nmo + 1
    order = tuple(rng.permutation(nmo))
    core, active = order[:ncore], order[ncore:ncore+3]
    pairs = orbitals._rotation_pairs(nmo, core, active)
    root = np.eye(nao) + .02*rng.normal(size=(nao, nao))
    overlap = root.T @ root
    c = np.linalg.solve(root, np.linalg.qr(rng.normal(size=(nao, nmo)))[0])
    h = rng.normal(size=(nao, nao))
    l = rng.normal(scale=.1, size=(5, nao, nao))
    l = l + l.swapaxes(1, 2)
    if packed:
        p, q = np.tril_indices(nao)
        l = l[:, p, q]
    ops = csf.make_csf_space(3, electrons, electrons[0]-electrons[1])
    ci = rng.normal(size=ops.size)
    density = ops.rdm12(ci / np.linalg.norm(ci))
    return (*map(jnp.asarray, (overlap, h+h.T, c)), *density, core, active, pairs,
            dict(df_factors=jnp.asarray(l), max_memory=64.))


@pytest.mark.parametrize("ncore,electrons,packed", [(0, (1, 1), False), (2, (2, 1), True)])
def test_ri_super_ci_matches_every_mixed_derivative(ncore, electrons, packed):
    s, h, c, d1, d2, core, active, pairs, options = _model(8, ncore, electrons, packed)
    # A general CI vector also tests terms that are nonsymmetric off stationarity.
    def reference(s, h, c, d1, d2):
        coupling, action = orbitals._super_ci_action(
            s, h, c, d1, d2, core, active, pairs, options)
        return coupling, jax.vmap(action, in_axes=1, out_axes=1)(jnp.eye(len(pairs)))

    expected = jax.jit(reference)(s, h, c, d1, d2)
    actual = orbitals._ri_super_ci_matrix(s, h, c, d1, d2, core, active, pairs, options)
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x, y, atol=2e-11, rtol=0.)


def test_ri_super_ci_checks_budget_before_projecting(monkeypatch):
    *args, options = _model(18, 2, (1, 1), False)
    assert len(args[-1]) > 64
    assert orbitals._ri_super_ci_matrix(*args, options) is not None

    def forbid(*args, **kwargs):
        raise AssertionError("Do not allocate the optional MO blocks")

    monkeypatch.setattr(orbitals, "transform_eri_blocks", forbid)
    assert orbitals._ri_super_ci_matrix(*args, dict(options, max_memory=.12)) is None
    assert orbitals._ri_super_ci_matrix(*_model(60, 2, (1, 1), False)) is None


def test_ri_super_ci_implicit_response(monkeypatch):
    def forbid(*args):
        raise AssertionError("Small fitted steps must avoid the mixed AO action")

    monkeypatch.setattr(orbitals, "_super_ci_action", forbid)
    rng = np.random.default_rng(804)
    n = 4
    eye = jnp.eye(n)
    h = jnp.diag(jnp.array([-2., -.8, -.1, .5]))
    aux = rng.normal(scale=.12, size=(6, n, n))
    factors = jnp.asarray(aux + aux.swapaxes(1, 2))
    ops = csf.make_csf_space(2, (1, 1), 0)

    def energy(scale):
        state = orbitals.solve_casscf(
            eye, h, eye, 0., ops, core=(0,), active=(1, 2),
            df_factors=factors * scale, max_cycle=120, conv_tol_grad=1e-8)
        return jnp.where(state.converged & state.response_valid, state.total_energy, jnp.nan)

    fd_step = 1e-4
    f = jax.jit(energy)
    finite = (f(1. + fd_step) - f(1. - fd_step)) / (2*fd_step)
    tangent = jax.jvp(f, (1.,), (1.,))[1]
    adjoint = jax.grad(f)(1.)
    assert np.all(np.isfinite([finite, tangent, adjoint]))
    np.testing.assert_allclose(tangent, finite, atol=2e-7, rtol=0.)
    np.testing.assert_allclose(adjoint, tangent, atol=2e-9, rtol=0.)
