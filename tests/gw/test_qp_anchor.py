"""Device-side secular selection, finite-eta rejection and implicit response."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import qp
from gradscf.gw._qp_anchor import _dominant, secular_anchor
from test_gw_differentiability import _h2_inputs
from test_gw_qp import _context


def test_device_arrowhead_matches_dense_with_repeated_and_dark_poles():
    rng = np.random.default_rng(33)
    bath = np.sort(rng.normal(size=24))
    bath[5] = bath[4]
    vertices = rng.normal(size=(12, bath.size)) * .17
    vertices[:, 2::5] = 0.
    base = rng.normal(size=len(vertices))
    group = np.arange(bath.size)
    group[5] = 4
    solve = jax.jit(jax.vmap(_dominant, in_axes=(0, None, None, 0)))
    result = solve(base, bath, group, vertices)
    assert result.valid.all()
    for i, (a, v) in enumerate(zip(base, vertices)):
        matrix = np.diag(np.r_[a, bath])
        matrix[0, 1:] = matrix[1:, 0] = v
        e, u = np.linalg.eigh(matrix)
        z = u[0]**2
        best, runner = np.argsort(-z)[:2]
        np.testing.assert_allclose(result.energy[i], e[best], atol=3e-13, rtol=0)
        np.testing.assert_allclose(result.weight[i], z[best], atol=3e-13, rtol=0)
        assert result.weight_gap[i] <= z[best]-z[runner]+1e-12


@pytest.mark.parametrize("mode", ["implicit", "explicit"])
def test_tied_dominant_poles_reject_response(monkeypatch, mode):
    # One active bath pole at the static base yields equal 1/2 weights.
    shared, stacked = _context()
    shared.update(mo_energy=jnp.array([-.5, .5]),
                  channels=((jnp.array([-.5, .5]), jnp.array([[[.2]]]), 2.),))
    p = .5+jnp.sqrt(1.16)
    r = .02/jnp.sqrt(1.16)
    v = jnp.array([[[0., .5]]])
    stacked.update(b_pm=v, b_mp=v)
    monkeypatch.setattr(qp, "sigma_cd_batch",
                        lambda w, *args, **kwargs: (r/(w-p)).astype(jnp.complex128))

    def run(x):
        return qp.solve_qp_batch(x[None], jnp.zeros(1), shared, stacked,
            occupied=jnp.array([False]), method="secular", diff_mode=mode,
            return_diagnostics=True, tol=1.e-10)

    _, done, diag = run(p)
    assert not done[0] and not diag.anchor.valid[0]
    assert np.isnan(diag.weight[0]) and diag.candidates.ambiguous[0]
    with pytest.raises(Exception, match="branch ambiguous|not converged"):
        jax.grad(lambda x: run(x)[0].sum())(p)


def test_reject_correction_outside_isolation_radius_and_conflicting_controls(monkeypatch):
    shared, stacked = _context()
    monkeypatch.setattr(qp, "sigma_cd_batch",
                        lambda w, *args, **kwargs: jnp.full_like(w, 1.25))
    e = jnp.array([-.5])
    def run(**kwargs):
        return qp.solve_qp_batch(e, jnp.zeros_like(e), shared, stacked, occupied=e<0,
                                 method="secular", return_diagnostics=True, **kwargs)
    _, done, diag = run()
    assert diag.anchor.valid[0] and not done[0] and not diag.branch_valid[0]
    assert diag.candidates.selected_index[0] == -1
    with pytest.raises(ValueError, match="qp_initial"):
        run(initial_guess=e)
    with pytest.raises(ValueError, match="qp_scan"):
        run(root_scan=qp.QPScan())
    with pytest.raises(ValueError, match="max_memory"):
        run(max_memory=.0001)
    with pytest.raises(ValueError, match="real molecular"):
        secular_anchor(e, dict(shared, conjugate=True), stacked)


def test_selected_orbitals_and_cached_resolvent_share_the_same_anchor():
    kw = dict(**_h2_inputs(), nw=24, qp_tol=1.e-10, qp_solver="secular")
    full = gw.g0w0_cd_restricted(**kw, resolvent_expansion=True)
    selected = gw.g0w0_cd_restricted(**kw, orbs=(1,))
    conventional = dict(kw)
    b = conventional.pop("df_factors")
    bare = gw.g0w0_cd_restricted(**conventional, eri=jnp.einsum("Pij,Pkl->ijkl", b, b))
    assert full.converged and selected.converged and bare.converged
    assert full.qp_candidates.energies.shape == (2, 1)
    assert not selected.qp_anchor.valid[0] and np.isnan(selected.qp_anchor.energy[0])
    np.testing.assert_allclose(bare.qp_anchor.energy, full.qp_anchor.energy, atol=2e-12)
    np.testing.assert_allclose(selected.qp_anchor.energy[1], full.qp_anchor.energy[1], atol=2e-12)
    np.testing.assert_allclose(bare.mo_energy, full.mo_energy, atol=2e-10)
    np.testing.assert_allclose(selected.mo_energy[1], full.mo_energy[1], atol=2e-10)
    with pytest.raises(ValueError, match="qp_solver"):
        gw.g0w0_cd_restricted(**dict(kw, qp_solver="hybrid"))
