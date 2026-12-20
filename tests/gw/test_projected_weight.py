"""Group scores use the projected Green function, including cross terms."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import _adaptive as ev
from gradscf.gw import spectral


@pytest.mark.parametrize("size", [1, 2, 3])
def test_mass_against_complete_arrowhead_and_rotations(size):
    rng = np.random.default_rng(34)
    bath = np.array([-.7, -.4, .1, .1, .23, .9])
    h = np.diag(np.linspace(-.06, .03, size))
    vertex = .06*rng.normal(size=(bath.size, size))
    vertex[-1] = 0.
    values, vectors = np.linalg.eigh(np.block([[h, vertex.T], [vertex, np.diag(bath)]]))
    center = vectors[:size]
    mass = np.sum(center**2, axis=0)/size
    np.testing.assert_allclose(mass.sum(), 1., atol=2e-14)
    np.testing.assert_allclose(values@mass, np.trace(h)/size, atol=2e-14)
    np.testing.assert_allclose(values**2@mass, np.trace(h@h+vertex.T@vertex)/size, atol=2e-14)
    rotation = np.linalg.qr(rng.normal(size=(size, size)))[0]
    gamma = .003
    w = np.r_[values, .1, .9]
    expected = (gamma**2/((w[:, None]-values)**2+gamma**2))@mass
    score = jax.jit(jax.vmap(spectral.projected_weight, in_axes=(None, None, None, 0, None)))
    for a, b in [(h, vertex), (rotation.T@h@rotation, vertex@rotation)]:
        actual = score(a, bath, b, w, gamma)
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0.)
        assert np.all((actual >= 0.) & (actual <= 1.))


def test_group_score_distinguishes_signed_couplings_with_same_diagonals():
    h = jnp.zeros((2, 2))
    bath = jnp.array([.5, .5])
    v = jnp.array([[.1, .1], [.1, -.1]])
    def score(vertex):
        return spectral.projected_weight(h, bath, vertex, .0, .002)
    assert score(jnp.abs(v))-score(v) > .45
    # A complete pair of exactly degenerate poles carries total trace 2.
    np.testing.assert_allclose(score(v*0.), 1., atol=1.e-13)


def test_nonleader_flag_triggers_one_joint_probe():
    x = jnp.array([.03, .03])
    groups = ev._TraceGroups(jnp.array([0, 0]), jnp.array([2, 2]))
    repaired = ev._repair(x, jnp.zeros(2), jnp.zeros((1, 1)),
                          jnp.array([[[.001]], [[.003]]]), .001**2,
                          jnp.array([False, True]), .12, groups=groups)
    np.testing.assert_array_equal(repaired[0], repaired[1])
    np.testing.assert_allclose(repaired**2, .002-.001**2, atol=1.e-10, rtol=0.)


def test_streamed_block_keeps_cross_terms_and_spin_frame():
    rng = np.random.default_rng(77)
    omega = jnp.array([.43, .72])
    b = jnp.asarray(rng.normal(size=(3, 6, 4))*.1)
    proj = jnp.asarray(rng.normal(size=(2, 3)))
    signed = jnp.einsum("lq,qpg->plg", proj, b)
    poles = jnp.asarray(rng.normal(size=(2, 2, 4)))
    groups = ev._TraceGroups(jnp.array([0, 1, 2, 3, 4, 3]), jnp.array([1, 1, 1, 2, 1, 2]))
    e = jnp.array([-.3, .1, .5, .12, .6, .12004])
    base = e.at[5].set(e[3])
    v = (signed[jnp.array([3, 5])]/jnp.sqrt(2*omega[None, :, None])).reshape(2, -1).T
    expected = spectral.projected_weight(.12*jnp.eye(2), poles[1].ravel(), v, .12002, .002)
    for weights in (ev._ProjectedWeights(omega, proj, b), ev._ProjectedWeights(omega, None, signed)):
        actual = jax.jit(ev._block_mass)(3, e, base, poles, weights, groups, .002)
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0.)


def test_isolated_recheck_after_failed_simultaneous_trial(monkeypatch):
    # The doublet has a bath pole at .5. The third level sees the
    # doublet energy plus .5. Promoting both at once moves that pole
    # onto the third level's trial root and produces a negative slope.
    eta = .001
    def roots(r):
        return np.sort(np.roots([1., -.04, eta**2-r, -.04*eta**2]).real)

    weak, _, strong = roots(.01)
    jump = strong-weak
    r = (jump-.04)*(jump**2+eta**2)/jump
    start = jnp.array([-.5, 0., 0., .5+weak, .5+weak, 1.+weak+roots(r)[0]])
    base = start.at[3:5].set(.54).at[5].set(1.+weak+.04)
    pair = jnp.sqrt(.5*jnp.diag(jnp.array([.01, .01, r]))).reshape(1, -1)

    def solve(limit):
        return ev._predict(start, base, start, jnp.zeros((1, 1)), pair, jnp.array([3, 4, 5]),
                           jnp.array([1, 2, 3]), jnp.array([0]), jnp.array([1]),
                           jnp.ones(3), False, eta, limit, 1.e-10, 1, spectral_width=True)

    np.testing.assert_array_equal(solve(1)[0], start)
    x, steps, repaired, _, _ = solve(40)
    assert steps <= 40
    np.testing.assert_allclose(x[3:5], .5+strong, atol=1.e-10, rtol=0.)
    np.testing.assert_array_equal(repaired, [False, False, False, True, True, False])
    offset = x[5]-x[3]-.5
    np.testing.assert_allclose(x[5]-base[5], r*offset/(offset**2+eta**2), atol=1.e-10, rtol=0.)

    # Equal projected mass must veto the extra move despite a higher Z.
    monkeypatch.setattr(ev, "_block_mass", lambda *args: jnp.asarray(.25))
    ev._predict.clear_cache()
    try:
        rejected, _, flags, _, _ = solve(40)
        np.testing.assert_allclose(rejected, start, atol=1.e-10, rtol=0.)
        assert not flags.any()
    finally:
        ev._predict.clear_cache()


@pytest.mark.parametrize("spin", [0, 1])
def test_facades_continue_an_explicit_spectrum_and_keep_reference_w(spin):
    from gradscf import gto, gw, scf

    molecule = gto.M(atom="H 0 0 0; H 0 0 1.", basis="sto-3g", charge=spin, spin=spin)
    ref = (scf.UHF if spin else scf.RHF)(molecule, init_guess="hcore").run()
    facade = gw.UGW if spin else gw.GW
    calc = facade(ref, method="evgw0", ev_solver="adaptive", broadening="spectral",
                  eta=.001, nw=24, conv_tol=1.e-9, max_cycle=60).conventional()
    original = calc.run().mo_energy
    result = calc.run(initial_guess=original).result
    assert result.converged and result.ev_iterations.predictor_steps == 1
    assert result.ev_iterations.cd_steps == 1
    np.testing.assert_allclose(result.mo_energy, original, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(result.screening_energy, ref.mo_energy, atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match="initial_guess"):
        facade(ref).kernel(initial_guess=original)
