"""Stationary molecular guesses for adjacent geometries, CPU float64."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, scf
from gradscf.scf import rks
from gradscf_tools.gw_response import MolecularGW, _qp_guess
from gradscf_tools.molecular_response import _ElectronicSeed
from gradscf_tools.tddft_response import nac_problem


def test_spin_orbital_transport_guards():
    # Signed permutations act independently within the two spin frames.
    mf = jnp.array([[-1., -.4, .3, .6], [-.8, .1, .3, .4]])
    delta = jnp.array([[.04, -.02, .06, .03], [.01, .03, .05, -.02]])
    seed = _ElectronicSeed.capture(jnp.zeros((1, 3)), jnp.stack([jnp.eye(4)]*2),
                                   True, mf+delta, mf)
    levels = mf+.01
    overlap = jnp.stack([-jnp.eye(4)[[1, 0, 2, 3], :], jnp.eye(4)[[0, 2, 1, 3], :]])

    def guess(m, old=seed, **windows):
        return _qp_guess(old, levels, m, (2, 1), dict(orbs=(0, 1, 2), **windows))

    expected = levels + jnp.array([[-.02, .04, .06, 0.], [.01, .05, .03, 0.]])
    np.testing.assert_allclose(guess(overlap), expected, atol=1.e-15, rtol=0.)
    for rejected in (
        guess(.5*overlap), guess(overlap.at[0, 2, 2].set(jnp.nan)),
        guess(overlap[:, :, [0, 2, 1, 3]]),  # crosses alpha occupation
        guess(overlap[:, :, [0, 1, 3, 2]]),  # moves a frozen level
        guess(overlap, g_orbitals=(0, 1)),   # changes a correlation window
        guess(overlap, seed._replace(valid=False)),
        guess(overlap, seed._replace(qp_energy=mf.at[0, 0].set(2.))),  # gap inversion
    ):
        np.testing.assert_array_equal(rejected, levels)


@pytest.fixture(scope="module")
def reference():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 2.75", charge=1, basis="sto-3g", unit="Bohr")
    return scf.RHF(mol, init_guess="hcore", conv_tol=1.e-13, conv_tol_grad=1.e-11,
                   conv_tol_density=1.e-11, max_cycle=100).run()


def test_scf_seed_is_numerical_and_uses_new_metric(reference, monkeypatch):
    from gradscf_tools.molecular_response import MolecularEnergy

    model = MolecularEnergy(reference, forward="scf")
    q = model.coordinates.at[2, 0].add(.01)
    # Flip one orbital to distinguish the carried frame from the original.
    c = model.coefficients.at[:, 0].multiply(-1.)
    numerical = rks.run_rks_from_integrals_traceable
    starts = []

    def record(**kwargs):
        x, s = kwargs["init_mo_coeff"], kwargs["overlap"]
        np.testing.assert_allclose(x.T @ s @ x, np.eye(3), atol=1.e-12, rtol=0.)
        starts.append(x[:, 0])
        return numerical(**kwargs)

    monkeypatch.setattr(rks, "run_rks_from_integrals_traceable", record)
    for trial in (c, c.at[0, 0].set(jnp.nan)):
        seed = _ElectronicSeed.capture(model.coordinates, trial, True)
        state, _ = model.solve_with_inputs(q, seed=seed)
        assert state.stationary
    np.testing.assert_allclose(starts[0], -starts[1], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("method,forward", [
    ("cis", "scf"), ("evgw0", "scf"), ("evgw", "minimize")])
def test_moving_seed_preserves_stationary_response(reference, method, forward, monkeypatch):
    if method == "cis":
        problem = nac_problem(reference, forward=forward)
    else:
        source = MolecularGW(reference, method=method, forward=forward, frequency="poles",
                             max_cycle=80, eta=.001, auxbasis="weigend", conv_tol=1.e-10)
        problem = source.nac_problem(config=bse.BSEConfig(tda=False))

    numerical = rks.run_rks_from_integrals_traceable
    poles = gw.evgw_cd_restricted
    calls = []

    def scf_step(**kwargs):
        calls.append("scf")
        return numerical(**kwargs)

    def gw_step(**kwargs):
        calls.append("cold" if kwargs["initial_guess"] is None else "warm")
        return poles(**kwargs)

    monkeypatch.setattr(rks, "run_rks_from_integrals_traceable", scf_step)
    monkeypatch.setattr(gw, "evgw_cd_restricted", gw_step)

    @jax.jit
    def evaluate(r, seed):
        def energy(q):
            ops = problem.build_seeded(q, seed)
            # The trace is invariant to changes of orbital signs.
            value = ops.reference_energy + jnp.trace(ops.a.apply(jnp.eye(2)))
            return value, (ops.seed, ops.previous_overlap)
        return jax.value_and_grad(energy, has_aux=True)(r)

    r = problem.coordinates.at[2, 0].add(.01)
    q = r.at[2, 0].add(1.e-4)
    (_, (previous, _)), _ = evaluate(r, None)
    (e0, (cold, _)), g0 = evaluate(q, None)
    (e1, (warm, overlap)), g1 = evaluate(q, previous)
    assert previous.valid and cold.valid and warm.valid
    assert calls.count("scf") == (2 if forward == "scf" else 0)
    np.testing.assert_allclose(e1, e0, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(g1, g0, atol=1.e-8, rtol=0.)
    if method == "cis":
        assert warm.qp_energy is None
    else:
        assert calls.count("cold") == calls.count("warm") == 1
        np.testing.assert_allclose(warm.qp_energy, cold.qp_energy, atol=1.e-9, rtol=0.)
        expected = problem.basis.overlap(r, previous.coefficients, q, warm.coefficients)
        np.testing.assert_allclose(overlap, expected, atol=1.e-11, rtol=0.)
