"""Moving molecular surfaces, cross-geometry overlaps and spectral guards."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, ci, gto, scf, tdscf
from gradscf.dynamic.electronic import molecular
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac

SOLVER = EigenSolverConfig(method="dense", atol=1.e-10)


@pytest.fixture(scope="module")
def mf():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 2.75", charge=1, basis="sto-3g", unit="Bohr")
    return scf.RHF(mol, init_guess="hcore", conv_tol=1.e-13, conv_tol_grad=1.e-11,
                   conv_tol_density=1.e-11, max_cycle=100).run()


@pytest.mark.parametrize("tda", [True, False])
def test_motion(mf, tda, monkeypatch):
    from gradscf_tools.molecular_response import MolecularEnergy
    source = ci.CIS(mf) if tda else tdscf.TDDFT(mf)
    roots = nac.solve(source, nroots=2, solver=SOLVER)
    calls = []
    solve = MolecularEnergy.solve_with_inputs
    def counted(self, *args, **kwargs):
        calls.append(self.forward)
        return solve(self, *args, **kwargs)
    monkeypatch.setattr(MolecularEnergy, "solve_with_inputs", counted)

    states = (0, 1, 2) if tda else (1, 2)
    model = molecular(source, states=states, solver=SOLVER)
    evaluate = jax.jit(model.evaluate)
    r = model.coordinates.ravel()
    v = jnp.zeros_like(r).at[-3].set(1.)
    step = 1.e-4
    point = evaluate(r)
    assert point.valid
    assert calls == ["scf"]
    assert point.gradient.shape == (len(states), len(states), len(r))
    assert point.vectors.shape[1] == len(states)
    np.testing.assert_allclose(point.energies[-2:], mf.e_tot + roots.energies, atol=2.e-10, rtol=0.)
    if tda:
        np.testing.assert_allclose(point.energies[0], mf.e_tot, atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(model.overlap(r, point, r, point), np.eye(len(states)), atol=2.e-10)
    def displaced(delta):
        pos = r + delta*v
        shifted = evaluate(pos)
        assert shifted.valid
        overlap = model.overlap(r, point, pos, shifted)
        return shifted.energies, overlap*jnp.sign(jnp.diag(overlap))
    ep, zp = displaced(step)
    em, zm = displaced(-step)
    assert calls == ["scf"]
    slopes = (ep-em)/(2*step)
    diff = point.energies[None, :] - point.energies[:, None]
    response = diff * (zp-zm)/(2*step)
    assert np.max(abs(slopes)) > .01 and abs(response[-2, -1]) > .01
    np.testing.assert_allclose(point.gradient @ v, response+jnp.diag(slopes), atol=2.e-7, rtol=0.)


def test_moving_ev_bse_uses_one_scf(mf, monkeypatch):
    from gradscf_tools.gw_response import MolecularGW

    source = MolecularGW(mf, method="evgw0", auxbasis="weigend", eta=.001,
                         max_cycle=80, conv_tol=1.e-10, forward="scf", frequency="poles")
    count = []
    solve = source.reference.solve_with_inputs
    def wrapped(*args, **kwargs):
        count.append(1)
        return solve(*args, **kwargs)
    monkeypatch.setattr(source.reference, "solve_with_inputs", wrapped)
    model = molecular(source, states=(1, 2), solver=SOLVER, config=bse.BSEConfig(tda=False))
    evaluate = jax.jit(model.evaluate)
    r = model.coordinates.ravel()
    v = jnp.zeros_like(r).at[-3].set(1.)
    step = 1.e-4
    point, plus, minus = map(evaluate, (r, r+step*v, r-step*v))
    assert count == [1]
    assert point.valid and plus.valid and minus.valid
    np.testing.assert_allclose(np.diag(point.gradient @ v),
                               (plus.energies-minus.energies)/(2*step), atol=2.e-7, rtol=0.)
    np.testing.assert_allclose(model.overlap(r, point, r, point), np.eye(2), atol=2.e-10, rtol=0.)
    assert abs(point.gradient[0, 1, -3]) > .01


def test_moving_guards(mf):
    with pytest.raises(ValueError, match="ground"):
        molecular(tdscf.TDDFT(mf), states=(0, 1))
    with pytest.raises(ValueError, match="ascending"):
        molecular(ci.CIS(mf), states=(2, 1))
    model = molecular(ci.CIS(mf), states=(1, 2), solver=SOLVER, gap_tol=10.)
    with pytest.raises(ValueError, match="flattened"):
        model.evaluate(model.coordinates)
    unresolved = jax.jit(model.evaluate)(model.coordinates.ravel())
    assert not unresolved.valid and np.isnan(unresolved.gradient).all()
