"""Molecular BSE mode couplings on fixed GW branches, CPU float64, bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, scf
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac
from gradscf_tools.gw_response import MolecularGW


@pytest.fixture(scope="module")
def h3_plus():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 2.75", charge=1, basis="sto-3g", unit="Bohr")
    return scf.RHF(mol, conv_tol=1.e-12, conv_tol_grad=1.e-10).run()


@pytest.mark.parametrize("method,tda,auxbasis", [
    ("g0w0", True, None), ("g0w0", False, "weigend"),
    ("evgw0", False, "weigend"), ("evgw", False, "weigend"), ("qsgw", False, "weigend"),
])
def test_moving_bse_against_aligned_overlap(h3_plus, method, tda, auxbasis, monkeypatch):
    options = {}
    if method in ("evgw", "evgw0"):
        options["frequency"] = "poles"
    if method == "qsgw":
        options["diis_space"] = 6
    model = MolecularGW(h3_plus, method=method, nw=24, eta=.001, auxbasis=auxbasis, **options)
    config = bse.BSEConfig(tda=tda, nroots=2, solver="dense")
    r = model.coordinates

    # Independent reference: fully rebuild the optical states on both sides
    # of the displacement and align their signs to a common bra.
    @jax.jit
    def states(point):
        q, root, _, _ = model.optical(point, config=config)
        return q.mo_coeff, root.x_amplitudes, root.y_amplitudes, root.excitation_energies

    c, x, y, energies = states(r)

    def overlap(point):
        cp, xp, yp, _ = states(point)
        s = c.T @ model._cross_overlap(r, point) @ cp

        def project(left, right):
            return jnp.einsum("kia,ij,ab,jb->k", left, s[:1, :1], s[1:, 1:], right[1])

        weights = project(x, xp) - project(y, yp)
        return weights[0] * jnp.sign(weights[1])

    h = 1.e-4
    dr = jnp.zeros_like(r).at[2, 0].set(h)
    expected = (overlap(r + dr) - overlap(r - dr)) / (2 * h)
    assert abs(expected) > .1

    calls = []
    solve = model._solve

    def counted(*args, **kwargs):
        calls.append(1)
        return solve(*args, **kwargs)

    monkeypatch.setattr(model, "_solve", counted)
    problem = model.nac_problem(config=config)
    assert problem.ground == tda
    solver = EigenSolverConfig(method="dense", atol=1.e-10)

    @jax.jit
    def pair(point):
        result = nac.coupling(replace(problem, coordinates=point), states=(1, 2), solver=solver)
        return result.valid, result.energy_gap, result.vector

    ok, gap, vector = pair(r)
    assert len(calls) == 1 and ok
    np.testing.assert_allclose(gap, energies[1] - energies[0], atol=1.e-9)
    np.testing.assert_allclose(abs(vector[2, 0]), abs(expected), rtol=2.e-5, atol=2.e-7)


def test_bse_spin_windows_and_guards(h3_plus):
    with pytest.raises(NotImplementedError, match="Matsubara"):
        MolecularGW(h3_plus, method="scgw").nac_problem(config=bse.BSEConfig())
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", spin=1, basis="sto-3g", unit="Bohr")
    mf = scf.UHF(mol, conv_tol=1.e-12, max_cycle=120).run()
    config = bse.BSEConfig(tda=False, singlet=None)
    with pytest.raises(NotImplementedError, match="auxiliary"):
        MolecularGW(mf).nac_problem(config=config)
    model = MolecularGW(mf, nw=24, eta=.001, auxbasis="weigend")
    with pytest.raises(ValueError, match="singlet"):
        model.nac_problem(config=bse.BSEConfig())
    problem = model.nac_problem(config=config, occupied=((1,), (0,)), virtual=((2,), (2,)))
    assert not problem.ground

    solver = EigenSolverConfig(method="dense")
    direction = jnp.zeros_like(problem.coordinates).at[2, 0].set(1.)

    @jax.jit
    def evaluate(v):
        pair = nac.coupling(problem, states=(1, 2), solver=solver)
        return pair, nac.directional(problem, states=(1, 2), direction=v, solver=solver)

    pair, tangent = evaluate(direction)
    assert pair.valid and abs(tangent) > .1
    np.testing.assert_allclose(tangent, pair.vector[2, 0], rtol=0., atol=1.e-9)


def test_facade_preserves_evgw_branch_and_rejects_snapshots(h3_plus, monkeypatch):
    source = gw.GW(h3_plus, method="evgw0", frequency="poles", max_cycle=80, damp=.3,
                   conv_tol=1.e-10).density_fit("weigend").run()
    bs = bse.BSE(source, nroots=2, solver="dense", virtual=(2, 1)).run()
    with pytest.raises(TypeError, match="live"):
        nac.prepare(bse.BSE(bs.reference))
    with pytest.raises(NotImplementedError, match="screening"):
        nac.prepare(bse.BSE(source, screening_virtual=(1,)))

    original = MolecularGW._solve

    def check_seed(self, point, **kwargs):
        assert self.qp_initial is source.mo_energy
        return original(self, point, **kwargs)

    monkeypatch.setattr(MolecularGW, "_solve", check_seed)
    solver = EigenSolverConfig(method="dense", atol=1.e-10)
    data = nac.coupling(bs, states=(1, 2), solver=solver)
    assert data.valid and jnp.isfinite(data.vector).all()
    np.testing.assert_allclose(data.energy_gap, bs.e[1] - bs.e[0], atol=2.e-8, rtol=0.)
    bs.tda = False
    with pytest.raises(RuntimeError, match="changed"):
        nac.prepare(bs)
