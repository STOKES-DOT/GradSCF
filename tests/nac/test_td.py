"""Matrix-free molecular singles and full RPA connections, in bohr^-1."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ci, gto, scf, tdscf
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac


def _spec(unrestricted, dz=0.):
    if unrestricted:
        atom = [('H', (0, 0, 0)), ('H', (.1, .35, 1.4)), ('H', (2.8, 0, .2 + dz))]
        return dict(atom=atom, unit="Bohr", basis="sto-3g", spin=1)
    return dict(atom=[('He', (0, 0, 0)), ('H', (0, 0, 1.5 + dz))], unit="Bohr",
                basis="3-21g", charge=1)


def _reference(method, **options):
    mol = gto.M(**_spec(method in (scf.UHF, scf.UKS)))
    return method(mol, jk_backend="direct", direct_scf_tol=0., init_guess="hcore",
                  conv_tol=1.e-12, conv_tol_grad=1.e-9, conv_tol_density=1.e-10, **options).run()


def _pyscf_connection(unrestricted, tda):
    """Finite differences of independently relaxed, phase-aligned X/Y frames."""
    from pyscf import gto as pgto, scf as pscf, tdscf

    def states(dz):
        mol = pgto.M(**_spec(unrestricted, dz), verbose=0)
        mf = (pscf.UHF if unrestricted else pscf.RHF)(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-11)
        td = (tdscf.TDA if tda else tdscf.TDHF)(mf)
        td.nstates, td.conv_tol = 2, 1.e-12
        energies, xy = td.kernel()
        assert mf.converged and np.all(td.converged)
        return mf, energies, xy

    def channels(x):
        return x if unrestricted else (x,)

    anchor, energies, left = states(0.)

    def overlap(dz):
        right, _, xy = states(dz)
        cross = pgto.intor_cross("int1e_ovlp", anchor.mol, right.mol)
        result = np.zeros(2)
        for s, (c0, c) in enumerate(zip(channels(anchor.mo_coeff), channels(right.mo_coeff))):
            m = c0.T @ cross @ c
            for k, sign in enumerate((1.,) if tda else (1., -1.)):
                x = channels(xy[1][k])[s]
                n = x.shape[0]
                moved = m[:n, :n] @ x @ m[n:, n:].T
                result += sign * np.array([np.sum(channels(z[k])[s] * moved) for z in left])
        # PySCF's restricted transition amplitudes have metric norm 1/2.
        result *= 1. if unrestricted else 2.
        assert abs(result[1]) > .999
        return result[0] * np.sign(result[1])

    h = 2.e-4
    return energies[1] - energies[0], (overlap(h) - overlap(-h)) / (2*h)


def _checked_pair(source, method):
    problem = nac.prepare(source)
    solver = EigenSolverConfig(method=method, atol=1.e-10)
    pair = jax.jit(lambda: nac.coupling(problem, states=(1, 2), solver=solver))()
    assert pair.valid
    direction = jnp.zeros_like(problem.coordinates).at[-1, 2].set(1.)
    jvp = jax.jit(lambda v: nac.directional(problem, states=(1, 2), solver=solver, direction=v))
    np.testing.assert_allclose(jvp(direction), pair.vector[-1, 2], rtol=0., atol=1.e-9)
    return pair


@pytest.mark.parametrize("unrestricted,tda", [(False, False), (True, True), (True, False)])
def test_matrix_free_td_connection(unrestricted, tda):
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        gap, ref = _pyscf_connection(unrestricted, tda)
    mf = _reference(scf.UHF if unrestricted else scf.RHF)
    pair = _checked_pair(ci.UCIS(mf) if tda else tdscf.TDDFT(mf), "davidson")
    np.testing.assert_allclose(pair.energy_gap, gap, rtol=0., atol=2.e-8)
    # Individual roots can carry opposite phases in the two packages.
    np.testing.assert_allclose(abs(pair.vector[-1, 2]), abs(ref), rtol=0., atol=2.e-6)


@pytest.mark.parametrize("method,tda", [(scf.RKS, False), (scf.UKS, True)])
def test_lda_connection(method, tda):
    from gradscf.dft.xc import MissingJAXXCError, load_jax_xc

    try:
        load_jax_xc()
    except MissingJAXXCError:
        pytest.skip("LDA requires jax_xc")
    mf = _reference(method, xc="lda", grids_level=0, grid_block_size=256)
    pair = _checked_pair(tdscf.TDA(mf) if tda else tdscf.TDDFT(mf), "dense")
    assert abs(pair.vector[-1, 2]) > .01
