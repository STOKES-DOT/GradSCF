"""Lab-frame CIS couplings from finite differences of PySCF determinant overlaps."""
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac
from gradscf_tools.tddft_response import nac_problem


def _singlets(x):
    # Axis order is (state, alpha string, beta string). String 0 is the
    # reference. The two spin excitations form a normalized singlet.
    ci = np.zeros((3, 5, 5))
    ci[0, 0, 0] = 1.
    ci[1:, 1:, 0] = ci[1:, 0, 1:] = x.T / np.sqrt(2.)
    return ci


def _overlaps(left, right, mo_overlap):
    # Replace occupied slot i in place, so the determinant carries the
    # fermionic sign of a^dagger_a a_i. Singles are in (i, a) order.
    strings = np.array([[0, 1], [2, 1], [3, 1], [0, 2], [0, 3]])
    minors = mo_overlap[strings[:, None, :, None], strings[None, :, None, :]]
    det = np.linalg.det(minors)
    overlap = np.einsum("pij,ik,jl,qkl->pq", left, det, det, right)
    # Align each moving many-electron ket to the same fixed bra.
    assert np.min(np.abs(np.diag(overlap))) > .999
    return overlap * np.sign(np.diag(overlap))


def test_cis_lab_frame_couplings_against_pyscf():
    pytest.importorskip("pyscf")
    from pyscf import gto as pgto, lib, scf as pscf, tdscf

    # Nonplanar H4 has isolated singlets and nonzero orbital contributions.
    r = np.array([[0., 0., 0.], [.15, .35, 1.4], [2.2, -.15, .5], [2.65, .4, 2.1]])
    spec = dict(atom=[("H", xyz) for xyz in r], basis="sto-3g", unit="Bohr")
    mf = scf.RHF(gto.M(**spec), jk_backend="direct", direct_scf_tol=0., init_guess="hcore",
                 conv_tol=1e-13, conv_tol_grad=1e-10, conv_tol_density=1e-11).run()
    assert mf.converged
    model = nac_problem(mf, tda=True)
    solver = EigenSolverConfig(method="dense", atol=1e-11)
    result = nac.couplings(model, states=(0, 1, 2), solver=solver)
    anchor = nac.solve(model, nroots=2, solver=solver)
    left = _singlets(np.asarray(anchor.vectors)[:, :2])
    origin = pgto.M(**spec, verbose=0)

    def overlap(coords):
        mol = origin.set_geom_(coords, unit="Bohr", inplace=False)
        ref = pscf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert ref.converged
        a, _ = tdscf.TDA(ref).get_ab()
        _, x = np.linalg.eigh(a.reshape(4, 4))
        cross = pgto.intor_cross("int1e_ovlp", origin, mol)
        return _overlaps(left, _singlets(x[:, :2]), np.asarray(mf.mo_coeff).T @ cross @ ref.mo_coeff)

    step = 2e-4  # bohr
    fd = np.empty((3, 3) + r.shape)
    with lib.with_omp_threads(1 if lib.num_threads() > 1 else None):
        for atom, axis in np.ndindex(r.shape):
            dr = np.zeros_like(r)
            dr[atom, axis] = step
            fd[:, :, atom, axis] = (overlap(r + dr) - overlap(r - dr)) / (2 * step)

    # A rigid translation leaves all CIS amplitudes unchanged. The surviving
    # lab-frame terms probe the orbital contribution alone in both channels.
    assert np.linalg.norm(fd[0, 1].sum(axis=0)) > .05
    assert np.linalg.norm(fd[1, 2].sum(axis=0)) > .20
    np.testing.assert_allclose(result.vectors, fd, rtol=0., atol=2e-6)


@pytest.mark.parametrize("cart", [False, True])
def test_single_sided_ao_overlap_water_def2_svp(cart):
    """A moving d shell checks both the bra/ket distinction and AO transform."""
    import jax
    import jax.numpy as jnp
    from gradscf import integrals
    from gradscf_tools.molecular_ep import _cross_overlap_fn
    pgto = pytest.importorskip("pyscf.gto")
    atom = "O 0 0 0; H .1 1.43 1.1; H 0 -1.43 1.1"
    mol = pgto.M(atom=atom, basis="def2-svp", unit="Bohr", cart=cart, verbose=0)
    top, params = integrals.prepare_basis(atom, "def2-svp", unit="Bohr", cart=cart)
    r = jnp.asarray(mol.atom_coords())
    owners = np.argmin(np.linalg.norm(np.asarray(params.centers[:, None]-r), axis=2), axis=1)
    overlap = _cross_overlap_fn(top, params, owners)
    dr = jnp.zeros_like(r).at[0, 1].set(1.)
    _, right = jax.jvp(lambda t: overlap(r, t), (r,), (dr,))
    _, both = jax.jvp(lambda t: overlap(t, t), (r,), (dr,))
    np.testing.assert_allclose(right+right.T, both, rtol=0., atol=2.e-12)
    assert np.linalg.norm(right-right.T) > .01
    def displaced(h):
        ket = mol.set_geom_(np.asarray(r + h*dr), unit="Bohr", inplace=False)
        return pgto.intor_cross("int1e_ovlp", mol, ket)
    step = 1.e-5
    np.testing.assert_allclose(right, (displaced(step)-displaced(-step))/(2*step),
                               rtol=0., atol=2.e-8)
