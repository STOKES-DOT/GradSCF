"""H3+ singlet crossing. Independent PySCF finite differences in bohr and Ha."""
import numpy as np
import pytest


def _states(mol, tda):
    """Diagonalize the complete singlet response, including both TDHF sectors."""
    from pyscf import scf, tdscf

    mf = scf.RHF(mol).run(conv_tol=1.e-14, conv_tol_grad=1.e-12)
    assert mf.converged
    a, b = (x[0, :, 0, :] for x in tdscf.TDHF(mf).get_ab())
    if tda:
        energies, z = np.linalg.eigh(a)
    else:
        # Stable symmetric reduction keeps the metric Gram matrix accurate
        # for nearly degenerate roots, even when differentiating their sum.
        chol = np.linalg.cholesky(a-b)
        w2, u = np.linalg.eigh(chol.T @ (a+b) @ chol)
        assert w2[0] > 0
        energies = np.sqrt(w2)
        plus = chol @ u / np.sqrt(energies)
        minus = np.linalg.solve(chol.T, u) * np.sqrt(energies)
        z = np.vstack((plus+minus, plus-minus)) * .5
    assert energies[0] > 0 and energies[2] - energies[1] > .1
    return mf.mo_coeff, energies[:2], z[:, :2]


def _transport(left, c, right, state, tda):
    from pyscf import gto

    cp, energies, z = state
    m = c.T @ gto.intor_cross("int1e_ovlp", left, right) @ cp
    overlap = m[0, 0] * m[1:, 1:]
    if tda:
        # Symmetric spatial pair with one occupied and one virtual orbital.
        moved = (overlap + m[1:, :1] @ m[:1, 1:]) @ z
    else:
        moved = np.vstack([overlap @ block for block in np.split(z, 2)])
    return energies, moved


def _check_crossing(basis, tda):
    from pyscf import gto
    from examples.nac.h3_intersection import geometry, reference, at_crossing, pair_scan, splitting_slopes

    center, axes = geometry()
    mf = reference(basis)
    block, probes, dproj = at_crossing(mf, tda=tda)
    assert block.valid and block.external_gap > .1
    slopes = splitting_slopes(block.projected_derivative)
    assert min(slopes) > .1
    np.testing.assert_allclose(slopes[0], slopes[1], rtol=1.e-7)
    u = np.asarray(block.frame)
    sign = np.ones((len(u), 1))
    if not tda:
        sign[len(u)//2:] = -1.
    mol = gto.M(atom=list(zip(["H"]*3, center)), charge=1, basis=basis, unit="Bohr", verbose=0)

    def at(q):
        return mol.set_geom_(center + q, unit="Bohr", inplace=False)

    def observables(q):
        right = at(q)
        e, z = _transport(mol, np.asarray(mf.mo_coeff), right, _states(right, tda), tda)
        # Compare in the same frame even if both roots exchange order or sign.
        rot, s, vh = np.linalg.svd(u.T @ (sign*z))
        assert min(s) > .999
        polar = rot @ vh
        return (polar * e) @ polar.T, z @ (z.T @ (sign*probes))

    h = 1.e-5
    for k, axis in enumerate(axes):
        hp, pp = observables(h*axis)
        hm, pm = observables(-h*axis)
        np.testing.assert_allclose(block.projected_derivative[k], (hp-hm)/(2*h),
                                   atol=2.e-7, rtol=0.)
        np.testing.assert_allclose(dproj[k], (pp-pm)/(2*h), atol=2.e-7, rtol=0.)

    # Off the crossing, compare the oriented ket derivative in a fixed gauge.
    q = .001 * axes[0]
    left = at(q)
    c, energies, frame = _states(left, tda)
    scan = pair_scan(mf, tda=tda)
    undefined = scan(center)
    assert not undefined.valid and abs(undefined.energy_gap) < 1.e-10
    assert np.isnan(undefined.vector).all()
    pair = scan(center + q)
    # The gap is linear in radius and the transverse coupling scales as 1/(2r).
    for radius, resolved in ((.001, pair), (.001, scan(center-q)), (1.e-5, scan(center+.01*q))):
        assert resolved.valid
        np.testing.assert_allclose(resolved.energy_gap/radius, slopes[0], rtol=5.e-4)
        np.testing.assert_allclose(abs(np.sum(resolved.vector*axes[1]))*radius, .5, rtol=1.e-3)
    np.testing.assert_allclose(pair.energy_gap, energies[1]-energies[0], rtol=0., atol=2.e-9)

    def overlap(step):
        right = at(q + step*axes[1])
        _, z = _transport(left, c, right, _states(right, tda), tda)
        weights = frame.T @ (sign*z)[:, 1]
        assert abs(weights[1]) > .999
        return weights[0]*np.sign(weights[1])

    def difference(step):
        return (overlap(step) - overlap(-step))/(2*step)

    fd = (4*difference(5.e-7) - difference(1.e-6))/3
    # Independent solvers can return different phases for each central state.
    np.testing.assert_allclose(abs(np.sum(pair.vector*axes[1])), abs(fd), rtol=2.e-7, atol=0.)

    # Independent holonomy around a 0.001 bohr circle. Reuse the starting
    # ket at closure so that every arbitrary phase occurs exactly twice.
    previous, co, v = left, c, frame
    parity = np.ones(2)
    for k in range(1, 25):
        angle = 2*np.pi*k/24
        right = at(.001*(np.cos(angle)*axes[0] + np.sin(angle)*axes[1])) if k < 24 else left
        state = _states(right, tda) if k < 24 else (c, energies, frame)
        _, z = _transport(previous, co, right, state, tda)
        links = np.diag(v.T @ (sign*z))
        assert min(abs(links)) > .98
        parity *= np.sign(links)
        previous, co, v = right, state[0], state[2]
    np.testing.assert_array_equal(parity, [-1., -1.])


@pytest.mark.parametrize("basis", ["3-21g", "def2-svp"])
@pytest.mark.parametrize("tda", [True, False], ids=["cis", "tdhf"])
def test_h3_plus_crossing(basis, tda):
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1 if lib.num_threads() > 1 else None):
        _check_crossing(basis, tda)
