"""Regression tests for the experimental real, static RO-GW tensor TDA."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, scf
from gradscf.ci.hamiltonian import hamiltonian_matrix
from gradscf.ci.space import UCISpace


def _reference(n):
    # Geometry, Gaussian exponent and reference results from ro_gw_tensor_tda_check.py.
    coords = ["H 0 0 0", "H 1.5 0 0", "H .25 2.1 0", "H 2.8 1.95 .4"]
    mol = gto.M(atom="; ".join(coords[:n]), basis={"H": [[0, [.5, 1.]]]},
                spin=n-2, unit="Bohr")
    return (scf.ROHF if n > 2 else scf.RHF)(
        mol, init_guess="hcore", conv_tol=1e-12, conv_tol_density=1e-10,
        conv_tol_grad=1e-10, max_cycle=120).run()


def _dense(model, spin2, ms2=None):
    op, basis = bse.build_xbse_operator(model, spin2, ms2=ms2)
    return np.asarray(op.apply(jnp.eye(basis.size)))


def _model(r, kernel="selective"):
    return bse.build_xbse_model(r.response_f0, r.factors, r.screened, ncore=r.ncore,
                                nopen=r.nopen, kernel=kernel)


def test_one_electron_neutral_limit_and_response():
    # Deliberately put the reference on the second doublet. Both the signed
    # origin and a shift to D0 must work in a noncanonical orbital frame.
    h = jnp.array([[.1, .18, .04], [.18, -.6, .07], [.04, .07, .9]])
    b = jnp.array([[[.5, .3, .2], [.3, .6, .1], [.2, .1, .4]]])
    metric = jnp.array([[.7]])
    model = bse.one_electron_model(h, b, metric)
    w = np.einsum("Ppq,PQ,Qrs->pqrs", b, metric, b)
    np.testing.assert_allclose(model.fz, -.5 * w[:, 0, :, 0], atol=1e-13)
    np.testing.assert_allclose(model.f0, h + w[:, :, 0, 0] + model.fz, atol=1e-13)
    np.testing.assert_array_equal(model.h_eff, h)
    np.testing.assert_allclose(model.reference_energy, h[0, 0], atol=1e-13)
    levels, u = np.linalg.eigh(h)
    for ms2 in (-1, 1):
        np.testing.assert_allclose(np.linalg.eigvalsh(_dense(model, 1, ms2)),
                                   levels - h[0, 0], atol=1e-12, rtol=0.)
    out = bse.xbse(model)
    assert out.reference_root == 1 and set(out.sectors) == {1}
    np.testing.assert_allclose(out.sectors[1].e, levels - levels[1], atol=1e-12)
    with pytest.raises(ValueError, match="already fixed"):
        bse.xbse(model, one_electron="exact")
    rot = np.linalg.qr(np.random.default_rng(17).normal(size=(3, 3)))[0]
    rotated = bse.one_electron_model(rot.T @ h @ rot + 2 * np.eye(3),
                                      rot.T @ b @ rot, metric, kernel="screened")
    np.testing.assert_allclose(bse.xbse(rotated).relative_energies(1)[1],
                               levels - levels[0], atol=1e-12, rtol=0.)

    def gap(t):
        m = bse.one_electron_model(h + t * b[0], b, metric * (1 + t))
        return bse.xbse(m).relative_energies(1)[1][1]

    val, slope = jax.jvp(gap, (0.,), (1.,))
    expect = np.diag(u.T @ b[0] @ u)
    np.testing.assert_allclose(val, levels[1] - levels[0], atol=1e-12)
    np.testing.assert_allclose(slope, expect[1] - expect[0], atol=1e-11)
    np.testing.assert_allclose(jax.jit(jax.grad(gap))(0.), slope, atol=1e-11)
    np.testing.assert_allclose((gap(1e-5) - gap(-1e-5)) / 2e-5, slope, atol=1e-9)


def test_h2_standard_bse_limit_and_triplet_degeneracy():
    r = gw.rogw(_reference(2), frequency="poles")
    model = _model(r)
    b = r.factors
    gap = r.qp_energy[0, 1] - r.qp_energy[0, 0]
    triplet = gap - b[:, 1, 1] @ r.screened @ b[:, 0, 0]
    singlet = triplet + 2 * b[:, 1, 0] @ b[:, 1, 0]
    np.testing.assert_allclose(_dense(model, 0), np.diag([0., singlet]), atol=1e-10)
    for ms2 in (-2, 0, 2):
        np.testing.assert_allclose(_dense(model, 2, ms2), [[triplet]], atol=1e-11)
    np.testing.assert_allclose([singlet, triplet], [.79463734, .46844357], atol=1e-8, rtol=0)


def _residuals(j, w):
    # Independent LHS minus RHS of Qin et al. (21)-(26), for i=j=0, u=1, a=b=2.
    sf = -w.transpose(0, 2, 1, 3)
    same = j + sf
    return np.array([
        same[1,0,1,0] - sf[1,0,1,0] + sf[1,1,0,0],
        same[2,1,2,1] - sf[2,1,2,1] + sf[2,2,1,1],
        j[2,1,1,0] + sf[2,1,1,0],
        same[1,0,2,0] - j[1,0,2,0] - sf[1,0,2,0],
        same[2,1,2,0] - j[2,1,2,0] - sf[2,1,2,0],
        sf[2,0,2,0] - same[2,0,2,0] + j[2,0,2,0],
    ])


def test_h3_doublet_six_constraints_and_zeet():
    r = gw.rogw(_reference(3), frequency="poles", starting_point="semicanonical")
    model = _model(r)
    v = np.einsum("xpq,xrs->pqrs", r.factors, r.factors)
    w = np.einsum("xpq,xy,yrs->pqrs", r.factors, r.screened, r.factors)
    u = np.asarray(model.interaction(*np.ogrid[:3, :3, :3, :3]))
    # The sign of OV-CO depends on independent phases of the closed and virtual orbitals.
    np.testing.assert_allclose(abs(_residuals(v, w)), [.01483909, .00835205, .00788783, 0, 0, 0],
                               rtol=0., atol=1e-8)
    np.testing.assert_allclose(_residuals(u, u), 0., atol=1e-12)
    np.testing.assert_allclose(2 * model.fz, -w[:, 1, 1, :], atol=1e-12)
    np.testing.assert_allclose(_dense(model, 1), _dense(model, 1, -1), atol=1e-12)


@pytest.fixture(scope="module")
def h4():
    return _reference(4)


@pytest.mark.parametrize("start,gap,weight", [
    ("scalar", .021372731, .9970350106980664),
    ("semicanonical", .022311253, .999322493596194),
])
def test_h4_full_frequency_and_spin_completeness(h4, start, gap, weight):
    r = gw.rogw(h4, starting_point=start, frequency="poles")
    x = bse.xbse(r)
    assert x.reference_valid and int(x.reference_root) == 0
    np.testing.assert_allclose(x.reference_weight, weight, atol=1e-9, rtol=0)
    np.testing.assert_allclose(-x.sectors[0].e[0], gap, atol=1e-9, rtol=0)
    from_s0 = x.relative_energies(spin2=0)
    np.testing.assert_allclose(from_s0[0][0], 0., atol=1e-12)
    np.testing.assert_allclose(from_s0[2][0], gap, atol=1e-9, rtol=0)
    np.testing.assert_allclose(from_s0[2] - from_s0[2][0], x.relative_energies(2)[2],
                               atol=1e-12, rtol=0)
    assert {k: len(v.e) for k, v in x.sectors.items()} == {0: 8, 2: 7, 4: 1}
    model = _model(r)
    for spin2, sector in x.sectors.items():
        assert np.all(sector.roots.converged)
        for ms2 in range(-spin2, spin2+1, 2):
            eigs = np.linalg.eigvalsh(_dense(model, spin2, ms2))
            np.testing.assert_allclose(eigs, sector.roots.values, atol=1e-11, rtol=0)


def test_h4_hf_limit_and_matrix_free_davidson(h4):
    h = h4.mo_coeff.T @ h4._scf_inputs.hcore @ h4.mo_coeff
    for start in ("scalar", "semicanonical"):
        r = gw.rogw(h4, starting_point=start, method="hf")
        np.testing.assert_allclose(_model(r).h_eff, h, rtol=0, atol=1e-10)
    x = bse.xbse(r)
    np.testing.assert_allclose(-x.sectors[0].e[0], .024838714, atol=1e-9, rtol=0)
    davidson = bse.xbse(r, solver="davidson", nroots=2, block_size=2)
    for spin2, sector in davidson.sectors.items():
        np.testing.assert_allclose(sector.e, x.sectors[spin2].e[:2], atol=1e-9, rtol=0)


def test_h4_spin_blocks_against_xtddft_hf(h4):
    # XTDDFT 820d22f, PySCF ROHF, dense XTDA(0), XSF_TDA_down(2, SA=3)
    # and SF_TDA_up(2). Compare before the X-BSE reference shift. See XBSE.md.
    model = _model(gw.rogw(h4, method="hf"))
    np.testing.assert_allclose(np.linalg.eigvalsh(_dense(model, 0)), [
        -.024841232289, .096034101360, .344951369468, .555597066638,
        .588239791063, .776636146801, .805787756790, 1.198730525193,
    ], atol=2e-9, rtol=0.)
    np.testing.assert_allclose(_dense(model, 4), [[.562098541993]], atol=2e-9, rtol=0.)

    # Only for this comparison, undo the finite-S factor on CO/OV ↔ CV(1).
    op, basis = bse.build_xbse_operator(model, 2)
    channels = np.array([label for label, _, _ in basis.labels])
    keep = channels != "ref"
    matrix = np.asarray(op.apply(jnp.eye(basis.size)))[np.ix_(keep, keep)]
    kinds = channels[keep]
    mask = np.isin(kinds, ("co", "ov"))[:, None] & (kinds == "cv1")
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix)[0], .344434264982, atol=2e-9, rtol=0.)
    xtda = np.where(mask | mask.T, matrix / np.sqrt(2.), matrix)
    np.testing.assert_allclose(np.linalg.eigvalsh(xtda), [
        .397317715932, .448525300187, .591521881750,
        .634748739488, .905884127675, .976007575575,
    ], atol=2e-9, rtol=0.)


def test_scalar_h4_restoring_interblock_couplings_changes_the_reference(h4):
    r = gw.rogw(h4, frequency="poles")
    naive = bse.build_xbse_model(r.qp_hamiltonian.mean(0), r.factors, r.screened,
                                 ncore=1, nopen=2)
    control = bse.xbse(naive)
    np.testing.assert_allclose(control.reference_weight, .9782933323716, atol=1e-8, rtol=0)
    np.testing.assert_allclose(-control.sectors[0].e[0], .021527839, atol=1e-9, rtol=0)


def test_memory_and_shape_checks():
    b = np.ones((1, 4, 4))
    model = bse.build_xbse_model(np.eye(4), b, np.eye(1), ncore=1, nopen=2)
    with pytest.raises(ValueError, match="memory"):
        bse.build_xbse_operator(model, 2, max_memory=1e-5)
    with pytest.raises(ValueError, match="symmetric"):
        bse.build_xbse_model(np.triu(np.ones((4, 4))), b, np.eye(1), ncore=1, nopen=2)
    with pytest.raises(ValueError, match="kernel"):
        bse.build_xbse_model(np.eye(4), b, np.eye(1), ncore=1, nopen=2, kernel="unknown")
    with pytest.raises(ValueError, match="nroots"):
        bse.xbse(model, nroots=0)


def test_h4_isolated_gap_jvp_vjp_and_finite_difference(h4):
    c = h4.mo_coeff
    h = c.T @ h4._scf_inputs.hcore @ c
    f = c.T @ jnp.stack([h4.scf_result.fock_matrix_alpha, h4.scf_result.fock_matrix_beta]) @ c
    b = gw.rogw(h4, method="hf").factors

    @jax.jit
    def gap(x):
        g = gw.ro_gw_from_integrals(f+x*h, h*(1+x), b*(1+x), ncore=1, nopen=2, frequency="poles")
        return -bse.xbse(g, nroots=1).sectors[0].e[0]

    dx = 1e-5
    fd = (gap(dx)-gap(-dx)) / (2*dx)
    _, jvp = jax.jvp(gap, (0.,), (1.,))
    vjp = jax.grad(gap)(0.)
    np.testing.assert_allclose(jvp, vjp, atol=1e-10, rtol=0)
    np.testing.assert_allclose(jvp, fd, atol=2e-8, rtol=0)
    derivative = jax.jit(jax.grad(gap))
    hvp = jax.jvp(derivative, (0.,), (1.,))[1]
    fd2 = (derivative(dx) - derivative(-dx)) / (2*dx)
    np.testing.assert_allclose(hvp, fd2, atol=2e-7, rtol=0)


def test_reference_is_not_necessarily_the_lowest_root():
    model = bse.build_xbse_model(np.diag([.5, -.5]), np.zeros((1, 2, 2)), np.eye(1),
                                  ncore=1, nopen=0)
    x = bse.xbse(model)
    assert int(x.reference_root) == 1
    np.testing.assert_allclose(x.sectors[0].e, [-1., 0.], atol=1e-12)
    np.testing.assert_allclose(x.relative_energies(0)[0], [0., 1.], atol=1e-12)
    np.testing.assert_allclose(x.relative_energies(0, 1)[0], [-1., 0.], atol=1e-12)
    with pytest.raises(ValueError, match="spin2"):
        x.relative_energies(1)
    with pytest.raises(ValueError, match="root"):
        x.relative_energies(0, -1)
    with pytest.raises(ArithmeticError, match="reference root"):
        bse.xbse(model, nroots=1)


def test_davidson_retains_reference_and_low_singlet_and_triplet_roots():
    rng = np.random.default_rng(516)
    n = 17
    b = rng.normal(size=(8, n, n)) * .012
    f = np.diag(np.r_[-.9, -.23, -.14, np.linspace(.05, 10., n-3)])
    f[0, 1] = f[1, 0] = .012
    model = bse.build_xbse_model(f, b + b.transpose(0, 2, 1), .7*np.eye(8),
                                  ncore=1, nopen=2)
    exact = bse.xbse(model, nroots=6)
    iterative = bse.xbse(model, nroots=6, solver="davidson", tol=1e-8)
    assert int(exact.reference_root) == int(iterative.reference_root)
    for spin in (0, 2):
        assert np.all(iterative.sectors[spin].roots.converged)
        np.testing.assert_allclose(iterative.relative_energies(0)[spin],
                                   exact.relative_energies(0)[spin], rtol=0., atol=1.e-8)


def test_spin_blocks_and_subspace_covariance():
    rng = np.random.default_rng(611)
    f = rng.normal(size=(6, 6))
    f = f + f.T
    b = rng.normal(size=(4, 6, 6))
    b = b + b.transpose(0, 2, 1)
    metric = np.diag([.3, .5, .7, .9])
    rotation = np.kron(np.eye(3), [[.8, -.6], [.6, .8]])
    kwargs = dict(ncore=2, nopen=2)
    selected = bse.build_xbse_model(f, b, metric, **kwargs)
    screened = bse.build_xbse_model(f, b, metric, kernel="screened", **kwargs)
    rotated = bse.build_xbse_model(rotation.T @ f @ rotation, rotation.T @ b @ rotation,
                                   metric, **kwargs)
    u = np.asarray(selected.interaction(*np.ogrid[:6, :6, :6, :6]))
    h = selected.h_eff
    for spin2 in (0, 2, 4):
        matrix = _dense(selected, spin2)
        # Independent Slater-Condon projection of the complete selective U.
        _, basis = bse.build_xbse_operator(selected, spin2)
        dets = basis.determinants
        ranks = tuple((d ^ dets[0]).bit_count() // 2 for d in dets)
        space = UCISpace(6, (3+spin2//2, 3-spin2//2), max(ranks), ((), ()), dets, ranks)
        exact = hamiltonian_matrix((h, h), (u, u, u), space)
        c = basis.coefficients
        projected = c.T @ np.asarray(exact) @ c - float(selected.reference_energy) * np.eye(basis.size)
        np.testing.assert_allclose(matrix, projected, rtol=0., atol=1e-11)
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        np.testing.assert_allclose(np.linalg.eigvalsh(matrix),
                                   np.linalg.eigvalsh(_dense(rotated, spin2)), rtol=0, atol=1e-11)
        diff = matrix - _dense(screened, spin2)
        if spin2 == 2:
            cv0 = np.array([label == "cv0" for label, _, _ in basis.labels])
            assert np.max(abs(diff)) > 1e-3
            assert np.linalg.matrix_rank(diff, tol=1e-10) <= 2 * cv0.sum()
            diff = diff[~cv0][:, ~cv0]
        np.testing.assert_allclose(diff, 0., atol=1e-11)


def test_signed_factors_allow_indefinite_selective_interaction():
    # Restrict pair space to (CV, CC). V=[[1,.9],[.9,1]], W=.5 V.
    b = np.array([[[.9, 1.], [1., 0.]], [[np.sqrt(.19), 0.], [0., 0.]]])
    m = bse.build_xbse_model(np.eye(2), b, .5*np.eye(2), ncore=1, nopen=0)
    pq = ((0, 1), (0, 0))
    u = np.array([[m.interaction(*p, *q) for q in pq] for p in pq])
    np.testing.assert_allclose(np.linalg.det(u), -.31, atol=1e-12)
