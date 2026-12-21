"""Small-system four-center common-orbital GW and static X-BSE."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gw, gto, scf
from gradscf_tools.gw_response import MolecularROGW
from test_ro_gw import _molecule


def _model():
    rng = np.random.default_rng(423)
    b = jnp.asarray(rng.normal(size=(7, 4, 4))*.04)
    b += b.swapaxes(-1, -2)
    h = jnp.diag(jnp.array([-1.1, -.45, .17, .61]))
    spin = jnp.stack((h-.4*b[0], h+.4*b[1]))
    return spin, h, b, jnp.einsum("Qpq,Qrs->pqrs", b, b)


def _check_screened(expected, actual):
    assert actual.converged and actual.screened is None and actual.factors is None
    b = expected.factors
    v = jnp.einsum("Qpq,Qrs->pqrs", b, b)
    w = jnp.einsum("Qpq,QR,Rrs->pqrs", b, expected.screened, b)
    np.testing.assert_allclose(actual.mo_eri, v, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(actual.screened_eri, w, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(actual.qp_energy, expected.qp_energy, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(actual.response_f0, expected.response_f0, atol=2.e-9, rtol=0.)


@pytest.mark.parametrize("method,start,nopen,nvir", [
    ("g0w0", "scalar", 1, 1), ("g0w0", "semicanonical", 2, None),
    ("evgw0", "scalar", 2, None), ("evgw", "semicanonical", 1, None),
    ("hf", "scalar", 2, None)])
def test_conventional_ro_gw_screening_and_spin_sectors(method, start, nopen, nvir):
    spin, h, b, eri = _model()
    opts = dict(ncore=1, nopen=nopen, method=method, nw=12,
                starting_point=start, nvir=nvir)
    ref = gw.ro_gw_from_integrals(spin, h, b, **opts)
    if method == "g0w0":
        opts["qp_tol"] = 1.e-10
    if method != "hf":
        opts["retarded_config"] = gw.RetardedBatch(3)
    out = gw.ro_gw_from_integrals(spin, h, eri=eri, **opts)
    _check_screened(ref, out)
    if nvir is not None:
        assert out.gw.screening_energy.shape == (2, 4)
        np.testing.assert_array_equal(out.gw.qp_computed_mask, [[True]*3+[False]]*2)
    for kernel in ("selective", "screened"):
        original = bse.xbse(ref, kernel=kernel)
        actual = bse.xbse(out, kernel=kernel)
        assert actual.reference_valid and actual.sectors.keys() == original.sectors.keys()
        for spin2, sector in original.sectors.items():
            np.testing.assert_allclose(actual.sectors[spin2].e, sector.e,
                                       atol=3.e-9, rtol=0.)
        common = dict(ncore=1, nopen=nopen, kernel=kernel)
        a = bse.build_xbse_model(ref.response_f0, ref.factors, ref.screened, **common)
        d = bse.build_xbse_model(out.response_f0, mo_eri=out.mo_eri,
                                 screened_eri=out.screened_eri, **common)
        np.testing.assert_allclose(d.h_eff, a.h_eff, atol=3.e-9, rtol=0.)
        np.testing.assert_allclose(d.fz, a.fz, atol=1.e-10, rtol=0.)
        indices = np.indices(d.mo_eri.shape)
        np.testing.assert_allclose(d.interaction(*indices), a.interaction(*indices),
                                   atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("charge", [1, -1])
def test_empty_or_full_spin_channel_preserves_charge_screening(charge):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", unit="Bohr",
                spin=1, charge=charge)
    mf = scf.ROHF(mol, grids_level=0).run()
    out = gw.rogw(mf, nw=16, conventional=True)
    ref = gw.rogw(mf, nw=16)
    _check_screened(ref, out)
    assert np.linalg.norm(out.screened_eri-out.mo_eri) > 1.e-8
    if charge == 1:
        exact = bse.xbse(out, one_electron="exact")
        levels = jnp.linalg.eigvalsh(out.hcore)
        np.testing.assert_allclose(exact.sectors[1].e, levels-levels[0], atol=1.e-9, rtol=0.)


@pytest.mark.parametrize("method,frequency", [("g0w0", "cd"), ("evgw", "poles"), ("evgw0", "poles")])
def test_direct_rofock_to_xbse_without_pair_decomposition(monkeypatch, method, frequency):
    from gradscf.gw import ro
    from gradscf_tools import _gw_geometry

    mf = scf.ROHF(_molecule(), grids_level=0).direct_scf().run()
    def forbidden(*args, **kwargs):
        raise AssertionError("Conventional RO-GW must not generate AO-pair factors")
    for module in (ro, _gw_geometry):
        monkeypatch.setattr(module, "eri_pair_matrix_to_df_factors_traceable", forbidden)
    monkeypatch.setattr(type(mf._scf_inputs.direct_basis), "response_eri_pair_matrix", forbidden)
    options = dict(conventional=True, nw=16, max_aux=1, method=method, frequency=frequency)
    ref = bse.xbse(gw.rogw(mf, **options))
    model = MolecularROGW(mf, **options)
    direction = jnp.zeros_like(model.coordinates).at[1, 2].set(1.)
    def energy(t):
        return bse.xbse(model(model.coordinates + t*direction)).sectors[3].e[0]
    f = jax.jit(energy)
    np.testing.assert_allclose(f(0.), ref.sectors[3].e[0], atol=1.e-8, rtol=0.)
    h = 1.e-4
    derivative = jax.jit(jax.grad(energy))(0.)
    np.testing.assert_allclose(derivative, (f(h)-f(-h))/(2*h), atol=2.e-6, rtol=2.e-5)


def test_invalid_sources_and_memory():
    spin, h, b, eri = _model()
    opts = dict(ncore=1, nopen=1, eri=eri)
    with pytest.raises(ValueError, match="one"):
        gw.ro_gw_from_integrals(spin, h, b, **opts)
    with pytest.raises(ValueError, match="memory"):
        gw.ro_gw_from_integrals(spin, h, max_memory=.00001, **opts)
    with pytest.raises(ValueError, match="poles"):
        gw.ro_gw_from_integrals(spin, h, frequency="poles", **opts)
    with pytest.raises(ValueError, match="symmetric"):
        gw.ro_gw_from_integrals(spin, h, **dict(opts, eri=eri.at[1, 0, 1, 0].add(.02)))
