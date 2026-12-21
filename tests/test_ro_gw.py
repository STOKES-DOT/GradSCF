"""RO-GW consistency on real FP64 common orbitals and spin-resolved CD poles."""

from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, dft, gto, gw, scf
from gradscf.integrals.molecular.density_fitting import unpack_factors


def _molecule():
    return gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", unit="Bohr", basis="sto-3g", spin=1)


def _check_neutral_doublet(result):
    neutral = bse.xbse(result)
    assert set(neutral.sectors) == {1, 3}
    assert neutral.reference_valid
    for sector in neutral.sectors.values():
        assert np.all(sector.roots.converged) and np.all(np.isfinite(sector.e))


@pytest.fixture(scope="module")
def rohf():
    return scf.ROHF(_molecule(), grids_level=0).run()


def _assert_spin_response(result, hcore):
    # Independent common-MO HF and direct-RPA contractions on H3. Each spin
    # contributes only its own excitations to the shared charge response.
    b, u = np.asarray(result.factors), np.asarray(result.rotations)
    eri = np.einsum("Qpq,Qrs->pqrs", b, b)
    densities = [np.diag(np.arange(3) < no) for no in (2, 1)]
    f = hcore + np.einsum("pqrs,rs->pq", eri, np.sum(densities, axis=0))
    dielectric = np.eye(len(b))
    for s, no in enumerate((2, 1)):
        np.testing.assert_allclose(u[s] @ densities[s] @ u[s].T, densities[s], atol=1e-12)
        exchange = np.einsum("prqs,rs->pq", eri, densities[s])
        base = np.diag(u[s].T @ (f - exchange) @ u[s])
        np.testing.assert_allclose(result.qp_energy[s] - result.gw.sigma_qp[s].real,
                                   base, atol=1e-6, rtol=0.)
        energies = result.gw.screening_energy[s]
        for i in range(no):
            for a in range(no, 3):
                vertex = u[s, :, i] @ b @ u[s, :, a]
                dielectric += 2 * np.outer(vertex, vertex) / float(energies[a] - energies[i])
    np.testing.assert_allclose(result.screened @ dielectric, np.eye(len(b)), atol=5e-12, rtol=0.)


@pytest.mark.parametrize("start", ["semicanonical", "scalar"])
def test_rohf_poles_hf_limit_and_cd_baseline(rohf, start):
    c = rohf.mo_coeff
    h = c.T @ rohf._scf_inputs.hcore @ c
    result = gw.rogw(rohf, starting_point=start, nw=24)
    assert result.converged and (result.ncore, result.nopen) == (1, 1)
    _assert_spin_response(result, h)
    hf = gw.rogw(rohf, starting_point=start, method="hf")
    np.testing.assert_allclose(hf.response_f0, result.f0, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(hf.screened, np.eye(len(hf.factors)), atol=0.)
    u = np.asarray(result.rotations)
    hqp = (u * np.asarray(result.qp_energy)[:, None, :]) @ u.swapaxes(1, 2)
    np.testing.assert_allclose(result.qp_hamiltonian, hqp, atol=1e-12)
    correction = result.response_f0 - np.mean(hqp, axis=0)
    if start == "scalar":
        np.testing.assert_array_equal(result.e0[0], result.e0[1])
        f0 = np.asarray(result.f0)
        np.testing.assert_allclose(correction, f0 - np.diag(np.diag(f0)), atol=1e-11)
        assert np.linalg.norm(correction) > 1e-4
    else:
        np.testing.assert_allclose(correction, 0., atol=1e-8)
        np.testing.assert_allclose(hf.delta, 0., atol=1e-10)


@pytest.mark.skipif(find_spec("jax_xc") is None, reason="requires conventional PBE")
def test_roks_uses_hf_dyson_baseline():
    mf = dft.ROKS(_molecule(), xc="pbe", grids_level=0).run()
    h = mf.mo_coeff.T @ mf._scf_inputs.hcore @ mf.mo_coeff
    for start in ("scalar", "semicanonical"):
        result = gw.rogw(mf, starting_point=start, nw=24)
        _assert_spin_response(result, h)
        _check_neutral_doublet(result)
        assert np.max(abs(result.qp_energy - result.gw.sigma_qp.real - result.e0)) > 1e-2


def test_inherited_ri_and_direct_with_independent_auxiliary():
    mf = scf.ROHF(_molecule(), grids_level=0, integral_storage="packed").density_fit("weigend").run()
    fitted = gw.rogw(mf, nw=16)
    _check_neutral_doublet(fitted)
    explicit = gw.rogw(mf, nw=16, auxbasis="weigend")
    np.testing.assert_allclose(fitted.qp_energy, explicit.qp_energy, atol=1e-9, rtol=0.)
    direct = scf.ROHF(_molecule(), grids_level=0).direct_scf().run()
    with pytest.raises(ValueError, match="auxbasis"):
        gw.rogw(direct)
    result = gw.rogw(direct, nw=16, auxbasis="weigend")
    assert result.converged
    direct.mo_coeff = -direct.mo_coeff
    with pytest.raises(RuntimeError, match="changed"):
        gw.rogw(direct, auxbasis="weigend")


@pytest.mark.parametrize("method", ["evgw0", "evgw"])
@pytest.mark.parametrize("frequency", ["cd", "poles"])
def test_ev_spectra_and_static_base(rohf, method, frequency):
    result = gw.rogw(rohf, method=method, nw=24, frequency=frequency)
    assert result.frequency == frequency
    _check_neutral_doublet(result)
    expected = result.e0 if method == "evgw0" else result.qp_energy
    np.testing.assert_allclose(result.gw.screening_energy, expected, atol=1e-10, rtol=0.)
    _assert_spin_response(result, rohf.mo_coeff.T @ rohf._scf_inputs.hcore @ rohf.mo_coeff)


def _toy():
    h = jnp.array([[-1., .04, 0.], [.04, -.2, .02], [0., .02, .6]])
    b = unpack_factors(jnp.array([[.21, .04, .09, .03, .07, .18],
                                  [.11, -.02, .13, .01, .02, .15]]), 3)
    shift = jnp.diag(jnp.array([.01, .02, .03]))
    return jnp.stack([h - shift, h + shift]), h, b, shift


def test_common_frame_cd_jvp_vjp():
    f, h, b, shift = _toy()

    def objective(x):
        r = gw.ro_gw_from_integrals(f + x * shift, h + x * shift, b * (1. + x * .1),
                                     ncore=1, nopen=1, starting_point="semicanonical", nw=16)
        return jnp.sum(r.response_f0) + jnp.sum(r.screened)

    x, step = jnp.array(.37), 1.e-4
    fd = (objective(x + step) - objective(x - step)) / (2 * step)
    tangent = jax.jvp(objective, (x,), (jnp.ones_like(x),))[1]
    np.testing.assert_allclose([tangent, jax.grad(objective)(x)], fd, rtol=0., atol=5e-8)


def test_ro_gw_rejects_bad_inputs_and_missing_qp_lanes(monkeypatch):
    f, h, b, _ = _toy()
    with pytest.raises(ValueError, match="symmetric"):
        gw.ro_gw_from_integrals(f, h, b.at[0, 1, 0].add(1.), ncore=1, nopen=1)
    with pytest.raises(ValueError, match="max_aux"):
        gw.ro_gw_from_integrals(f, h, b, ncore=1, nopen=1, max_aux=1)
    with pytest.raises(ValueError, match="memory"):
        gw.ro_gw_from_integrals(f, h, b, ncore=1, nopen=1, max_memory=1e-4)
    with pytest.raises(ValueError, match="nbranches"):
        gw.ro_gw_from_integrals(f, h, b, ncore=1, nopen=1, method="evgw", frequency="poles", nbranches=2)
    with pytest.raises(TypeError, match="orbs"):
        gw.ro_gw_from_integrals(f, h, b, ncore=1, nopen=1, orbs=[0])

    def incomplete(mo_energy, mo_coeff, **kwargs):
        energy = jnp.stack(mo_energy)
        full = jnp.ones_like(energy, dtype=bool)
        return gw.GWResult(energy, jnp.stack(mo_coeff), converged=True,
                           screening_energy=energy, converged_mask=full,
                           qp_computed_mask=full.at[1, -1].set(False))

    monkeypatch.setattr(gw.ro, "g0w0_cd_unrestricted", incomplete)
    with pytest.raises(ArithmeticError, match="converged QP roots"):
        gw.ro_gw_from_integrals(f, h, b, ncore=1, nopen=1)


def test_scalar_cd_window_preserves_internal_spectra_and_projects_response():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", unit="Bohr", basis="6-31g", spin=1)
    mf = scf.ROHF(mol, grids_level=0).density_fit("weigend").run()
    window = gw.rogw(mf, nvir=2, nw=16)
    full = gw.rogw(mf, nw=16)
    p = window.response_basis
    assert p.shape == (6, 4)
    np.testing.assert_allclose(window.hcore, p.T @ full.hcore @ p, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(window.gw.qp_computed_mask, [[True] * 4 + [False] * 2] * 2)
    np.testing.assert_allclose(window.qp_energy, full.qp_energy[:, :4], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(window.gw.screening_energy, full.e0, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(window.screened, full.screened, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(window.factors, p.T @ full.factors @ p, atol=1e-12)
    np.testing.assert_allclose(window.response_f0, p.T @ full.response_f0 @ p, atol=1e-8)
    _check_neutral_doublet(window)


def test_scalar_window_rejects_split_clusters_and_unsupported_frames():
    h = jnp.diag(jnp.array([-1., -.4, .1, .1]))
    args = (jnp.stack((h, h)), h, jnp.ones((1, 4, 4)))
    for option in (dict(starting_point="semicanonical"), dict(method="evgw"), dict(frequency="poles")):
        with pytest.raises(ValueError, match="scalar G0W0"):
            gw.ro_gw_from_integrals(*args, ncore=1, nopen=1, nvir=1, **option)
    with pytest.raises(ValueError, match="cluster"):
        gw.ro_gw_from_integrals(*args, ncore=1, nopen=1, nvir=1)
    for invalid in (0, 3, 1.5, True):
        with pytest.raises(ValueError, match="nvir"):
            gw.ro_gw_from_integrals(*args, ncore=1, nopen=1, nvir=invalid)
