"""Bare MO four-center matrix GW versus the exact factor model on H₂."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf.gw import matsubara, scgw_matsubara_restricted as solve
from gradscf.scf.autodiff import SCFDifferentiationConfig
from test_gw_scgw import _h2_inputs


@pytest.fixture(scope="module")
def hydrogen():
    inputs, _ = _h2_inputs()
    factors = inputs.pop("df_factors")
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", cart=True)
    direct = scf.RHF(mol).direct_scf().run()._scf_inputs.direct_basis
    inputs.update(tol=1.e-10, particle_tol=1.e-12, max_iter=120)
    return inputs, factors, direct


@pytest.fixture(scope="module", params=["uniform", "ir"])
def controls(request):
    if request.param == "uniform":
        return dict(nw=8, beta=5.)
    pytest.importorskip("sparse_ir")
    from gradscf.gw.sparse_ir import build_sparse_ir_grid

    return dict(grid=build_sparse_ir_grid(beta=5., wmax=8., eps=1.e-10))


def test_four_center_scgw_sources_and_number_equation(hydrogen, controls, monkeypatch):
    from gradscf.gw import scgw

    inputs, factors, direct = hydrogen
    ref = solve(**inputs, df_factors=factors, **controls)
    eri = jnp.einsum("Pij,Pkl->ijkl", factors, factors)
    i, j = np.tril_indices(2)
    pair = eri[i, j][:, i, j]

    def forbidden(*args, **kwargs):
        raise AssertionError("A conventional source must not use an auxiliary transform")

    monkeypatch.setattr(scgw, "_mo_factors", forbidden)
    for source in (dict(eri=eri), dict(eri_pair_matrix=pair),
                   dict(eri_pair_matrix=pair[np.tril_indices(3)]), dict(direct_basis=direct)):
        actual = solve(**inputs, **source, **controls, max_memory=64.)
        assert actual.converged and actual.fixed_point_residual < inputs["tol"]
        assert abs(actual.particle_number_error) < inputs["particle_tol"]
        for key in ("total_energy", "correlation_energy", "density_matrix", "chemical_potential",
                    "green_iw", "self_energy_iw", "fock_mo", "sigma_moment"):
            np.testing.assert_allclose(getattr(actual, key), getattr(ref, key), atol=2.e-10, rtol=0.)


def test_four_center_scgw_implicit_response(hydrogen, controls):
    inputs, factors, _ = hydrogen
    config = SCFDifferentiationConfig(tolerance=1.e-9, max_iter=40, restart=40)

    def observable(t, four):
        b = (1.+.15*t)*factors
        source = dict(eri=jnp.einsum("Pij,Pkl->ijkl", b, b)) if four else dict(df_factors=b)
        hcore = inputs["hcore_matrix"] + t*jnp.array([[.12, -.03], [-.03, -.09]])
        r = solve(**dict(inputs, hcore_matrix=hcore), **controls, **source, differentiation=config)
        return r.total_energy+.3*r.chemical_potential+.12*r.density_mo[0, 1]

    f = lambda t: observable(t, True)
    reference = lambda t: observable(t, False)
    value, grad = jax.jit(jax.value_and_grad(f))(0.)
    expected, tangent = jax.jit(lambda t: jax.jvp(reference, (t,), (1.,)))(0.)
    np.testing.assert_allclose(value, expected, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(grad, tangent, atol=1.e-8, rtol=1.e-7)
    forward = jax.jit(f)
    h = 1.e-4
    fd = (forward(h)-forward(-h))/(2*h)
    np.testing.assert_allclose(grad, fd, atol=2.e-7, rtol=1.e-6)


def test_dressed_bubble_and_reference_tail_without_factorization():
    # Only two independent vertices in a six-dimensional product space.
    # Inverting the bare V itself would fail on this input.
    rng = np.random.default_rng(771)
    b = jnp.asarray(rng.normal(size=(2, 3, 3))*.08)
    b = b+b.swapaxes(1, 2)
    i, j = np.tril_indices(3)
    v = b[:, i, j].T @ b[:, i, j]
    grid = matsubara.matsubara_grid(nw=7, beta=6.)
    f = jnp.array([[-.7, .08, -.01], [.08, -.04, .03], [-.01, .03, .62]])
    moment = .017*jnp.eye(3)
    sigma = moment/(1j*grid.fermion[:, None, None])
    green, _ = matsubara.dyson_green_and_density(f, sigma, .011, grid)
    a, c = [matsubara.gw_matsubara_step(green, f, .011, x, grid, moment) for x in (b, v)]
    for key in ("sigma_tau", "sigma_iw", "sigma_moment", "correlation_energy"):
        np.testing.assert_allclose(a[key], c[key], atol=2.e-12, rtol=0.)
    for key in ("screened_inu", "screened_tau"):
        expected = b[:, i, j].T @ a[key] @ b[:, i, j]
        np.testing.assert_allclose(c[key], expected, atol=2.e-12, rtol=0.)


def test_scgw_source_validation_and_early_workspace_check(hydrogen):
    inputs, factors, _ = hydrogen
    eri = jnp.einsum("Pij,Pkl->ijkl", factors, factors)
    with pytest.raises(ValueError, match="exactly one"):
        solve(**inputs)
    with pytest.raises(ValueError, match="exactly one"):
        solve(**inputs, eri=eri, df_factors=factors)
    with pytest.raises(ValueError, match="max_memory"):
        solve(**inputs, eri=eri, max_memory=.1)


def test_facade_matches_moving_four_center_energy_and_gradient(monkeypatch):
    from gradscf import gw
    from gradscf_tools.gw_response import MolecularGW
    from gradscf_tools import _gw_geometry

    mol = gto.M(atom="H 0 0 0;H 0 0 .74", unit="Angstrom", basis="sto-3g", cart=True)
    mf = scf.RHF(mol, conv_tol=1.e-12).direct_scf().run()
    settings = dict(method="scgw", beta=5., nw=8, max_cycle=120, conv_tol=1.e-10)
    def forbidden(*args, **kwargs):
        raise AssertionError("scGW conventional screening cannot use AO-pair factors")
    monkeypatch.setattr(_gw_geometry, "eri_pair_matrix_to_df_factors_traceable", forbidden)
    monkeypatch.setattr(gw.GW, "_df_factors", forbidden)
    ref = gw.GW(mf, **settings).conventional().run()
    model = MolecularGW(mf, **settings)
    r = model.coordinates
    direction = jnp.zeros_like(r).at[1, 2].set(1.)
    energy = lambda x: model(x).total_energy
    fn = jax.jit(energy)
    value, grad = jax.jit(jax.value_and_grad(energy))(r)
    assert ref.converged and ref.result.mo_energy is None
    np.testing.assert_allclose(value, ref.result.total_energy, atol=1.e-9, rtol=0.)
    step = 1.e-4
    fd = (fn(r+step*direction)-fn(r-step*direction))/(2*step)
    np.testing.assert_allclose(jnp.vdot(grad, direction), fd, atol=1.e-7, rtol=1.e-6)
