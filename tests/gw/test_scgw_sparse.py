"""Sparse-IR molecular scGW against the full Matsubara reference and finite differences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import scgw_matsubara_restricted
from gradscf.scf.autodiff import SCFDifferentiationConfig


@pytest.fixture(scope="module")
def grid():
    pytest.importorskip("sparse_ir")
    from gradscf.gw.sparse_ir import build_sparse_ir_grid

    return build_sparse_ir_grid(beta=10., wmax=8., eps=1e-10,
                                auxiliary_block=1, orbital_block=1)


def _physical():
    return dict(
        mo_energy=jnp.array([-.6, .65]), mo_coeff=jnp.eye(2), nocc=1,
        hcore_matrix=jnp.array([[-.55, .04], [.04, .6]]),
        df_factors=jnp.array([[[.15, .07], [.07, .10]], [[-.08, .12], [.12, .13]]]),
        tol=1e-10, particle_tol=1e-12, max_iter=100,
    )


def test_sparse_ir_matches_refined_matsubara_and_avoids_reference_modes(grid, monkeypatch):
    from gradscf.gw import matsubara

    args = _physical()
    baseline = scgw_matsubara_restricted(**args, nw=48, beta=10.)

    def unexpected(*args, **kwargs):
        raise AssertionError("The sparse-IR branch constructed the reference RPA modes")

    monkeypatch.setattr(matsubara, "_reference_screening", unexpected)
    sparse = scgw_matsubara_restricted(**args, grid=grid)
    assert sparse.converged
    assert sparse.grid is grid
    assert sparse.fixed_point_residual < args["tol"]
    assert abs(sparse.particle_number_error) < args["particle_tol"]
    assert sparse.green_iw.shape == (2 * grid.nw, 2, 2)
    np.testing.assert_allclose(sparse.green_iw[:grid.nw], sparse.green_iw[grid.nw:][::-1].conj(),
                               atol=2e-13, rtol=0)
    np.testing.assert_allclose(sparse.density_mo, baseline.density_mo, atol=2e-6, rtol=0)
    np.testing.assert_allclose(sparse.total_energy, baseline.total_energy, atol=2e-6, rtol=0)
    np.testing.assert_allclose(sparse.correlation_energy, baseline.correlation_energy,
                               atol=2e-6, rtol=0)


def test_sparse_ir_includes_charge_and_vertex_response(grid):
    args = _physical()
    direction = jnp.array([[.12, -.04], [-.04, -.08]])
    weight = jnp.array([.7, -.3, .2])
    response = SCFDifferentiationConfig(tolerance=1e-10, max_iter=40)

    def evaluate(scale, differentiation):
        params = dict(args, hcore_matrix=args["hcore_matrix"] + scale * direction,
                      df_factors=(1 + .15 * scale) * args["df_factors"])
        result = scgw_matsubara_restricted(**params, grid=grid, differentiation=differentiation)
        return jnp.array([result.total_energy, result.chemical_potential, result.density_mo[0, 1]])

    implicit = lambda scale: evaluate(scale, response)
    _, tangent = jax.jit(lambda scale: jax.jvp(implicit, (scale,), (jnp.ones_like(scale),)))(0.)
    reverse = jax.jit(jax.grad(lambda scale: jnp.dot(weight, implicit(scale))))(0.)
    step = 2e-4
    difference = (evaluate(step, None) - evaluate(-step, None)) / (2 * step)
    np.testing.assert_allclose(tangent, difference, atol=4e-7, rtol=2e-5)
    np.testing.assert_allclose(reverse, weight @ tangent, atol=2e-8, rtol=1e-7)


def test_sparse_ir_rejects_conflicting_beta(grid):
    with pytest.raises(ValueError, match="beta"):
        scgw_matsubara_restricted(**_physical(), grid=grid, beta=11.)


def test_sparse_ir_checks_forward_memory_budget(grid):
    with pytest.raises(ValueError, match="working-memory budget|workspace exceeds max_memory"):
        scgw_matsubara_restricted(**_physical(), grid=grid, max_memory=.001)


def test_sparse_ir_facade_uses_packed_ri(grid):
    from gradscf import gto, scf
    from gradscf.gw import GW

    mol = gto.M(atom="H 0 0 0; H 0 0 .7414", basis="sto-3g")
    reference = scf.RHF(mol).run()
    controls = dict(method="scgw", scgw_grid=grid, max_cycle=100, conv_tol=1e-9)
    dense = GW(reference, **controls).density_fit("weigend").run()
    packed = GW(reference, **controls).density_fit("weigend", packed=True).run()
    assert packed.converged and dense.converged
    assert packed.result.grid is grid
    np.testing.assert_allclose(packed.result.total_energy, dense.result.total_energy,
                               atol=2e-9, rtol=0)


def test_sparse_ir_resolves_cold_pbe_hydrogen_with_default_cutoff():
    pytest.importorskip("sparse_ir")
    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft, gto
    from gradscf.gw import build_sparse_ir_grid

    mol = gto.M(atom="H 0 0 0; H 0 0 .7414", basis="def2-tzvp", verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
    mf.xc = "pbe"
    mf.grids.level = 3
    mf.conv_tol = 1e-10
    with pyscf.lib.with_omp_threads(1):
        mf.kernel()
        factors = np.concatenate([pyscf.lib.unpack_tril(block) for block in mf.with_df.loop()])
    assert mf.converged
    grid = build_sparse_ir_grid(beta=80., wmax=14.)
    result = scgw_matsubara_restricted(
        mo_energy=mf.mo_energy, mo_coeff=mf.mo_coeff, nocc=1, df_factors=factors,
        hcore_matrix=mf.get_hcore(), grid=grid, max_iter=100,
    )
    assert result.converged
    assert abs(result.particle_number_error) < 1e-9
    # Refined PBE-start uniform Matsubara result at beta=80, nw=768.
    np.testing.assert_allclose(result.electronic_energy, -1.8925541635, atol=1e-4, rtol=0)


def test_sparse_ir_charges_caller_owned_memory(grid):
    with pytest.raises(ValueError, match="working-memory budget"):
        scgw_matsubara_restricted(**_physical(), grid=grid, max_memory=1.,
                                   reserved_bytes=800_000)
