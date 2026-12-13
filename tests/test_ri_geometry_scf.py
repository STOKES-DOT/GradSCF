"""Full-rank auxiliary RI response for H2 in Bohr and Hartree."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf.scf.inputs import build_rks_integral_inputs


def _inputs(coords, *, auxiliary="weigend", policy="analytic"):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="6-31g", cart=False)
    config = scf.RKSConfig(xc_spec="hf", jk_backend="df", auxbasis=auxiliary)
    return build_rks_integral_inputs(
        atom=replace(mol.to_spec(), coords_bohr=coords), basis=mol.basis,
        config=config, cart=False, include_dipole_integrals=False,
        libcint_geometry_grad_policy=policy)


def test_implicit_ri_rhf_geometry_matches_reconverged_energy_differences():
    from gradscf.model.nnao.training.objective import _df_rhf_solver

    solve, _ = _df_rhf_solver(2, 1e-10, 0.)
    coords = jnp.array([[0., 0., 0.], [0., 0., 1.4]])
    direction = jnp.zeros_like(coords).at[1, 2].set(1.)

    def energy(r):
        x = _inputs(r)
        assert x.eri is None and x.eri_pair_matrix is None
        return solve((x.overlap, x.hcore, x.df_factors), x.nuclear_repulsion)[0]

    def reference(delta):
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {1.4 + delta}", unit="Bohr", basis="6-31g", cart=False)
        mf = scf.RHF(mol, init_guess="hcore", conv_tol=1e-12, conv_tol_density=1e-10,
                     conv_tol_grad=1e-9).density_fit("weigend").run()
        assert mf.converged
        return mf.e_tot

    (value, grad), (_, hvp) = jax.jit(lambda r: jax.jvp(
        jax.value_and_grad(energy), (r,), (direction,)))(coords)
    step = 1e-3
    m2, m1, zero, p1, p2 = (reference(i*step) for i in (-2, -1, 0, 1, 2))
    slope = (8*(p1-m1)-(p2-m2))/(12*step)
    curvature = (16*(p1+m1)-30*zero-(p2+m2))/(12*step**2)
    stretch = jnp.array([[0., 0., -1.], [0., 0., 1.]])
    np.testing.assert_allclose(value, zero, atol=2e-10, rtol=0.)
    np.testing.assert_allclose(grad, slope*stretch, atol=3e-8, rtol=0.)
    np.testing.assert_allclose(hvp, curvature*stretch, atol=3e-7, rtol=0.)


def test_ri_assembly_respects_disabled_geometry_and_dependent_metric():
    coords = jnp.array([[0., 0., 0.], [0., 0., 1.4]])
    with pytest.raises(NotImplementedError, match="geometry_grad_policy"):
        jax.jit(lambda r: _inputs(r, policy="error").df_factors)(coords)

    # Eager fits retain their reduced rank. A traced full-rank response
    # must never return finite factors for this singular metric.
    auxiliary = {"H": [[0, [1., 1.]]] * 3}
    factors = _inputs(coords, auxiliary=auxiliary).df_factors
    assert factors.shape == (2, 4, 4) and np.isfinite(factors).all()
    traced = jax.jit(lambda r: _inputs(r, auxiliary=auxiliary).df_factors)(coords)
    assert not np.isfinite(traced).all()
