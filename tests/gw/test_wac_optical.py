"""Relaxed RI GW to full singlet BSE with CD-WAC on H2, CPU FP64."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf import bse, gto, gw, scf
from gradscf_tools.gw_response import MolecularGW


def test_ri_cdwac_optical_geometry_response():
    # Four MOs exercise nonzero virtual transfers as well as own-pole terms.
    mol = gto.M(atom="H 0 0 -.7; H 0 0 .7", basis="6-31g", unit="Bohr")
    mf = scf.RHF(mol, conv_tol=1.e-12, conv_tol_grad=1.e-10).run()
    settings = dict(nw=16, eta=1.e-3, auxbasis="weigend", qp_tol=1.e-10)
    fit = MolecularGW(mf, wac=gw.WAC(n_imag=6, n_real=6, refine=2), **settings)
    cd = MolecularGW(mf, **settings)
    config = bse.BSEConfig(nroots=1, tda=False, solver="dense", conv_tol=1.e-10)
    direction = jnp.array([[0., 0., -.5], [0., 0., .5]])

    def observables(model, x):
        qp, states, op, space = model.optical(x, config=config)
        f = bse.oscillator_strengths(states, op, space)
        y = jnp.stack((states.excitation_energies[0], f[0]))
        return jnp.where(qp.converged & states.response_valid[0], y, jnp.nan)

    def loss(x):
        return observables(fit, x)

    r = fit.coordinates
    cd_values = jax.jit(lambda x: observables(cd, x))
    primal, tangent = jax.jit(lambda x: jax.jvp(loss, (x,), (direction,)))(r)
    assert jnp.all(primal > 0.) and jnp.all(jnp.isfinite(tangent))
    np.testing.assert_allclose(primal, cd_values(r), atol=1.e-8, rtol=0.)
    # Rebuild the unconstrained CD reference at each displaced geometry.
    h = 1.e-4
    fd = (cd_values(r+h*direction)-cd_values(r-h*direction))/(2*h)
    np.testing.assert_allclose(tangent, fd, rtol=3.e-5, atol=2.e-6)
    weights = jnp.array([.7, -.2])
    gradient = jax.jit(jax.grad(lambda x: weights @ loss(x)))(r)
    np.testing.assert_allclose(jnp.sum(gradient*direction), weights @ tangent,
                               rtol=2.e-7, atol=2.e-8)
    np.testing.assert_allclose(gradient.sum(axis=0), 0., rtol=0., atol=2.e-8)
