"""Moving high-spin H3 doublet reference, energies in Ha and coordinates in Bohr."""
from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, dft, gw, scf
from gradscf_tools._ro_gw_response import MolecularROGW
from gradscf_tools.molecular_response import MolecularEnergy
from test_ro_gw import _molecule


@pytest.fixture(scope="module", params=["hf", "pbe"])
def reference(request):
    if request.param == "pbe" and find_spec("jax_xc") is None:
        pytest.skip("PBE ROKS requires jax_xc")
    mf = (scf.ROHF(_molecule(), grids_level=0) if request.param == "hf" else
          dft.ROKS(_molecule(), xc="pbe", grids_level=0))
    return mf.run()


@pytest.mark.parametrize("start", ["scalar", "semicanonical"])
def test_moving_ro_poles_and_neutral_response(reference, start):
    options = dict(nw=16, eta=.001, starting_point=start)
    model = MolecularROGW(reference, **options)
    r = model.coordinates
    direction = jnp.zeros_like(r).at[2, 0].set(.2).at[1, 2].set(1.)
    expected = gw.rogw(reference, conventional=True, **options)
    actual = jax.jit(model)(r)
    assert actual.converged and (actual.ncore, actual.nopen) == (1, 1)
    assert actual.factors is None and actual.screened is None
    for key in ("qp_energy", "e0", "response_f0", "screened_eri"):
        np.testing.assert_allclose(getattr(actual, key), getattr(expected, key),
                                   atol=2.e-8, rtol=0.)

    def observable(coords):
        result = model(coords)
        # Include both spin pole channels, the off-diagonal scalar response
        # and the screened interaction in the moving common frame.
        return (result.qp_energy[0, 1] - .4*result.qp_energy[1, 1]
                + .2*result.response_f0[0, 1] + .1*result.screened_eri[0, 1, 1, 2])

    value = jax.jit(observable)
    grad = jax.jit(jax.grad(observable))(r)
    tangent = jax.jit(lambda x: jax.jvp(observable, (x,), (direction,))[1])(r)
    assert abs(tangent) > 1.e-5
    np.testing.assert_allclose(jnp.vdot(grad, direction), tangent, atol=2.e-8, rtol=1.e-7)
    np.testing.assert_allclose(grad.sum(0), 0., atol=1.e-8, rtol=0.)
    for h in (3.e-4, 1.e-4):
        fd = (value(r+h*direction)-value(r-h*direction))/(2*h)
        np.testing.assert_allclose(tangent, fd, atol=2.e-6, rtol=2.e-5)


def test_ro_scf_seed_keeps_shared_orbitals_and_singly_occupied_column(reference):
    model = MolecularROGW(reference, method="hf", forward="scf")
    state = jax.jit(model.reference.solve)(model.coordinates)
    assert state.stationary and state.mo_coeff.ndim == 2
    np.testing.assert_array_equal(state.mo_occ[0], reference.mo_occ > 0)
    np.testing.assert_array_equal(state.mo_occ[1], reference.mo_occ == 2)
    np.testing.assert_allclose(state.total_energy, reference.e_tot, atol=1.e-9, rtol=0.)
    with pytest.raises(ValueError, match="0/2"):
        MolecularEnergy(reference)
    with pytest.raises(ValueError, match="max_aux"):
        MolecularROGW(reference, max_aux=1, conventional=False)


def test_direct_rohf_ri_xbse_quartet_energy_response():
    mf = scf.ROHF(_molecule(), grids_level=0, conv_tol_grad=1.e-10,
                  conv_tol=1.e-12, max_cycle=120).direct_scf().run()
    options = dict(auxbasis="weigend", nw=16, eta=.001)
    model = MolecularROGW(mf, **options)
    direction = jnp.zeros_like(model.coordinates).at[1, 2].set(1.)

    def gap(t):
        return bse.xbse(model(model.coordinates + t*direction)).sectors[3].e[0]

    expected = bse.xbse(gw.rogw(mf, **options)).sectors[3].e[0]
    forward = jax.jit(gap)
    np.testing.assert_allclose(forward(0.), expected, atol=2.e-8, rtol=0.)
    h = 1.e-4
    fd = (forward(h)-forward(-h))/(2*h)
    np.testing.assert_allclose(jax.jit(jax.grad(gap))(0.), fd, atol=2.e-6, rtol=2.e-5)
