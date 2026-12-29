"""Minimal TD fits with a relaxed hybrid KS parent, in bohr and Hartree."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dft, gto, tdscf
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac
from gradscf_tools.tddft_response import TDDFTGeometry


STEP = 2.e-4


@pytest.fixture(scope="module", params=["pbe0", "cam-b3lyp"])
def references(request):
    from gradscf.dft.xc import MissingJAXXCError, load_jax_xc

    try:
        load_jax_xc()
    except MissingJAXXCError:
        pytest.skip("Hybrid KS requires jax_xc")

    def relax(dz):
        # Unlike H2, HeH+ has inequivalent centers and a nontrivial KS response.
        mol = gto.M(atom=[("He", (0., 0., 0.)), ("H", (0., 0., 1.5+dz))],
                    unit="Bohr", charge=1, basis="3-21g")
        mf = dft.RKS(mol, xc=request.param, grids_level=0, grid_block_size=256,
                     grid_screen_tol=0., init_guess="hcore", jk_backend="direct",
                     direct_scf_tol=0., direct_scf_workers=1, conv_tol=1.e-13,
                     conv_tol_grad=1.e-10, conv_tol_density=1.e-11, max_cycle=150).run()
        assert mf.converged
        return mf

    return tuple(relax(dz) for dz in (0., STEP, -STEP))


@pytest.mark.parametrize("full", [False, True])
def test_minimal_transition_gradient_and_mode_connection(references, full):
    driver = tdscf.risp.TDDFT if full else tdscf.ris.TDA
    mf, plus, minus = references
    # Check a streamed derivative against independently reconverged packed
    # spectra for CAM, while retaining the packed PBE0 regression.
    source = driver(mf, nstates=2, storage="stream" if mf.xc == "cam-b3lyp" else "packed",
                    aux_chunk_size=1)
    problem = nac.prepare(source)
    assert problem.kind == ("rpa" if full else "tda")
    solver = EigenSolverConfig(method="dense", atol=1.e-10)
    v = jnp.zeros_like(problem.coordinates).at[-1, 2].set(1.)
    block = jax.jit(lambda d: nac.subspace(
        problem, states=(1, 2), direction=d, solver=solver))(v)
    assert block.valid
    z = block.frame
    metric = jnp.ones(len(z))
    if full:
        metric = metric.at[len(z)//2:].set(-1.)

    def displaced(other):
        td = driver(other, nstates=2, davidson_tol=1.e-11)
        result = td.kernel()
        assert jnp.all(result.converged)
        # Compare against the public driver at independently reconverged
        # geometries. Transport each amplitude into the anchor MO basis,
        # normalize in the response metric and align the two signs.
        xy = (result.x_amplitudes, result.y_amplitudes) if full else (result.amplitudes,)
        cross = problem.basis.overlap(problem.coordinates, mf.mo_coeff,
                                      other.mol.to_spec().coords_bohr, other.mo_coeff)
        rotated = [cross[:1, :1] @ part @ cross[1:, 1:].T for part in xy]
        moved = jnp.concatenate([part.reshape(2, -1).T for part in rotated])
        overlap = z.T @ (metric[:, None]*moved)
        assert jnp.min(jnp.abs(jnp.diag(overlap))) > .5
        connection = overlap[0, 1] / overlap[1, 1]
        return result.excitation_energies, connection

    ep, op = displaced(plus)
    em, om = displaced(minus)
    slopes = (ep-em)/(2*STEP)
    gap = .5 * ((ep[1]-ep[0]) + (em[1]-em[0]))
    weighted = gap * (op-om)/(2*STEP)
    matrix = block.projected_derivative
    assert abs(weighted) > 1.e-4
    np.testing.assert_allclose(jnp.diag(matrix), slopes, atol=2.e-6, rtol=0.)
    np.testing.assert_allclose(matrix[0, 1], weighted, atol=2.e-6, rtol=0.)
    if full:
        # The reverse pass must solve the original KS orbital equation.
        model = TDDFTGeometry(mf, response_kernel_options=source.response_kernel_options)
        weights = jnp.array([[.75, -.25]])
        _, pull = model.linearize(weights)
        grad, = pull(jnp.array([0., 1.]))
        np.testing.assert_allclose(grad[-1, 2], weights[0] @ slopes, atol=2.e-6, rtol=0.)
        np.testing.assert_allclose(grad.sum(axis=0), 0., atol=1.e-8)


def test_geometry_rejects_energy_window(references):
    options = {"two_electron_mode": "risp", "ris_k_cutoff_ev": 40.}
    with pytest.raises(NotImplementedError, match="untruncated"):
        TDDFTGeometry(references[0], response_kernel_options=options)
    if references[0].xc == "cam-b3lyp":
        with pytest.raises(NotImplementedError, match="Range-separated"):
            TDDFTGeometry(references[0])
