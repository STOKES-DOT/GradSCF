"""Follow the S1/S2 singlet conical intersection of equilateral H3+.

The radial scan uses a fresh RHF solution at every geometry. The two
branching directions are Cartesian unit vectors, not mass-weighted modes.
Energies are in Ha, displacements in bohr. The full TDHF observable is a
response-mode connection. See Barragán et al., doi:10.1063/1.2193516.
"""
import argparse
from dataclasses import replace

import jax
import numpy as np

from gradscf import gto, scf
from gradscf.solvers import EigenSolverConfig
from gradscf.tools import nac
from gradscf_tools.tddft_response import nac_problem


SOLVER = EigenSolverConfig(method="davidson", atol=1.e-11, maxiter=180, seed=11)
PAIR = (1, 2)


def geometry():
    """Two orthonormal, in-plane symmetry-breaking distortions at D3h."""
    h = 1. / np.sqrt(3.)
    triangle = np.array([[0., h, 0.], [-.5, -.5*h, 0.], [.5, -.5*h, 0.]])
    axes = np.array([triangle @ np.diag([1., -1., 0.]),
                     triangle @ np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])])
    return 1.8*triangle, axes


def reference(basis):
    center, _ = geometry()
    molecule = gto.M(atom=[("H", xyz) for xyz in center], charge=1, unit="Bohr", basis=basis)
    mf = scf.RHF(molecule, init_guess="hcore", max_cycle=100, conv_tol=1.e-13,
                 conv_tol_grad=1.e-11, conv_tol_density=1.e-11).run()
    if not mf.converged:
        raise ArithmeticError("RHF failed at the intersection")
    return mf


def pair_scan(mf, *, tda):
    """Compile once. The SCF and the orbital overlap anchor both move."""
    model = nac_problem(mf, tda=tda, forward="scf")
    return jax.jit(lambda r: nac.coupling(replace(model, coordinates=r), states=PAIR,
                                          solver=SOLVER))


def at_crossing(mf, *, tda):
    """Compute both perturbations in ONE frame, and dP on fixed probes."""
    _, axes = geometry()
    model = nac_problem(mf, tda=tda)
    block = jax.jit(lambda: nac.subspace(model, states=PAIR, solver=SOLVER))()
    if not block.valid:
        raise ArithmeticError("The full S1/S2 cluster is not isolated")
    g = np.einsum("ijax,kax->kij", block.projected_derivative, axes)
    probes = np.random.default_rng(31).normal(size=(block.frame.shape[0], 2))
    probes /= np.linalg.norm(probes, axis=0)
    project = jax.jit(lambda v: nac.projector_jvp(
        model, states=PAIR, direction=v, probes=probes, solver=SOLVER))
    responses = [project(v) for v in axes]
    if not all(res.valid for res in responses):
        raise ArithmeticError("Invalid projector derivative")
    return block._replace(projected_derivative=g), probes, np.stack([r.tangent for r in responses])


def splitting_slopes(blocks):
    """Singular values of the linear gap map, independent of the Ritz gauge."""
    traceless = np.stack((blocks[:, 0, 0] - blocks[:, 1, 1], 2*blocks[:, 0, 1]))
    return np.linalg.svd(traceless, compute_uv=False)


def run(basis, *, tda):
    center, (radial, transverse) = geometry()
    mf = reference(basis)
    block, _, dp = at_crossing(mf, tda=tda)
    slopes = splitting_slopes(block.projected_derivative)
    method = "CIS" if tda else "TDHF"
    print(f"{method} / {basis}    external gap {block.external_gap:.9f} Ha")
    print("Gap slopes (Ha/bohr)", slopes)
    print("Norms of (dP)B along both axes (1/bohr)", np.linalg.norm(dp, axis=(1, 2)))
    print("  q1 (bohr)    gap (Ha)    |d12.q2| (1/bohr)   |h12.q2| (Ha/bohr)")
    evaluate = pair_scan(mf, tda=tda)
    for radius in (*np.logspace(-1, -8, 8), 0.):
        pair = evaluate(center + radius*radial)
        prefix = f"{radius:11.1e}  {pair.energy_gap:11.4e}"
        if pair.valid:
            d = abs(np.sum(pair.vector*transverse))
            h = abs(np.sum(pair.weighted*transverse))
            print(f"{prefix}  {d:18.8e}     {h:15.9f}")
        elif abs(pair.energy_gap) <= 1.e-8:
            print(f"{prefix}  unresolved individual states")
        else:
            raise ArithmeticError(f"Invalid {method} response at {radius} bohr")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", default="def2-svp", choices=("def2-svp", "3-21g"))
    args = parser.parse_args()
    for singles in (True, False):
        run(args.basis, tda=singles)
