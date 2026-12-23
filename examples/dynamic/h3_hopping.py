"""Compare two-state FSSH propagators to a quantum wavepacket near H3+.

Run from the checkout with PYTHONPATH=src python -m examples.dynamic.h3_hopping.
This extrapolates a linear branching-plane model from one RHF/CIS point.
It does not model global H3+ photochemistry. All inputs use atomic units.
"""
import argparse
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from gradscf import ci, dynamic
from gradscf.tools import nac
from examples.nac.h3_intersection import geometry, reference, PAIR, SOLVER


MASS = 1836.15267343  # proton / electron
END = 64.
SEED = 31


def intersection():
    """Keep the actual two Cartesian derivative blocks in one Ritz gauge."""
    mf = reference("def2-svp")
    problem = nac.prepare(ci.CIS(mf))
    block = jax.jit(lambda: nac.subspace(problem, states=PAIR, solver=SOLVER))()
    if not block.valid:
        raise ArithmeticError("Unresolved external excitation gap")
    _, axes = geometry()
    # The common energy origin is arbitrary. Symmetry makes the ground
    # gradient vanish along both of these orthonormal distortions.
    return dynamic.LVC.from_subspace(block, directions=axes)


def run(*, ntraj=4096, output=None):
    start = perf_counter()
    model = intersection()
    packet = dynamic.Gaussian((-.36, .06), (16., 0.), (.075, .075))
    print("CIS gradients (Ha/bohr)\n", np.asarray(model.gradients))
    print(f"{ntraj} trajectories per ensemble, seed {SEED}, t = {END} au")
    print("method           dt     P(lower)       SE    mean |c0|²   hops   frustrated   peak RMS dE (Ha)")
    for dt in (.5, .25, .125, .0625):
        controls = dict(mass=MASS, dt=dt, steps=round(END/dt), initial_state=1)
        data = {}
        for method in ("adiabatic", "local"):
            result = jax.device_get(dynamic.fssh(
                model, packet, key=jax.random.key(SEED), ntraj=ntraj, method=method, **controls))
            if not result.valid.all():
                raise ArithmeticError(f"Unresolved trajectory at step {np.argmin(result.valid)}")
            p = result.populations[-1, 0]
            se = np.sqrt(p*(1.-p)/ntraj)
            print(f"{method:12s} {dt:6.4f}  {p:11.7f} {se:8.5f} {result.electronic_populations[-1,0]:11.7f}"
                  f" {result.hops.sum():6d} {result.frustrated.sum():8d}"
                  f"   {result.rms_energy_error.max():13.4e}")
            data.update({f"{method}_{k}": v for k, v in result._asdict().items()})
        quantum = jax.device_get(dynamic.wavepacket(model, packet, grid_size=160,
                                                    half_width=2.5, **controls))
        if not np.all(np.isfinite(quantum.energy)):
            raise ArithmeticError("Invalid quantum propagation")
        print(f"wavepacket   {dt:6.4f}  {quantum.populations[-1,0]:11.7f}"
              f"   peak |dE| {max(abs(quantum.energy-quantum.energy[0])):.3e} Ha"
              f"   norm error {max(abs(quantum.norm-1)):.2e}"
              f"   edges q/p {max(quantum.edge_probability):.2e}"
              f" / {max(quantum.momentum_edge_probability):.2e}")
        if output is not None:
            output = Path(output)
            output.mkdir(exist_ok=True, parents=True)
            data.update({f"quantum_{k}": v for k, v in quantum._asdict().items()})
            np.savez(output / f"h3_{dt:g}.npz", ntraj=ntraj, seed=SEED, mass=MASS,
                     gradients=model.gradients, q=packet.position, p=packet.momentum,
                     sigma=packet.sigma, **data)
    print(f"Elapsed including JIT: {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ntraj", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(ntraj=args.ntraj, output=args.output)
