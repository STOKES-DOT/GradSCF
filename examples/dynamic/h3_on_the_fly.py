"""One H3+ trajectory with live RHF/CIS or TDHF surfaces at every geometry.

Use PYTHONPATH=src python -m examples.dynamic.h3_on_the_fly from the checkout.
The initial condition is a controlled near miss of the equilateral crossing.
One seeded trajectory cannot estimate a transfer probability.
"""
import argparse
from pathlib import Path

import jax
import numpy as np

from gradscf import ci, dynamic, tdscf
from gradscf.solvers import EigenSolverConfig
from examples.nac.h3_intersection import geometry, reference


def run(*, full=False, method="local", dt=.25, steps=40, seed=31, baseline=False):
    """Start on S2. The energy window includes S0 for CIS only."""
    mf = reference("3-21g")
    center, (x, y) = geometry()
    states = (1, 2, 3) if full else (0, 1, 2)
    source = tdscf.TDDFT(mf) if full else ci.CIS(mf)
    model = dynamic.molecular(
        source, states=states, warm_start=not baseline, response="full" if baseline else "active",
        solver=EigenSolverConfig(atol=1.e-10, seed=11, maxiter=160))
    mass = 1836.15267343
    path = dynamic.trajectory(
        model, center-.04*x+.008*y, mass*.008*x, mass=mass,
        initial_state=states.index(2), dt=dt, steps=steps,
        key=jax.random.key(seed), method=method)
    path = jax.device_get(path)
    if not np.all(path.valid):
        raise ArithmeticError(f"Invalid step {np.argmin(path.valid)}. Check gaps, overlap and dt.")
    return states, path


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use TDHF modes instead of CIS states")
    parser.add_argument("--method", choices=("adiabatic", "local"), default="local")
    parser.add_argument("--baseline", action="store_true",
                        help="Start each point cold and differentiate all state pairs")
    parser.add_argument("--dt", type=float, default=.25, help="Nuclear time step in atomic units")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--output", type=Path, help="Optional output .npz with the complete history")
    args = parser.parse_args()
    states, path = run(full=args.full, method=args.method, dt=args.dt, steps=args.steps, seed=args.seed,
                       baseline=args.baseline)
    print("State labels", states)
    print("Accepted hop steps", np.flatnonzero(path.hopped))
    print("Frustrated hop steps", np.flatnonzero(path.frustrated))
    print("Final active state", states[path.active[-1]])
    print("Final electronic populations", abs(path.amplitudes[-1])**2)
    print("Minimum overlap singular value", path.minimum_overlap.min())
    print("Maximum absolute energy drift (Ha)", max(abs(path.energy - path.energy[0])))
    if args.output:
        np.savez(args.output, states=states, **path._asdict())
