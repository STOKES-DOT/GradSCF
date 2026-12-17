"""Run the two phases in separate Python processes with the same environment.

PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/io/continuation.py start artifacts/h2-job
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/io/continuation.py resume artifacts/h2-job
"""
import argparse
from pathlib import Path

import numpy as np

from gradscf import cc, gto, gw, io, scf, tdscf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "resume"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    first = args.phase == "start"
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", unit="Angstrom")

    def coupled(limit):
        return cc.CCSD(mf, max_cycle=limit, diis_space=3, damping=.15)

    def screened(limit):
        return gw.GW(mf, method="evgw0", nw=40, max_cycle=limit, conv_tol=1e-6, damp=.15)

    with io.record(root / args.phase, save="restart", verbose=4) as job:
        mf = scf.RHF(mol, conv_tol=1e-12).run()
        if first:
            # Four accepted CC updates have wrapped the three-slot DIIS ring.
            partial = coupled(4).run(progress_file=root / "cc.progress", checkpoint_interval=2)
            if partial.converged:
                raise RuntimeError("The chosen CC demonstration already converged")
            try:
                screened(1).run(progress_file=root / "gw.progress", checkpoint_interval=1)
            except ArithmeticError as exc:
                if "did not converge" not in str(exc) or not (root / "gw.progress").is_file():
                    raise
                print("Expected stop after the first evGW0 iteration")
            return

        continued = coupled(100).run(resume=root / "cc.progress")
        qp = screened(60).run(resume=root / "gw.progress")
        roots = tdscf.TDA(mf, nstates=1)
        roots.kernel()
        strengths = roots.oscillator_strength()
        print("Oscillator strength recorded as", job.records[-1].key, strengths)

    # Independent uninterrupted controls for this small example only.
    with io.record(None, save="none", verbose=0):
        original = coupled(100).run()
        original_qp = screened(60).run()
    assert original.converged and continued.converged
    np.testing.assert_allclose(continued.e_tot, original.e_tot, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(qp.mo_energy, original_qp.mo_energy, atol=1e-10, rtol=0.)
    for a, b in ((continued, original), (qp, original_qp)):
        for name, values in a.iteration_history.items():
            np.testing.assert_allclose(values, b.iteration_history[name], atol=1e-10, rtol=0.)
    print("Resumed trajectories match the uninterrupted controls")


if __name__ == "__main__":
    main()
