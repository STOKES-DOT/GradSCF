"""Triplet H4 in one normalized s Gaussian per atom, exponent 0.5 bohr^-2.

From the repository root with the CPU integral library built, run
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/bse/ro_gw_xbse.py
"""
import jax
import numpy as np

from gradscf import bse, fci, gto, gw, scf


EV_PER_HARTREE = 27.211386245988


def main():
    jax.config.update("jax_enable_x64", True)
    mol = gto.M(atom="H 0 0 0; H 1.5 0 0; H .25 2.1 0; H 2.8 1.95 .4",
                unit="Bohr", spin=2, basis={"H": [[0, [0.5, 1.]]]})
    mf = scf.ROHF(mol, init_guess="hcore", conv_tol=1e-12,
                  conv_tol_density=1e-10, conv_tol_grad=1e-10, max_cycle=120).run()
    if not mf.converged:
        raise RuntimeError("ROHF did not converge")

    # In this geometry the lowest fixed-M roots have S=0 and S=1, respectively.
    levels = []
    for spin2 in (0, 2):
        ci = fci.FCI(mf, spin=spin2, solver="dense", conv_tol=1e-11).run()
        if not np.all(ci.converged) or abs(float(ci.spin_square()[0]) - spin2) > 1e-8:
            raise RuntimeError("Unexpected FCI state for the H4 benchmark")
        levels.append(float(ci.e_tot))
    print(f"FCI  E(T) - E(S) = {(levels[1] - levels[0]) * EV_PER_HARTREE:.8f} eV")
    print("model            kernel      min QP Z   ref weight   T-S (eV)   T'-T (eV)")
    for start in ("hf", "semicanonical", "scalar"):
        if start == "hf":
            poles = gw.rogw(mf, method="hf")
            weight = "     n/a"
        else:
            poles = gw.rogw(mf, starting_point=start, frequency="poles")
            weight = f"{float(poles.gw.qp_weight.min()):8.5f}"
        for kernel in (("selective",) if start == "hf" else ("screened", "selective")):
            result = bse.xbse(poles, kernel=kernel)
            if not all(np.all(s.roots.converged) for s in result.sectors.values()):
                raise RuntimeError("Unconverged X-BSE roots")
            # The reference is determined by overlap. Only here is it the lowest triplet.
            if int(result.reference_root) != 0:
                raise RuntimeError("Reference triplet changed")
            from_s0 = result.relative_energies(spin2=0)
            gap = float(from_s0[2][0]) * EV_PER_HARTREE
            excitation = float(result.relative_energies(spin2=2)[2][1]) * EV_PER_HARTREE
            print(f"{start:16s} {kernel:10s} {weight}   {result.reference_weight:.8f} "
                  f"{gap:11.7f} {excitation:11.7f}")
            if start == "scalar" and kernel == "selective":
                print("S1-S5 from S0 (eV)", np.asarray(from_s0[0][1:6]) * EV_PER_HARTREE)
                print("T1-T5 from S0 (eV)", np.asarray(from_s0[2][:5]) * EV_PER_HARTREE)


if __name__ == "__main__":
    main()
