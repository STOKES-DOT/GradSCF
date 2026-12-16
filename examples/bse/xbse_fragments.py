"""Check separation of two exactly disconnected H3 doublets after RO-GW.

The two fragments share no RI vertices. The FCI control uses the same
effective one- and two-electron terms as the projected tensor model.
"""
import jax
import numpy as np

from gradscf import bse, fci, gto, gw, scf


def fragment_model(charged, copies, kernel):
    # Interleave the copies of each MO to preserve C/O/V order.
    factors = np.concatenate([np.kron(charged.factors, np.diag(row))
                              for row in np.eye(copies)])
    return bse.build_xbse_model(
        np.kron(charged.response_f0, np.eye(copies)), factors,
        np.kron(np.eye(copies), charged.screened), ncore=copies, nopen=copies,
        kernel=kernel)


def lowest_fci(model):
    # This independent tiny-space check is the only step materializing U.
    n = len(model.f0)
    u = model.interaction(*np.ogrid[:n, :n, :n, :n])
    ci = fci.FCISolver(solver="dense", conv_tol=1e-10)
    ci.kernel(model.h_eff, u, n, (2*model.nopen, model.nopen))
    s = model.nopen / 2
    if not np.all(ci.converged) or abs(float(ci.spin_square()[0]) - s*(s+1)) > 1e-8:
        raise RuntimeError("Check the spin and convergence of the fragment FCI solution")
    return float(ci.e_tot)


def main():
    jax.config.update("jax_enable_x64", True)
    mol = gto.M(atom="H 0 0 0; H 1.5 0 0; H .25 2.1 0", unit="Bohr",
                basis={"H": [[0, [.5, 1.]]]}, spin=1)
    mf = scf.ROHF(mol, init_guess="hcore", conv_tol=1e-12, conv_tol_density=1e-10,
                  conv_tol_grad=1e-10, max_cycle=120).run()
    for start in ("scalar", "semicanonical"):
        charged = gw.run_ro_gw(mf, frequency="poles", starting_point=start)
        for kernel in ("selective", "screened"):
            a, ab = (fragment_model(charged, i, kernel) for i in (1, 2))
            np.testing.assert_allclose(ab.h_eff, np.kron(a.h_eff, np.eye(2)), atol=1e-12, rtol=0)
            np.testing.assert_allclose(ab.reference_energy, 2*a.reference_energy, atol=1e-12, rtol=0)
            exact = lowest_fci(ab) - 2*lowest_fci(a)
            xa, xab = bse.run_xbse(a), bse.run_xbse(ab)
            if int(xa.reference_root) or int(xab.reference_root):
                raise RuntimeError("Reference is no longer the lowest root in its spin sector")
            defect = xab.reference_shift - 2*xa.reference_shift
            print(f"{start:16s} {kernel:10s}  E(AB) - 2 E(A)  "
                  f"FCI {exact:.3e} Ha   X-BSE {defect*27211.386245988:.6f} meV")


if __name__ == "__main__":
    main()
