"""H2/STO-3G CCSD response to an interaction scale at fixed HF orbitals.

Use PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/io/adjoint.py
The central difference runs outside the recorded calculation for validation.
"""
from pathlib import Path
from tempfile import mkdtemp

import jax
import numpy as np

from gradscf import ao2mo, cc, gto, io, scf


def main():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", unit="Angstrom")
    mf = scf.RHF(mol).run()
    reference = mf.to_reference()
    h, eri = ao2mo.transform_integrals(reference.h1e, mf.mo_coeff,
                                       eri_pair_matrix=reference.eri_pair_matrix)

    @jax.jit
    def energy(scale):
        state = cc.run_cc(h, scale * eri, nocc=1, nuclear_repulsion=reference.nuclear_repulsion)
        return state.total_energy, {"primal_converged": state.converged}

    root = Path("artifacts")
    root.mkdir(exist_ok=True)
    path = Path(mkdtemp(prefix="adjoint-", dir=root))
    with io.record(path, ad_verbose=5, save="summary") as job:
        (total, aux), gradient = job.value_and_grad(energy, 1., name="CCSD", has_aux=True)
    assert aux["primal_converged"]
    assert job.records[-1].observed_adjoint_converged
    delta = 1.e-5
    plus, minus = energy(1 + delta), energy(1 - delta)
    assert plus[1]["primal_converged"] and minus[1]["primal_converged"]
    fd = (plus[0] - minus[0]) / (2 * delta)
    np.testing.assert_allclose(gradient, fd, atol=1e-8, rtol=0.)
    print(f"CCSD energy {total:.12f} Ha")
    print(f"dE/dscale {gradient:.12f} Ha, central difference {fd:.12f} Ha")
    print("Saved results in", path)


if __name__ == "__main__":
    main()
