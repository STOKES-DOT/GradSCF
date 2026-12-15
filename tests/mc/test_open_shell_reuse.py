"""Fixed-spin active spaces reuse Davidson programs with live RI Hamiltonians."""
import numpy as np
import pytest

from gradscf import fci, gto, mc, scf
from gradscf.fci import solver as fci_solver
from gradscf.mc import casci as casci_solver


def test_rohf_ri_fci_and_casci_reuse_numerical_programs(monkeypatch):
    calls = []

    def count(module):
        solve = module.solve_hermitian

        def wrapped(*args, **kwargs):
            calls.append(module)
            return solve(*args, **kwargs)

        monkeypatch.setattr(module, "solve_hermitian", wrapped)

    count(fci_solver)
    count(casci_solver)
    energies = []
    for z in (.05, .10):
        mol = gto.M(atom=f"H 0 0 0; H 0 0 1.6; H 1.8 .2 {z}", unit="Bohr",
                    basis="sto-3g", spin=1, cart=False)
        mf = scf.ROHF(mol, execution_device="cpu", integral_storage="packed", max_memory=64.,
                      conv_tol=1e-11, conv_tol_grad=1e-8, conv_tol_density=1e-10)
        mf.density_fit("weigend").run()
        assert mf.converged
        full = fci.FCI(mf, conv_tol=2e-10).run()
        active = mc.CASCI(mf, 3, (2, 1), spin2=1, ci_tol=2e-10).run()
        assert full.converged and active.converged
        np.testing.assert_allclose(full.e_tot, active.e_tot, atol=2e-10, rtol=0)
        for method in (full, active):
            np.testing.assert_allclose(method.spin_square(), (.75, 2), atol=2e-10, rtol=0)
            np.testing.assert_allclose([np.trace(d) for d in method.make_rdm1s()],
                                       (2, 1), atol=2e-10, rtol=0)
        energies.append(float(active.e_tot))
    assert abs(energies[0] - energies[1]) > 1.e-4
    assert calls == [fci_solver, casci_solver]
