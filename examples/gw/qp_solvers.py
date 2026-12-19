"""Water/STO-3G: compare optional QP forward algorithms at fixed G0/W0.

The physical GW approximation and implicit backward are unchanged. See
src/gradscf/gw/QP_SOLVERS.md for branch selection and convergence limits.
"""
import jax
import numpy as np

jax.config.update('jax_enable_x64', True)
from gradscf import gto, scf, gw

mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587', basis='sto-3g')
mf = scf.RHF(mol, conv_tol=1e-12).run()
reference = None
for solver in ('graphical', 'newton', 'secular'):
    calculation = gw.GW(mf, nw=100, qp_solver=solver).run()
    assert calculation.converged
    print(solver)
    grid = calculation.result.qp_graphical
    if grid is not None:
        print('Crossings per MO:', grid.count)
        print('Selected grid slots:', grid.selected_index)
    print('QP energies / Ha:', calculation.mo_energy)
    print('Maximum residual / Ha:', float(np.max(np.abs(calculation.result.qp_residual))))
    if reference is None:
        reference = np.asarray(calculation.mo_energy)
    else:
        np.testing.assert_allclose(calculation.mo_energy, reference, rtol=0, atol=1e-6)
