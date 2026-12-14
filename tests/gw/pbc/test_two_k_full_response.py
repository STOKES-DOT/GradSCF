"""The periodic H2 two-k example needs the full signed OV/VO response."""
import numpy as np
import pytest

from gradscf.gw.pbc import KRGW, g0w0_bands
from gradscf.pbc import scf
from gradscf.solvers.nonlinear import ScalarRootConfig
from test_kpoints_gw import _cell, _NW


def test_two_k_full_response_preserves_legacy_rejection():
    cell = _cell()
    points = cell.make_kpts((2, 1, 1))
    mf = scf.KRHF(cell, kpts=points).run()
    assert mf.converged
    # The same finite FFT grid has unpaired OV and VO covariances at q=0.
    with pytest.raises(NotImplementedError, match="paired OV/VO"):
        KRGW(mf, nw=_NW).run()
    # HF query support is limited to source points and body-only screening.
    result = g0w0_bands(mf, points, (0, 1), nw=_NW, eta=.001, fc=False,
                        pole_subtraction=True, self_energy="matrix",
                        root_config=ScalarRootConfig(method="hybrid", ftol=1.e-9,
                                                     xtol=1.e-9, maxiter=120))
    assert result.converged and np.all(result.qp_computed_mask)
    assert np.all(result.converged_mask) and np.all(result.qp_branch_valid)
    assert np.max(np.abs(result.qp_residual)) < 1.e-9
    assert np.all(np.isfinite(result.qp_weight)) and np.all(result.qp_weight > 0.)
    energy = np.asarray(result.mo_energy)
    assert energy.shape == (2, 2) and np.isfinite(energy).all()
    assert np.max(np.abs(energy[0]-energy[1])) < .2
