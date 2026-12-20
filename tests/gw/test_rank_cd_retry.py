"""A checked dRPA peak can still fail the physical CD correction."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _qp_anchor, _shifted_cd, g0w0
from test_projected_drpa import _molecule
from test_spin_shifted_cd import _solve


@pytest.fixture
def failed_peak(monkeypatch):
    """Force only the first requested alpha row out of its isolation radius."""
    checked = _shifted_cd._checked_grids

    def inject(*args, **kwargs):
        (grid, used, reduced), *other = checked(*args, **kwargs)
        grid = grid._replace(energies=grid.energies.at[0, 0].add(.12),
                             radii=grid.radii.at[0, 0].set(1.e-12))
        return ((grid, used, reduced), *other)

    monkeypatch.setattr(_shifted_cd, "_same_peak", lambda old, new, eta: new.valid)
    monkeypatch.setattr(_shifted_cd, "_checked_grids", inject)
    programs = g0w0._run_selected_qp_loop, g0w0._run_ugw_numerics
    for program in programs:
        program.clear_cache()
    yield
    for program in programs:
        program.clear_cache()


def _restricted(x, ranks, mode="implicit"):
    return gw.g0w0_cd_restricted(
        **_molecule(x), orbs=(5, 1, 3), drpa_rank=ranks, diff_mode=mode, qp_tol=1.e-11,
        qp_scan=gw.QPScan(half_width=.29, points=321, max_brackets=3))


def test_projected_only_does_not_trace_full_or_try_a_satellite(failed_peak, monkeypatch):
    def forbidden(matrix):
        raise AssertionError("Unrequested full-spectrum rescue")

    for module in (_shifted_cd, _qp_anchor):
        monkeypatch.setattr(module, "drpa_eigh", forbidden)
    out = _restricted(0., (3, 5))
    assert not out.converged
    np.testing.assert_array_equal(out.drpa_used, [-1, 5, -1, 5, -1, 5])
    np.testing.assert_array_equal(out.converged_mask, [True]*5+[False])
    assert out.qp_graphical.selected_index[5] == -1 and not out.qp_branch_valid[5]


@pytest.mark.parametrize("mode", ["implicit", "explicit"])
def test_cd_retry_only_replaces_failed_target_and_preserves_response(failed_peak, mode):
    def loss(x, ranks, mode):
        out = _restricted(x, ranks, mode)
        return out.mo_energy[5] - .3*out.mo_energy[1], out

    solve = lambda x: loss(x, (3, 5, 8), mode)
    (value, out), grad = jax.jit(jax.value_and_grad(solve, has_aux=True))(0.)
    (expected, ref), reference_grad = jax.jit(jax.value_and_grad(
        lambda x: loss(x, None, "implicit"), has_aux=True))(0.)
    assert out.converged and out.qp_branch_valid[5]
    np.testing.assert_array_equal(out.drpa_used, [-1, 5, -1, 5, -1, 8])
    np.testing.assert_array_equal(out.qp_computed_mask, [False, True]*3)
    np.testing.assert_allclose(out.mo_energy, ref.mo_energy, rtol=0., atol=2.e-11)
    np.testing.assert_allclose(out.qp_graphical.energies[5], ref.qp_graphical.energies[5],
                               rtol=0., atol=1.e-12, equal_nan=True)
    np.testing.assert_allclose([value, grad], [expected, reference_grad], rtol=2.e-8, atol=1.e-10)
    if mode == "implicit":
        _, tangent = jax.jit(lambda x: jax.jvp(lambda y: solve(y)[0], (x,), (1.,)))(0.)
        np.testing.assert_allclose(tangent, grad, rtol=2.e-8, atol=1.e-10)


def test_spin_retry_uses_joint_transition_count_without_replacing_beta(failed_peak):
    x = jnp.zeros(6)
    ref = _solve(x)
    out = _solve(x, drpa_rank=(2, 3, 4))
    assert out.converged
    np.testing.assert_array_equal(out.drpa_used, [[-1, 4, 3], [-1, 3, 3]])
    np.testing.assert_allclose(out.mo_energy, ref.mo_energy, rtol=0., atol=2.e-11)
