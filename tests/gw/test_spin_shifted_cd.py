"""One charge frame for alpha and beta, with independent G and W responses."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _qp_anchor, _shifted_cd, g0w0, integrals
from test_shifted_cd import context
from test_ugw_program_reuse import _inputs


def _solve(x, **kwargs):
    args = _inputs(1.2+x[0])
    ea, eb = args["mo_energy"]
    return gw.g0w0_cd_unrestricted(**args,
        eta=.013+x[5], qp_tol=1.e-11, retarded_config=gw.RetardedBatch(3),
        mo_energy_poles=(ea.at[2].add(x[1]), eb.at[1].add(x[2])),
        screening_energy=(ea.at[2].add(x[3]), eb.at[2].add(x[4])),
        qp_scan=gw.QPScan(half_width=.4, points=513, max_brackets=4), **kwargs)


def test_one_shared_real_frame_and_two_ordered_spin_spectra(monkeypatch):
    traces = []
    original = _shifted_cd.drpa_eigh

    def count(matrix):
        traces.append(matrix.shape)
        return original(matrix)

    def duplicate(_):
        raise AssertionError("Both roots must reuse the joint dRPA diagonalization")

    x = jnp.linspace(.001, .006, 6)
    g0w0._run_ugw_numerics.clear_cache()
    with monkeypatch.context() as patch:
        patch.setattr(_shifted_cd, "drpa_eigh", count)
        patch.setattr(_qp_anchor, "drpa_eigh", duplicate)
        result = _solve(x)
        assert result.converged
        assert traces == [(4, 4)]
        assert not np.allclose(result.mo_energy[0], result.mo_energy[1])
        np.testing.assert_array_equal(result.qp_computed_mask, [[False, True, True]]*2)
    g0w0._run_ugw_numerics.clear_cache()
    with monkeypatch.context() as patch:
        patch.setattr(_shifted_cd, "prepare_shifts", lambda shared, rows, _: (shared, rows))
        dense = _solve(x)
    g0w0._run_ugw_numerics.clear_cache()
    assert dense.converged
    np.testing.assert_array_equal(result.qp_graphical.selected_index, dense.qp_graphical.selected_index)
    for field in ("mo_energy", "qp_weight", "sigma_qp", "qp_on_shell", "qp_linearized"):
        np.testing.assert_allclose(getattr(result, field), getattr(dense, field),
                                   rtol=2.e-9, atol=2.e-11, equal_nan=True)


def test_both_spin_screening_channels_contribute_to_alpha_gradient(monkeypatch):
    def loss(x):
        r = _solve(x)
        return .8*r.mo_energy[0, 1]-.3*r.mo_energy[0, 2]+.03*r.qp_weight[0, 1]

    point = jnp.zeros(6)
    direction = jnp.linspace(.1, .6, 6)
    g0w0._run_ugw_numerics.clear_cache()
    grad = jax.jit(jax.grad(loss))(point)
    tangent = jax.jit(lambda x: jax.jvp(loss, (x,), (direction,))[1])(point)
    np.testing.assert_allclose(tangent, grad @ direction, atol=1.e-10, rtol=1.e-8)
    assert abs(grad[4]) > 1.e-8 and abs(grad[2]) < 1.e-12
    g0w0._run_ugw_numerics.clear_cache()
    with monkeypatch.context() as patch:
        patch.setattr(_shifted_cd, "prepare_shifts", lambda shared, rows, _: (shared, rows))
        forward = jax.jit(loss)
        h = 1.e-4
        fd = (forward(point+h*direction)-forward(point-h*direction))/(2*h)
        np.testing.assert_allclose(tangent, fd, atol=2.e-8, rtol=1.e-6)
    g0w0._run_ugw_numerics.clear_cache()


def test_spin_workspaces_require_room_for_both_searches():
    shared, rows = context(0., False, limit=8., spin=True)
    one, _ = _shifted_cd.prepare_shifts(shared, rows, None)
    assert "shifted" in one
    pair, prepared = _shifted_cd.prepare_shifts(shared, (rows, rows), None)
    assert pair is shared and "shift_left" not in prepared[0]


def test_cpu_graphical_resolvent_has_one_real_charge_basis(monkeypatch):
    calls = []
    original = _shifted_cd.spin_graphical_frame

    def recorded(channels):
        frame = original(channels)
        jax.debug.callback(lambda x: calls.append(x.shape), frame.values)
        return frame

    def duplicate(_):
        raise AssertionError("The complex resolvent lacks a shared real frame")

    args = dict(_inputs(), orbs=None, qp_tol=1.e-11)
    g0w0._run_ugw_numerics.clear_cache()
    monkeypatch.setattr(_shifted_cd, "spin_graphical_frame", recorded)
    monkeypatch.setattr(_qp_anchor, "drpa_eigh", duplicate)
    projected = gw.g0w0_cd_unrestricted(**args, resolvent_expansion=True)
    jax.block_until_ready(projected)
    jax.effects_barrier()
    assert calls == [(4,)]
    direct = gw.g0w0_cd_unrestricted(**args, retarded_config=gw.RetardedBatch(3))
    assert direct.converged and projected.converged
    np.testing.assert_allclose(projected.mo_energy, direct.mo_energy, atol=2.e-11, rtol=0.)
    g0w0._run_ugw_numerics.clear_cache()


def test_spin_geometry_reuses_preparation_and_refreshes_w(monkeypatch):
    args = _inputs()
    config = gw.RetardedBatch(3)
    prepared = g0w0._prepare_unrestricted(**args, fock_matrix=None, hcore_matrix=None,
        max_memory=64., reserved_bytes=0, retarded_config=config)["_preparation"]
    # A fixed-geometry helper cannot retain an old energy-dependent W.
    prepared = dict(prepared, projected=jnp.array(jnp.nan))
    point = jnp.linspace(.001, .006, 6).at[0].set(-.2)
    expected = _solve(point, max_memory=64.)

    def duplicate(*args, **kwargs):
        raise AssertionError("Second AO-to-MO transformation")

    monkeypatch.setattr(integrals, "prepare_selected_factors", duplicate)
    result = _solve(point, max_memory=64., _preparation=prepared)
    assert result.converged and np.max(np.abs(result.qp_residual)) < 1.e-11
    np.testing.assert_allclose(expected.mo_energy, result.mo_energy, atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match="memory"):
        _solve(point, max_memory=1., _preparation=prepared)
    with pytest.raises(ValueError, match="nw"):
        gw.g0w0_cd_unrestricted(**dict(args, nw=16), _preparation=prepared)


def test_spin_qp_controls():
    args = _inputs()
    for extra in (dict(qp_tol=0.), dict(qp_tol=np.nan), dict(qp_initial=jnp.zeros(3)),
                  dict(qp_initial=args["mo_energy"], qp_solver="graphical"),
                  dict(qp_initial=args["mo_energy"], linearized=True)):
        with pytest.raises(ValueError, match="qp_tol|qp_initial"):
            gw.g0w0_cd_unrestricted(**args, **extra)
    with pytest.raises(TypeError, match="RetardedBatch"):
        gw.g0w0_cd_unrestricted(**args, retarded_config=gw.RetardedConfig())
    result = gw.g0w0_cd_unrestricted(**args, qp_tol=1.e-11, qp_initial=args["mo_energy"])
    assert result.converged and result.qp_graphical is None
    assert np.max(np.abs(result.qp_residual)) < 1.e-11
