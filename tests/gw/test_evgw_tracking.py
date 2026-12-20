"""Continuation across external parameters, including rejected trial states."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from test_gw_outer_response import _inputs, _open_shell_inputs


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_segment_matches_local_reconvergence_and_keeps_destination_screening(spin, update):
    p = _open_shell_inputs() if spin else _inputs()
    nocc = p.pop("nocc")
    v = p.pop("df_factors")
    cfg = {key: p.pop(key) for key in ("nw", "max_iter", "tol")}
    cfg.update(ev_solver="adaptive", broadening="spectral", update_w=update)
    def prepare(t):
        return dict(p, df_factors=v*(1+t))

    path = gw.track_evgw(prepare, 0., .002, nocc=nocc, **cfg)
    result = path.result
    assert result.converged and path.steps[-1].accepted and path.steps[-1].fraction == 1.
    assert path.steps[-1].return_error < 1.e-8
    assert result.ev_iterations.predictor_steps == 1
    assert jnp.max(abs(result.qp_residual)) < cfg["tol"]
    np.testing.assert_array_equal(result.screening_energy,
                                  result.mo_energy if update else np.asarray(p["mo_energy"]))
    np.testing.assert_array_equal(path.permutation,
        np.broadcast_to(np.arange(len(v[0])), result.mo_energy.shape))
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    check = driver(**prepare(.002), nocc=nocc, initial_guess=result.mo_energy, **cfg)
    np.testing.assert_allclose(result.mo_energy, check.mo_energy, atol=1.e-10, rtol=0.)


def test_tangent_is_scaled_after_rejection_and_does_not_seed_the_return(monkeypatch):
    from gradscf.gw import tracking

    e = np.array([-.5, .2, .4])
    slope = np.array([.002, .004, -.004])
    calls = []

    def prepare(x):
        ids = np.array([0, 2, 1]) if x else np.arange(3)
        return dict(mo_energy=e[ids]+.001*x, mo_coeff=np.eye(3)[:, ids], x=x, ids=ids)

    def solve(*, x, ids, initial_guess, **kwargs):
        calls.append(initial_guess)
        return _synthetic(e, (e+x*slope)[ids], np.full(3, 1.+x))

    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    path = gw.track_evgw(prepare, 0., 1., nocc=1, initial_tangent=slope,
                         cross_overlap=lambda *_: np.eye(3))
    assert [s.accepted for s in path.steps] == [False, True, True]
    order = path.permutation
    np.testing.assert_allclose(calls[1], (e+slope)[order])
    np.testing.assert_allclose(calls[2], (e+.5*slope)[order])
    np.testing.assert_allclose(calls[3], e+.5*(slope-.001))
    np.testing.assert_allclose(calls[4], (e+.5*(slope+.001))[order])
    np.testing.assert_allclose(path.result.mo_energy, (e+slope)[order])


@pytest.mark.parametrize("tangent", [np.ones(3), [0., np.inf], [0., 1.j]])
def test_invalid_tangent_fails_before_solving(tangent):
    d = _inputs()
    nocc = d.pop("nocc")
    with pytest.raises(ValueError, match="initial_tangent"):
        gw.track_evgw(lambda _: dict(mo_energy=d["mo_energy"]), 0., .1,
                       nocc=nocc, initial_tangent=tangent)


@pytest.mark.parametrize("spin", [False, True])
def test_reuse_implicit_tangent_agrees_with_ordinary_transport(spin):
    inputs = _open_shell_inputs() if spin else _inputs()
    factors = inputs.pop("df_factors")
    options = {k: inputs.pop(k) for k in ("nocc", "nw", "max_iter", "tol")}
    options.update(ev_solver="adaptive", update_w=spin, broadening="spectral")
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted

    def prepare(t):
        return dict(inputs, df_factors=(1+t)*factors)

    def energy(t):
        return driver(**prepare(t), **options).mo_energy

    start, h = jnp.array(0.), jnp.array(1.e-4)
    levels, tangent = jax.jvp(energy, (start,), (h,))
    standard = gw.track_evgw(prepare, start, h, initial_guess=levels, **options)
    path = gw.track_evgw(prepare, start, h, initial_guess=levels, initial_tangent=tangent,
                         **options)
    assert np.max(abs(levels+tangent-path.result.mo_energy)) < np.max(abs(tangent))
    np.testing.assert_allclose(path.result.mo_energy, standard.result.mo_energy, atol=8e-11, rtol=0)
    assert path.steps[-1].accepted and path.steps[-1].return_error <= 8*options["tol"]


@pytest.mark.parametrize("tangent", [[.011, 0.], [.006, -.006]])
def test_tangent_outside_bound_or_inverting_gap_uses_normal_transport(monkeypatch, tangent):
    from gradscf.gw import tracking

    e = np.array([-.005, .005])
    def solve(*, initial_guess, **kw):
        if initial_guess is not None:
            np.testing.assert_array_equal(initial_guess, e)
        return _synthetic(e, e, [1., 1.])

    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    gw.track_evgw(lambda x: dict(mo_energy=e, mo_coeff=np.eye(2)), 0., 1., nocc=1,
                  initial_tangent=tangent)


def test_mixed_multiplet_ignores_diagonal_tangent(monkeypatch):
    from gradscf.gw import tracking

    e = np.array([-.5, .2, .2])
    def prepare(x):
        c = np.eye(3)
        if x:
            c[1:, 1:] = [[.8, -.6], [.6, .8]]
        return dict(mo_energy=e, mo_coeff=c)

    def solve(*, initial_guess, **kw):
        if initial_guess is not None:
            np.testing.assert_array_equal(initial_guess, e)
        return _synthetic(e, e, np.ones_like(e))

    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    path = gw.track_evgw(prepare, 0., 1., nocc=1, cross_overlap=lambda *_: np.eye(3),
                         initial_tangent=[0., .002, -.002])
    assert path.steps[0].accepted


def test_external_path_requires_numerical_coordinates():
    with pytest.raises(TypeError, match="host"):
        jax.jit(lambda x: gw.track_evgw(lambda _: {}, 0., x, nocc=1))(1.)


def _synthetic(e, qp, z):
    valid = jnp.ones_like(e, dtype=bool)
    return gw.GWResult(mo_energy=jnp.asarray(qp), mo_coeff=jnp.eye(len(e)), converged=True,
                       qp_weight=jnp.asarray(z), qp_residual=jnp.zeros_like(e),
                       qp_computed_mask=valid, qp_branch_valid=valid, converged_mask=valid)


def test_tracking_rejects_a_reversible_looking_hop_and_reuses_only_accepted_inputs(monkeypatch):
    from gradscf.gw import tracking

    e = np.array([-.5, .2])
    calls = []
    def solve(*, x, initial_guess, **kw):
        calls.append((float(x), initial_guess))
        # Only the reverse test exposes the wrong branch. The trial at
        # x=1 has a small shift, finite Z and zero residual at either root.
        if x == 0. and initial_guess is not None and initial_guess[1] > .205:
            return _synthetic(e, e + .03, [.9, .8])
        return _synthetic(e, e + .008*x, [.9, .8])
    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    path = gw.track_evgw(lambda x: dict(mo_energy=e, mo_coeff=np.eye(2), x=x), 0., 1., nocc=1)
    assert [(st.fraction, st.accepted) for st in path.steps] == [(1., False), (.5, True), (1., True)]
    assert path.steps[0].return_error == pytest.approx(.03)
    assert [x for x, _ in calls] == [0., 1., 0., .5, 0., 1., .5]
    np.testing.assert_allclose(calls[3][1], e)
    np.testing.assert_allclose(path.result.mo_energy, e+.008)


def test_slope_and_displacement_rejections_are_diagnostic(monkeypatch):
    from gradscf.gw import tracking

    e = np.array([-.5, .2])
    def solve(*, x, **kw):
        return _synthetic(e, e + .02*x, [1., 2.**x])
    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    prepare = lambda x: dict(mo_energy=e, mo_coeff=np.eye(2), x=x)
    with pytest.raises(gw.TrackingError) as exc:
        gw.track_evgw(prepare, 0., 1., nocc=1, max_halvings=0)
    failed, = exc.value.steps
    assert not failed.accepted and failed.max_shift == pytest.approx(.02)
    assert failed.weight_ratio == pytest.approx(2.)
    assert exc.value.fraction == 0.
    path = gw.track_evgw(prepare, 0., 1., nocc=1, max_shift=.1, check_reverse=False)
    assert not path.steps[0].accepted and np.isnan(path.steps[-1].return_error)
    assert len(path.steps) == 3


def test_moving_frames_transport_corrections_not_energies(monkeypatch):
    from gradscf.gw import tracking

    e = np.array([-.5, .2, .3, .4])
    delta = np.array([-.1, .01, .02, .03])
    ids = np.array([0, 2, 3, 1])
    def prepare(x):
        order = ids if x else np.arange(4)
        return dict(mo_energy=e[order]+x, mo_coeff=np.eye(4)[:, order], label=order)
    def solve(*, mo_energy, label, initial_guess, **kwargs):
        energies = mo_energy + delta[label]
        if initial_guess is not None:
            np.testing.assert_allclose(initial_guess, energies, atol=1.e-13, rtol=0.)
        return _synthetic(e, energies, np.ones_like(e))
    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    with pytest.raises(ValueError, match="cross_overlap"):
        gw.track_evgw(prepare, 0., .05, nocc=1)
    path = gw.track_evgw(prepare, 0., .05, nocc=1, cross_overlap=lambda a, b: np.eye(4))
    np.testing.assert_array_equal(path.permutation, ids)
    assert path.steps[0].max_shift < 1.e-14


def test_ambiguous_rotated_split_does_not_produce_a_seed(monkeypatch):
    from gradscf.gw import tracking

    e = np.array([-.4, .21, .21])
    def prepare(x):
        c = np.eye(3)
        if x:
            c[1:, 1:] = np.array([[.6, -.8], [.8, .6]])
        return dict(mo_energy=e, mo_coeff=c)
    def solve(*, initial_guess, **kwargs):
        assert initial_guess is None
        return _synthetic(e, e + [0., .02, -.02], np.ones_like(e))
    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    with pytest.raises(gw.TrackingError, match="non-scalar"):
        gw.track_evgw(prepare, 0., .1, nocc=1, max_halvings=1, cross_overlap=lambda a, b: np.eye(3))


def test_explicit_seed_never_traces_cold_branch_search(monkeypatch):
    from gradscf.gw import _adaptive

    def fail(*args, **kwargs):
        raise AssertionError("a supplied spectrum cannot trigger branch selection")

    p = dict(_inputs(), ev_solver="adaptive", broadening="spectral", update_w=False)
    base = gw.evgw_cd_restricted(**p)
    for name in ("_predictor_groups", "_on_shell_start", "_repair", "_block_mass"):
        monkeypatch.setattr(_adaptive, name, fail)
    _adaptive._predict.clear_cache()
    try:
        r = gw.evgw_cd_restricted(**p, initial_guess=base.mo_energy)
        assert r.converged and r.ev_iterations.cd_steps == 1
        np.testing.assert_array_equal(r.mo_energy, base.mo_energy)
    finally:
        _adaptive._predict.clear_cache()


def test_partial_window_transports_only_computed_rows():
    p = _inputs()
    nocc = p.pop("nocc")
    e = p.pop("mo_energy")
    def prepare(t):
        return dict(p, mo_energy=e.at[1].add(t))
    controls = {k: p.pop(k) for k in ("nw", "max_iter", "tol")}
    result = gw.track_evgw(prepare, 0., .002, nocc=nocc, orbs=[0],
                           initial_tangent=[0., -2.], **controls).result
    np.testing.assert_array_equal(result.qp_computed_mask, [True, False])
    assert result.mo_energy[1] == e[1]+.002
    assert jnp.isnan(result.qp_weight[1])


@pytest.mark.parametrize("key,value", [
    ("min_overlap", 0.), ("max_shift", np.nan), ("gap_tol", -1.),
    ("max_weight_ratio", 1.), ("max_halvings", -1), ("check_reverse", 1),
    ("continuation_steps", 1), ("drpa_rank", (1,2))])
def test_reject_invalid_controls_before_preparation(key, value):
    with pytest.raises(ValueError):
        gw.track_evgw(lambda _: pytest.fail("invalid control"), 0., .1, nocc=1, **{key: value})
