"""The warm spectral corrector must retain the actual finite contour grid."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _adaptive
from gradscf.gw.freq import scaled_legendre_grid
from gradscf.gw.poles import contour_frame, contour_contraction
from test_gw_outer_response import _inputs, _open_shell_inputs, _AD


@pytest.mark.parametrize("repeated", [True, False])
@pytest.mark.parametrize("blocks", [1, 2])
def test_discrete_contour_and_action_against_direct_inverse(repeated, blocks):
    # Two coincident eigenvalues at t=0 with non-diagonal perturbations.
    nu, wt = scaled_legendre_grid(5, x0=.17)
    nu, wt = nu*1.2, wt*1.2
    sign = jnp.array([-1., 1., -1., 1.])
    pair = jnp.array([[.16, .03, .02, -.05], [.04, -.12, .14, .01]])
    interaction = jnp.eye(2)*.04 if repeated else jnp.array([[.04, .012], [.012, .06]])

    def evaluate(t, reference=False):
        d = jnp.array([1.2+t, 1.2-.4*t])
        v = interaction + t*jnp.array([[.1, .3], [.3, -.2]])
        b = pair*(1.+t)
        z = jnp.array([0., 1.26, -.24, 1.277])+.002j*sign + .07*t
        if not reference:
            return contour_contraction(contour_frame(d, v, b, (nu, wt)), z, sign, blocks)

        scale = 2*jnp.sqrt(d)
        m = jnp.diag(d**2)+scale[:, None]*v*scale
        c = scale[:, None]*b
        def wc(freq, x):
            return x @ jnp.linalg.solve(freq**2*jnp.eye(2)-m, x)
        real = jax.vmap(wc, (0, 1))(z, c)
        imag = jax.vmap(lambda f: jax.vmap(wc, (None, 1))(1j*f, c))(nu)
        k = (wt[:, None]/jnp.pi)*z/(nu[:, None]**2+z**2)
        return sign*.5*real - (k*(imag-real)).sum(0)

    def test_pair(reference):
        return jax.jvp(lambda t: evaluate(t, reference), (0.,), (1.,))
    direct, result = test_pair(True), jax.jit(lambda: test_pair(False))()
    for a, b in zip(result, direct):
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, b, rtol=3e-11, atol=2e-11)


@pytest.mark.parametrize("spin,update,four", [
    (False, False, False), (True, True, False), (False, True, True), (True, False, True),
])
def test_warm_equation_matches_original_contour_and_preserves_response(monkeypatch, spin, update, four):
    data = _open_shell_inputs() if spin else _inputs()
    factors = data.pop("df_factors")
    solver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    data.update(ev_solver="adaptive", broadening="spectral", eta=.005, nw=6,
                update_w=update, differentiation=_AD, response_preconditioner=True)
    seed = jnp.asarray(data["mo_energy"]) + .002
    if spin:
        data["orbs"] = (2, 0)  # Keep the middle orbital frozen in both spins.

    def run(t, trial):
        b = factors*(1+t)
        inputs = dict(eri=jnp.einsum("Qij,Qkl->ijkl", b, b)) if four else dict(df_factors=b)
        r = solver(**data, **inputs, initial_guess=seed, _tracking_trial=trial)
        assert r.ev_iterations is not None
        return r.mo_energy, r.qp_weight, r.ev_iterations.initial_cd_residual

    original = _adaptive._contour_blocks
    seen = []
    def selected(*args):
        seen.append(original(*args))
        return seen[-1]
    monkeypatch.setattr(_adaptive, "_contour_blocks", selected)
    def evaluate(trial):
        return jax.jit(lambda x: jax.jvp(lambda t: run(t, trial), (x,), (1.,)))(0.)

    baseline, expected = evaluate(False)
    assert not seen
    result, response = evaluate(True)
    assert seen and all(seen)
    for a, b in zip(result, baseline):
        np.testing.assert_allclose(a, b, atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(response[0], expected[0], atol=1.e-9, rtol=1.e-8)
    if spin:
        assert jnp.isnan(result[1][:, 1]).all()
    assert jnp.all(jnp.isfinite(response[0]))


def test_large_or_streamed_frame_uses_original_equation():
    # Static rejection must happen without allocating transition-square arrays.
    a = jax.ShapeDtypeStruct((513, 514), jnp.float64)
    assert not _adaptive._contour_blocks({}, None, a, a)
    assert not _adaptive._contour_blocks({}, None, a, (a, a))
    assert not _adaptive._contour_blocks({}, None, None, (a, a))


def test_reserve_memory_before_selecting_pair_blocks(monkeypatch):
    from types import SimpleNamespace

    plan = SimpleNamespace(max_memory=1000., resident_bytes=0, working_bytes=0)
    data = dict(plan=plan, grid=scaled_legendre_grid(100))
    x = jnp.zeros(56)
    pair = jax.ShapeDtypeStruct((318, 1568), jnp.float64)
    matrix = jax.ShapeDtypeStruct((318, 318), jnp.float64)
    monkeypatch.setattr(_adaptive, "workspace_bytes", lambda *a, **kw: 1000 << 20)
    assert _adaptive._contour_blocks(data, x, matrix, pair) == 2
    plan.working_bytes = 950 << 20
    assert _adaptive._contour_blocks(data, x, matrix, pair) == 0


@pytest.mark.parametrize("reverse,mode,expected", [
    (True, "spectral", [False, True, True]),
    (False, "spectral", [False, False]),
    (True, "cd", [False, False, False]),
])
def test_only_guarded_trials_use_the_shared_frame(monkeypatch, reverse, mode, expected):
    from gradscf.gw import tracking

    e = jnp.array([-.3, .2])
    calls = []
    def solve(*, initial_guess, _tracking_trial=False, **kwargs):
        calls.append(_tracking_trial)
        valid = jnp.ones_like(e, dtype=bool)
        return gw.GWResult(mo_energy=e, mo_coeff=jnp.eye(2), converged=True,
                           qp_weight=jnp.ones_like(e), qp_residual=jnp.zeros_like(e),
                           qp_computed_mask=valid, converged_mask=valid)

    monkeypatch.setattr(tracking, "_compiled_ev", solve)
    gw.track_evgw(lambda _: dict(mo_energy=e, mo_coeff=jnp.eye(2)), 0., 1.,
                  initial_guess=e, nocc=1, check_reverse=reverse, broadening=mode)
    assert calls == expected


@pytest.mark.parametrize("budget_mib,blocks", [(95, 4), (85, 8)])
def test_tighter_panel_budgets_preserve_values_and_linearization(monkeypatch, budget_mib, blocks):
    from types import SimpleNamespace

    plan = SimpleNamespace(max_memory=1000., resident_bytes=0, working_bytes=0)
    data = dict(plan=plan, grid=scaled_legendre_grid(100))
    pair = jax.ShapeDtypeStruct((318, 1568), jnp.float64)
    matrix = jax.ShapeDtypeStruct((318, 318), jnp.float64)
    monkeypatch.setattr(_adaptive, "workspace_bytes", lambda *a, **kw: budget_mib << 20)
    selected = _adaptive._contour_blocks(data, jnp.zeros(56), matrix, pair)
    assert selected == blocks

    def contract(t, count):
        gaps = jnp.array([1.1+t, 1.2-t])
        v = jnp.array([[.1, .03], [.03, .08]])
        b = jnp.arange(32).reshape(2, 16)*.003
        sign = jnp.tile(jnp.array([-1., 1.]), 8)
        z = jnp.linspace(-1.5, 1.5, 16) + t + .002j*sign
        frame = contour_frame(gaps, v, b, data["grid"])
        return contour_contraction(frame, z, sign, count)

    def evaluate(count):
        return jax.jvp(lambda t: contract(t, count), (0.,), (1.,))

    for actual, expected in zip(evaluate(selected), evaluate(1)):
        np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=1.e-11)
