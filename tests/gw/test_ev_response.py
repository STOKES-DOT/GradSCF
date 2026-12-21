"""Selected energy columns must agree with the physical CD residual under JAX."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw._ev_response import residual_columns
from gradscf.gw._retarded import RetardedBatch
from gradscf.gw._ri_panel import prepare_ri_panel
from gradscf.gw.freq import scaled_legendre_grid
from gradscf.gw.g0w0 import _run_g0w0_residual, _run_ugw_residual, _prepare_unrestricted, _screen_unrestricted
from gradscf.gw.integrals import prepare_restricted, screen_restricted


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("update_w", [False, True])
def test_coupled_columns(spin, update_w):
    n, nw, eta = 6, 13, .005
    e = jnp.array([-.9, -.42, -.27, .18, .45, 1.21])
    c = jnp.eye(n)
    b = jnp.asarray(np.random.default_rng(15).normal(size=(7, n, n)))*.03
    b += b.swapaxes(1, 2)
    ids = tuple(range(n))
    no = (3, 2) if spin else 3
    cfg = dict(nocc=no, orbs=ids, nw=nw, retarded_config=RetardedBatch(3), max_memory=500.)
    if spin:
        ref = jnp.stack([e, e+.03])
        inp = _prepare_unrestricted(**cfg, reserved_bytes=0, mo_energy=tuple(ref), mo_coeff=(c, c),
                  df_factors=b, fock_matrix=None, density_matrix=None, hcore_matrix=None,
                  v_mf_matrix=(c, c))
        data = inp.pop("_preparation")
        driver = _run_ugw_residual
    else:
        ref = e
        cfg.update(g_orbitals=ids, screening_occupied=ids[:no], screening_virtual=ids[no:])
        data = prepare_restricted(b, c, e, **cfg, fock=c, hcore=c, density=c, v_mf=c)
        inp = dict(**cfg, mo_energy=e, mo_coeff=c, fock_matrix=c, hcore_matrix=c,
                   density_matrix=c, v_mf_matrix=c, df_factors=None)
        driver = _run_g0w0_residual
    data['plan'] = replace(data['plan'], ri_panel_size=5, frequency_batch=1, shared_own_poles=True)
    if not update_w:
        if spin:
            channels = tuple((v, t["b_ov"], 1.) for v, t in zip(ref, data["vertices"]))
            data['projected'] = _screen_unrestricted(data, tuple(ref))
        else:
            channels = ((e, data["vertices"]["b_ov"], 2.),)
            freq = scaled_legendre_grid(nw)[0]
            data['projected'] = screen_restricted(data, (e[:no], e[no:]), jnp.r_[0., freq])
        data['fixed_ri'] = prepare_ri_panel(channels, eta)

    def residual(x):
        return driver(**inp, _preparation=data, eta=eta, mo_energy_poles=x.reshape(ref.shape),
                      diff_mode='implicit', screening_energy=None if update_w else ref).ravel()

    x = ref.ravel()+jnp.linspace(-.02, .03, ref.size)
    dirs = jnp.stack([jnp.eye(x.size)[0], jnp.eye(x.size)[-1],
                      jnp.linspace(.1, -.2, x.size), jnp.ones_like(x), jnp.zeros_like(x)])
    def columns(x, axes):
        return residual_columns(x, axes, data, nocc=no, update_w=update_w,
                                eta=eta, reference=ref.ravel(), nw=nw)
    actual = jax.jit(columns)(x, dirs)
    expected = jax.jit(lambda a: jax.lax.map(
        lambda d: jax.jvp(residual, (x,), (d,))[1], a))(dirs)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=2e-11)
    np.testing.assert_array_equal(actual[-1], 0.)
    np.testing.assert_allclose(actual[-2], 1., rtol=0, atol=1e-10)
    # A simultaneous update must evaluate the actual CD equation. Only the
    # local Jacobian holds W at this iterate while differentiating G.
    from gradscf.gw._ev_response import on_shell_model
    def model(x):
        return on_shell_model(x, data, nocc=no, update_w=update_w, eta=eta,
                              reference=ref.ravel(), nw=nw)
    value, jac = jax.jit(model)(x)
    np.testing.assert_allclose(value, residual(x), rtol=1e-11, atol=1e-12)

    def frozen_w(z):
        screen = x.reshape(ref.shape) if update_w else ref
        return driver(**inp, _preparation=data, eta=eta, mo_energy_poles=z.reshape(ref.shape),
                      diff_mode='implicit', screening_energy=screen).ravel()
    exact = jax.jit(jax.jacfwd(frozen_w))(x)
    np.testing.assert_allclose(jac, exact, rtol=1e-9, atol=2e-11)
    np.testing.assert_allclose(jac.sum(1), 1., atol=1e-11, rtol=0.)
    h = 2e-6
    fd = (residual(x+h*dirs[2])-residual(x-h*dirs[2]))/(2*h)
    np.testing.assert_allclose(actual[2], fd, rtol=1e-6, atol=1e-8)


def test_exhausted_predictor_restores_the_matching_jacobian(monkeypatch):
    from gradscf.gw import _adaptive as ad

    # A deliberately poor local model makes each trial worse than its seed.
    # Restore both the energy and the local slope of the first evaluation.
    ref = jnp.array([-.5, 0., .501])
    monkeypatch.setattr(ad, "_on_shell_start", lambda x, *_: (x, 0))

    def model(x, *args):
        return 2*(x-.501)+.01, (x-.501)[:, None]

    monkeypatch.setattr(ad, "_evaluate_rows", model)
    def predict(limit, update=False):
        return ad._predict(ref, ref, ref, jnp.zeros((1, 1)), jnp.ones((1, 1)),
                           jnp.array([2]), jnp.array([1]), jnp.array([0]), jnp.array([1]),
                           jnp.array([1.]), update, .001, limit, 1e-10, 1)
    ad._predict.clear_cache()
    try:
        x, k, _, inverse, _ = predict(3)
        assert k == 3
        np.testing.assert_allclose(x, ref, rtol=0, atol=1e-14)
        np.testing.assert_allclose(inverse, jnp.eye(3), rtol=0, atol=1e-14)
        moving, *_ = predict(3, update=True)
        assert abs(float(moving[2]-ref[2])) > .01
    finally:
        ad._predict.clear_cache()


def test_unresolved_predictor_rejects_worse_step_and_recovers(monkeypatch):
    from gradscf.gw import _adaptive as ad
    from gradscf.gw._memory import GWExecutionPlan

    x = jnp.array([-.4, .5])
    data = dict(delta_v=jnp.zeros(2), plan=GWExecutionPlan(500., 0, 0, 1, 1))
    monkeypatch.setattr(ad, "_inputs", lambda *a: (None, None, jnp.array(True)))
    # The model has the wrong sign on the occupied level. The first step
    # must be rejected, then the true coupled column repairs this direction.
    bits = jnp.zeros(2, bool)
    monkeypatch.setattr(ad, "_predict", lambda *a: (x, 64, bits, jnp.diag(jnp.array([-1., 1.])), bits))
    target = x.at[0].add(.002)
    events = []

    def monitor(step, x, err, refreshed, rejected):
        jax.debug.callback(lambda value: events.append(bool(value)), rejected, ordered=True)

    def solve(budget):
        return ad.adaptive_root(lambda z: z-target, x, x, data, orbs=(0, 1), green=(0, 1),
                                occupied=(0,), virtual=(1,), nocc=1, update_w=False,
                                eta=.001, max_iter=budget, tol=1e-10, damping=.3, on_cd_step=monitor)
    trial, _, done, _, info = solve(2)
    jax.effects_barrier()
    assert events == [False, True]
    assert not done and info.cd_steps == 2
    np.testing.assert_array_equal(trial, x)
    final, norm, done, _, info = solve(12)
    assert done and norm < 1e-10
    np.testing.assert_allclose(final, target, rtol=0, atol=1e-10)


@pytest.mark.parametrize("spin", [False, True])
def test_joint_ri_refresh_preserves_implicit_response(spin, monkeypatch):
    from gradscf import gw
    from gradscf.gw import _memory, _ev_response
    from test_gw_outer_response import _inputs, _open_shell_inputs, _AD

    inp = _open_shell_inputs() if spin else _inputs()
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    e = jnp.asarray(inp["mo_energy"])
    base = inp.pop("df_factors")

    def objective(t):
        r = driver(**inp, df_factors=base*(1+t), initial_guess=e,
                   ev_solver="adaptive", update_w=spin, differentiation=_AD)
        return jnp.sum(r.mo_energy**2)

    expected = jax.jit(jax.value_and_grad(objective))(0.)
    touched = []
    actual = _ev_response.residual_columns

    def check(*args, **kwargs):
        touched.append(args[1].shape)
        return actual(*args, **kwargs)

    monkeypatch.setattr(_memory, "_ri_layout", lambda *a, **kw: (3, 4096))
    monkeypatch.setattr(_ev_response, "residual_columns", check)
    result = jax.jit(jax.value_and_grad(lambda t: objective(t)))(0.)
    assert touched
    np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-10)


def test_on_shell_trust_region_checks_actual_residual():
    from gradscf.gw._adaptive import _correct_on_shell
    x = jnp.array([-.5, .5])
    target = jnp.array([-.507, .505])
    def solve(seed):
        return _correct_on_shell(lambda z: (z-target, jnp.eye(2)), seed, 1, .001,
                                 .3, 1.e-10, 15, None)
    point, norm, inverse, count, initial = jax.jit(solve)(x)
    assert norm < 1.e-10 and count >= 4 and initial > .006
    np.testing.assert_allclose(point, target, atol=1.e-11)
    # A wrong sign in the model must not be allowed to shift the retained state.
    state = _correct_on_shell(lambda z: (z-target, -jnp.eye(2)), x, 1, .001,
                              .3, 1.e-10, 3, None)
    np.testing.assert_array_equal(state[0], x)
    assert state[1] > 1.e-10


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_fused_cold_sweep_and_implicit_parameter_derivative(monkeypatch, spin, update):
    from gradscf import gw
    from gradscf.gw import _adaptive, _memory, _ev_response
    from test_gw_outer_response import _inputs, _open_shell_inputs, _AD

    inp = _open_shell_inputs() if spin else _inputs()
    driver = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    b = inp.pop("df_factors")

    def energy(t):
        out = driver(**inp, df_factors=b*(1+t), ev_solver="adaptive", update_w=update,
                     differentiation=_AD, response_preconditioner=True)
        return jnp.sum(out.mo_energy**2)

    reference = jax.jit(jax.value_and_grad(energy))(0.)
    monkeypatch.setattr(_memory, "_ri_layout", lambda *a, **kw: (3, 4096))
    monkeypatch.setattr(_adaptive, "_stream_pairs", lambda *args: True)
    observed = []
    model = _ev_response.on_shell_model

    def count(*args, **kw):
        observed.append(kw["update_w"])
        return model(*args, **kw)

    monkeypatch.setattr(_ev_response, "on_shell_model", count)
    result = jax.jit(jax.value_and_grad(lambda t: energy(t)))(0.)
    assert observed and all(mode == update for mode in observed)
    np.testing.assert_allclose(result, reference, rtol=2e-8, atol=1e-10)


def test_stalled_moving_screen_can_recover_a_coupled_column():
    from gradscf.gw._adaptive import _correct_on_shell
    seed = jnp.array([-.5, .5])
    target = seed.at[0].add(.0004)
    # The frozen-W tangent has the wrong sign on the first level.
    def evaluate(x):
        return x-target, jnp.diag(jnp.array([-1., 1.]))

    def columns(x, axes):
        return axes

    def run(budget):
        return _correct_on_shell(evaluate, seed, 1, .001, .3, 1e-12, budget, None, columns)
    x, norm, _, _, _ = run(3)
    np.testing.assert_array_equal(x, seed)
    assert norm > 1.e-4
    x, norm, _, _, _ = run(6)
    assert norm < .0004 and float(x[0]) > seed[0]
