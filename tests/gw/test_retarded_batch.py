"""Real-axis tiling on raw ordered vertices, with physical branch masks."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _retarded, qp
from gradscf.gw._memory import plan_gw


def _plan(width):
    return plan_gw(np.zeros((7, 5, 5)), np.eye(5), nocc=2, n_targets=4, n_g=5,
                   screening_shape=(2, 3), nw=3, max_memory=8,
                   retarded_config=gw.RetardedBatch(size=width))


def test_batch_capacity_and_invalid_sizes():
    for wrong in (0, -1, 2.3, True):
        with pytest.raises(ValueError, match="positive integer"):
            gw.RetardedBatch(wrong)
    kw = dict(nocc=2, n_targets=30, n_g=20, screening_shape=(2, 8), nw=12,
              retarded_config=gw.RetardedBatch(size=128))
    plan = plan_gw(np.zeros((40, 30, 30)), np.eye(30), max_memory=4., **kw)
    assert 1 <= plan.retarded_batch_size < 128 and plan.projected_residue
    assert plan.resident_bytes + plan.working_bytes <= 3_200_000
    assert plan.real_axis_config is None
    with pytest.raises(ValueError, match="budget"):
        plan_gw(np.zeros((40,30,30)), np.eye(30), max_memory=1.1, **kw)


def test_finite_broadening_rejects_two_tied_high_weight_roots():
    # A broadened scalar pole is a counterexample to a zero-width sum-rule
    # argument at finite eta. This is a mathematical model, not the CD kernel.
    eta = .01
    equation = lambda w: w - 5*eta**2*w/(w*w + eta**2)
    result = qp.solve_quasiparticle_roots(equation, jnp.zeros(1), policy="largest_weight")
    assert result.candidates.ambiguous[0] and not result.branch_valid[0]
    valid = result.candidates.valid
    np.testing.assert_allclose(jnp.sort(result.candidates.energies[valid]),
                               [-2*eta, 2*eta], atol=1e-9, rtol=0.)
    np.testing.assert_allclose(result.candidates.weights[valid], [.625, .625], atol=1e-8)


def test_equal_frequencies_use_one_factorization_and_empty_tiles_skip(monkeypatch):
    seen = []
    original = _retarded.lu_factor

    def record(v):
        jax.debug.callback(lambda t: seen.append(float(t)), v[0, 0].real, ordered=True)
        return original(v)

    monkeypatch.setattr(_retarded, "lu_factor", record)
    channels = ((jnp.array([-.6,.5]), jnp.array([[[.05]], [[.02]]]), 2.),)
    b = jnp.array([[1.], [.3]])

    @jax.jit
    def evaluate(weights):
        return _retarded.contract_poles(
            jnp.full((2, 4), .25), weights, channels, .01, 4,
            lambda p, m: b, lambda p, m, value: (b.T @ value)[0, 0])

    assert np.all(np.asarray(evaluate(jnp.zeros((2, 4)))) == 0.)
    jax.effects_barrier()
    assert not seen
    value = evaluate(jnp.array([[1., 1., 0., 0.], [0., 0., 1., 1.]]))
    jax.block_until_ready(value)
    jax.effects_barrier()
    assert len(seen) == 1 and abs(value[0]) > 1e-5


@pytest.mark.parametrize("width", [1, 3, 8])
def test_batched_cd_agrees_for_masks_equal_shifts_and_moving_channels(width):
    rng = np.random.default_rng(55)
    e = jnp.array([-1.4, -.65, .1, .6, .85])
    ov = jnp.asarray(.08*rng.normal(size=(7,2,3)))
    data = dict(b_pm=jnp.asarray(.11*rng.normal(size=(4,7,5))),
                b_mp=jnp.asarray(.09*rng.normal(size=(4,7,5))),
                wmn_p=jnp.asarray(.01*rng.normal(size=(4,3,5))),
                wmn_static=jnp.asarray(.01*rng.normal(size=(4,5))))
    plan = _plan(width)
    # The transfers to 0.1 and 0.6 include equal values at t=0, with
    # independent slopes. The last lane is inactive even at a pole.
    def fn(t, batched):
        omega = jnp.array([.4, .9, -1.25, 1.4]) + t*jnp.array([.1, -.25, .4, 0.])
        ctx = dict(mo_energy=e, channels=((e*(1+t*.009),ov*(1+t*.1),2.),),
                   eta=.014+.005*t, ef=-.25, freqs=jnp.array([.15, .4, 1.1]),
                   wts=jnp.ones(3)*.3, occupation_sign=jnp.sign(e+.25),
                   execution_plan=plan if batched else replace(plan,retarded_config=None))
        x = dict(data,b_pm=data["b_pm"]*(1+.08*t), b_mp=data["b_mp"]*(1-.04*t))
        sig = qp.sigma_cd_batch(omega, ctx, x, active=jnp.array([1,1,1,0],bool))
        return sig.real + .24*sig.imag

    def measure(t, batched):
        f = lambda v: fn(v, batched)
        g = lambda v: jnp.arange(1.,5.) @ f(v)
        return jax.jvp(f, (t,), (jnp.ones_like(t),)), jax.jvp(jax.grad(g), (t,), (jnp.ones_like(t),))

    run = jax.jit(measure, static_argnums=1)
    value = run(0.,True)
    reference = run(0.,False)
    for a,b in zip(jax.tree.leaves(value),jax.tree.leaves(reference)):
        np.testing.assert_allclose(a, b, atol=1e-10,rtol=1e-8)
    assert value[0][0][-1] == 0
    h=1.e-5
    np.testing.assert_allclose(value[0][1],(fn(h,True)-fn(-h,True))/(2*h),atol=1e-9,rtol=2.e-6)


@pytest.mark.parametrize("method", ["g0w0", "evgw"])
def test_full_ri_driver_with_batched_roots_and_implicit_response(method):
    from gradscf.scf.autodiff import SCFDifferentiationConfig

    b = jnp.asarray(np.random.default_rng(716).normal(size=(5, 4, 4)) * .027)
    e = jnp.array([-.84, -.47, .29, .75])
    direction = jnp.array([.1, .05, -.04, .07])

    def run(t, batch):
        inputs = dict(mo_energy=e + t*direction, mo_coeff=jnp.eye(4), nocc=2,
                      df_factors=(b + b.swapaxes(1, 2)) * (1 + .1*t),
                      fock_matrix=jnp.diag(e), hcore_matrix=jnp.diag(e),
                      density_matrix=jnp.diag(jnp.array([2., 2., 0., 0.])),
                      nw=10, eta=.013, retarded_config=batch)
        if method == "g0w0":
            result = gw.g0w0_cd_restricted(
                **inputs, qp_tol=1e-10, qp_solver="newton", qp_policy="largest_weight",
                qp_scan=gw.QPScan(adaptive=True, points=None))
        else:
            result = gw.evgw_cd_restricted(
                **inputs, max_iter=50, tol=1e-10, diis_space=6,
                differentiation=SCFDifferentiationConfig(tolerance=1e-10),
                response_preconditioner=True)
        return direction @ result.mo_energy, result.converged

    fn = jax.jit(jax.value_and_grad(run, has_aux=True), static_argnums=1)
    (value, ok), grad = fn(0., gw.RetardedBatch(3))
    (baseline, valid), reference = fn(0., None)
    assert ok and valid
    np.testing.assert_allclose(value, baseline, rtol=0., atol=1e-10)
    np.testing.assert_allclose(grad, reference, rtol=1e-7, atol=1e-10)
    f = jax.jit(lambda t: run(t, None)[0])
    step = 1.e-4
    np.testing.assert_allclose(grad, (f(step)-f(-step))/(2*step), rtol=1e-6, atol=1e-8)
