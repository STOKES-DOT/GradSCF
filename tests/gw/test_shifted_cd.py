"""Shared real-frame solves preserve the full complex CD equation and its AD."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw._shifted_cd import ShiftedCD, _refine, prepare_shifts, shifted_action
from gradscf.gw._memory import GWExecutionPlan
from gradscf.gw._retarded import _panel_action
from gradscf.gw.conventional import retarded_action
from gradscf.solvers import LinearSolverConfig


def context(t, four, limit=100., spin=False):
    rng = np.random.default_rng(314)
    b = jnp.asarray(rng.normal(size=(6, 4))*.14)*(1+t)
    l, r = (jnp.asarray(rng.normal(size=(3, 6, 1))) for _ in range(2))
    gap = jnp.array([.6, .6, .82, 1.1])+t*jnp.array([.02, -.04, .01, .07])
    plan = GWExecutionPlan(limit, 0, 0, 1, 1, retarded_config=gw.RetardedBatch(2))
    shared = dict(execution_plan=plan, eta=.003+.04*t)
    if four:
        shared['transition'] = dict(gap=gap, matrix=b.T@b)
        stacked = dict(c_left=b.T@l, c_right=b.T@r)
    else:
        def channel(block, s):
            return (jnp.concatenate((jnp.zeros(1), gap[block])), b[:, None, block], s)
        shared["channels"] = ((channel(slice(2), 1.), channel(slice(2, None), 1.))
                              if spin else (channel(slice(None), 2.),))
        stacked = dict(b_pm=l, b_mp=r)
    return shared, stacked


@pytest.mark.parametrize("four,spin", [(False, False), (False, True), (True, False)])
def test_shared_shifts_repeated_frequencies_ordered_vertices_and_ad(four, spin):
    def values(t, direct):
        sh, rows = context(t, four, spin=spin)
        f = jnp.array([.7, .7, 1.3]) + t*jnp.array([.13, -.17, .09])
        if not direct:
            sh, rows = prepare_shifts(sh, rows, None)
            left = rows['shift_left']
            y = shifted_action(sh['shifted'], f, rows['shift_right'], sh['eta'])
        elif four:
            left = rows['c_left']
            y = retarded_action(f, rows["c_right"], sh["transition"], sh["eta"],
                                LinearSolverConfig(method="direct", rtol=1e-11, atol=1e-13))
        else:
            left = rows['b_pm']
            y = _panel_action(f, rows['b_mp'], sh['channels'], sh['eta'])
        return jnp.sum(left*y, axis=(1, 2))

    def measure(direct):
        fn = lambda t: values(t, direct)
        loss = lambda t: jnp.real(fn(t) @ jnp.array([1.j, -.5, .2j]))
        return (*jax.jvp(fn, (0.,), (1.,)), jax.grad(loss)(0.), jax.jvp(
            jax.grad(loss), (0.,), (1.,))[1])
    for got, expected in zip(jax.jit(lambda: measure(False))(), jax.jit(lambda: measure(True))()):
        np.testing.assert_allclose(got, expected, rtol=2.e-8, atol=1.e-9)


def test_only_failed_shift_columns_need_lu_and_singular_solves_fail():
    # Column 0 is decoupled. The second has a bad diagonal preconditioner.
    a = jnp.array([[2., 0., 0.], [0., 1., .8], [0., .8, 1.]], dtype=jnp.complex128)
    state = ShiftedCD(jnp.diag(a).real, jnp.eye(3), a, jnp.diag(a))
    w = jnp.array([.2, .99])
    rhs = jnp.eye(3, dtype=a.dtype)[:, :2]
    z = (w+.001j)**2
    _, ok = _refine(lambda x: a@x-z*x, rhs, state.vectors,
                    state.diagonal[:, None]-z, rtol=1e-11, atol=1e-13, steps=10)
    np.testing.assert_array_equal(ok, [True, False])
    x = -shifted_action(state, w, rhs.T[..., None], .001)[..., 0].T
    np.testing.assert_allclose(a@x-z*x, rhs, atol=1.e-12, rtol=1.e-11)
    singular = state._replace(matrix=jnp.eye(3, dtype=a.dtype), diagonal=jnp.ones(3))
    assert jnp.isnan(shifted_action(singular, jnp.ones(2), rhs.T[..., None], 0.)).all()


def test_insufficient_extra_memory_keeps_original_cd_backend():
    sh, rows = context(0., False, limit=.1)
    same, vertices = prepare_shifts(sh, rows, None)
    assert same is sh and vertices is rows
