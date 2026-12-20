"""Detached dRPA predictors must retain the live molecular CD equation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _adaptive, _shifted_cd
from gradscf.gw._drpa import projected_spectrum, projection_bytes
from gradscf.gw._memory import GWExecutionPlan
from test_gw_outer_response import _AD
from test_qsgw_streaming import _array_shapes
from test_spin_shifted_cd import _solve


@pytest.mark.parametrize("rank", [2, 4, 7, 8, 13])
def test_galerkin_matches_moments_and_has_positive_spectral_weight(rank):
    rng = np.random.default_rng(6912)
    t, q = 21, 4
    gap = jnp.array(rng.uniform(.1, 3., t)).at[:3].set(.5)
    vertex = jnp.array(rng.normal(size=(q, t))*.3)
    reduced = projected_spectrum(gap, vertex, rank)
    w, a = reduced.omega, reduced.amplitudes
    exact = jnp.diag(gap**2) + vertex.T @ vertex
    assert a.shape == (rank, q)
    assert np.all(w > 0.) and np.all(np.diff(w) >= 0.)
    assert w[0] >= jnp.sqrt(jnp.linalg.eigvalsh(exact)[0])-1.e-12
    for nu in (0., .3, 2.):
        response = (a.T/(w*w+nu**2)) @ a
        full = vertex @ jnp.linalg.solve(exact+nu**2*jnp.eye(t), vertex.T)
        assert np.linalg.eigvalsh(full-response).min() > -2.e-12
        if rank >= q and nu == 0:
            np.testing.assert_allclose(response, full, atol=2.e-12, rtol=2.e-12)
    if rank >= 2*q:
        np.testing.assert_allclose(a.T @ a, vertex @ vertex.T, atol=2.e-12, rtol=2.e-12)


def test_dark_directions_repeated_gaps_and_invalid_inputs():
    g = jnp.full(12, .7)
    v = jnp.stack((g, jnp.zeros_like(g), -g))
    for rank in (2, 3, 7):
        w, a = projected_spectrum(g, v, rank)
        np.testing.assert_allclose((a.T/w**2) @ a,
                                   v @ jnp.linalg.solve(jnp.diag(g**2)+v.T@v, v.T),
                                   atol=5.e-12, rtol=0.)
    assert jnp.isnan(projected_spectrum(g.at[3].set(-.2), v, 4).omega).all()
    assert jnp.isnan(projected_spectrum(g, v.at[1, 1].set(jnp.nan), 4).omega).all()


def test_bodipy_projection_has_no_complete_transition_square_in_either_driver():
    q, n, no = 1184, 231, 49
    t, r = no*(n-no), 1536
    plan = GWExecutionPlan(4000., 0, 0, 1, 1, retarded_config=gw.RetardedBatch(8))
    def project(e, b, v):
        sh = dict(execution_plan=plan, channels=((e, b, 2.),), eta=.001)
        rows = dict(b_pm=v.transpose(1, 0, 2), b_mp=v.transpose(1, 0, 2))
        context, _ = _shifted_cd.prepare_cd(sh, rows, None, graphical=True, drpa_rank=r)
        assert "shifted" not in context and "reduced" in context
        data = dict(plan=plan, vertices=dict(b_ov=b, b_pm=v, b_mp=v))
        matrix, inputs, _ = _adaptive._inputs(data, e, range(n), range(n),
                                             range(no), range(no, n), drpa_rank=r)
        assert matrix is None
        omega, weights = _adaptive._screen(e, matrix, inputs, jnp.arange(no), jnp.arange(no, n), n, r)
        groups = _adaptive._predictor_groups(e, e, jnp.arange(n), no)
        poles = e + omega[:, None]*jnp.where(jnp.arange(n) < no, -1., 1.)
        score = _adaptive._block_mass(0, e, e, poles, weights, groups, .002)
        return context["reduced"].projection, weights.row(0), score

    args = [jax.ShapeDtypeStruct(shape, jnp.float64)
            for shape in ((n,), (q, no, n-no), (q, n, n))]
    graph = jax.make_jaxpr(project)(*args)
    shapes = set(_array_shapes(graph))
    assert (r, r) in shapes
    assert not shapes.intersection({(t, t), (t, n*n), (t, n, n), (n, t, n),
                                    (r, n*n), (n, r, n), (r, n, n), (r*n, r*n)})
    assert projection_bytes(t, q, r) < 8*8*t*t
    plan = GWExecutionPlan(100., 0, 0, 1, 1)
    with pytest.raises(ValueError, match="Projected dRPA"):
        jax.eval_shape(lambda *xs: project(*xs), *args)


def _molecule(x):
    rng = np.random.default_rng(78)
    b = jnp.array(rng.normal(size=(3, 6, 6))*.026)
    b = (b+b.transpose(0, 2, 1))*(1+x)
    e = jnp.array([-.91, -.52, .17, .35, .49, .73])
    return dict(mo_energy=e, mo_coeff=jnp.eye(6), nocc=2, nw=15, df_factors=b,
                hcore_matrix=jnp.diag(e), fock_matrix=jnp.diag(e),
                density_matrix=jnp.diag(jnp.array([2., 2., 0., 0., 0., 0.])),
                retarded_config=gw.RetardedBatch(3), eta=.01)


@pytest.mark.parametrize("method", ["graphical", "evgw0", "evgw"])
def test_truncated_seed_full_cd_derivative_and_reconverged_fd(method):
    def loss(x, rank):
        inputs = _molecule(x)
        if method == "graphical":
            r = gw.g0w0_cd_restricted(**inputs, drpa_rank=rank, qp_tol=1.e-11)
        else:
            r = gw.evgw_cd_restricted(**inputs, drpa_rank=rank, ev_solver="adaptive",
                update_w=method == "evgw", differentiation=_AD, max_iter=40, tol=1.e-11)
        value = jnp.linspace(-.5, .3, 6) @ r.mo_energy
        return jnp.where(r.converged, value, jnp.nan)

    f = lambda x: loss(x, 4)
    expected = jax.jit(jax.value_and_grad(lambda x: loss(x, None)))(0.)
    v, grad = jax.jit(jax.value_and_grad(f))(0.)
    assert np.isfinite([v, grad]).all()
    np.testing.assert_allclose([v, grad], expected, rtol=2.e-8, atol=2.e-10)
    tangent = jax.jit(lambda t: jax.jvp(f, (t,), (1.,))[1])(0.)
    np.testing.assert_allclose(tangent, grad, atol=2.e-10, rtol=1.e-8)
    h = 2.e-5
    solve = jax.jit(f)
    fd = (solve(h)-solve(-h))/(2*h)
    np.testing.assert_allclose(grad, fd, atol=1.e-8, rtol=2.e-6)


def test_unrestricted_graphical_uses_both_spin_responses():
    def loss(x, rank):
        result = _solve(x, drpa_rank=rank)
        return jnp.where(result.converged,
                         result.mo_energy[0, 1]-.4*result.mo_energy[1, 2], jnp.nan)

    x = jnp.zeros(6)
    value, grad = jax.jit(jax.value_and_grad(lambda t: loss(t, 3)))(x)
    ref, derivative = jax.jit(jax.value_and_grad(lambda t: loss(t, None)))(x)
    assert np.isfinite(value) and np.all(np.isfinite(grad))
    np.testing.assert_allclose(value, ref, atol=2.e-10, rtol=1.e-9)
    np.testing.assert_allclose(grad, derivative, atol=1.e-9, rtol=1.e-8)
