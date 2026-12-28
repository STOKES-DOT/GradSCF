"""Metric-invariant RPA dipole response of a complete positive-frequency cluster."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.solvers import EigenSolverConfig, LinearSolverConfig
from gradscf.solvers.eigen.structured_rpa import _attach_response, _response_width


def _dense_modes(a, b, count):
    """Independent positive modes normalized to X.T X - Y.T Y = I."""
    lower = np.linalg.cholesky(a - b)
    squared, modes = np.linalg.eigh(lower.T @ (a + b) @ lower)
    omega = np.sqrt(squared[:count])
    modes = modes[:, :count]
    plus = (lower @ modes) / np.sqrt(omega)
    minus = np.linalg.solve(lower.T, modes) * np.sqrt(omega)
    return omega, np.vstack([plus + minus, plus - minus]) / 2


def test_joint_rpa_dipole_response_at_degeneracy():
    # One dark partner at the anchor gives a zero RHS alongside nonzero ones.
    # The third mode uses a distinct shift in the same joint response.
    n, k = 6, 3
    a = np.diag([.8, .8, 1.35, 1.95, 2.35, 2.85])
    b = np.diag([.23, .23, -.12, .4, -.17, .32])
    rng = np.random.default_rng(123)
    da, db = rng.normal(size=(2, n, n)) * .05
    da, db = da + da.T, db + db.T
    probes = rng.normal(size=(n, 3))
    probes[1] = 0.
    omega, frame = _dense_modes(a, b, k)
    assert omega[0] == omega[1] < omega[2]
    cfg = EigenSolverConfig(nroots=k)
    linear = LinearSolverConfig(method='gmres', rtol=1e-11, restart=2*n, maxiter=5)

    def dense(p):
        e, z = _dense_modes(a + p[0]*da, b + p[1]*db, k)
        mu = (z[:n] + z[n:]).T @ probes
        return (4./3.) * (mu.T * e) @ mu

    def tensor(p, basis):
        aa, bb = a + p[0]*da, b + p[1]*db
        h = jnp.block([[aa, bb], [bb, aa]])
        z = _attach_response(lambda v: h @ v, jnp.asarray(omega), basis,
                             jnp.diag(aa), cfg, linear, jnp.array(True), joint=True)
        # The projected energy block carries intracluster couplings, including
        # first-order splitting of the degenerate pair.
        mu = (z[:n] + z[n:]).T @ probes
        return (4./3.) * mu.T @ (z.T @ h @ z) @ mu

    point = jnp.zeros(2)
    direction = jnp.array([.3, -.7])
    weights = jnp.array([[.2, .1, -.6], [.1, .9, .2], [-.6, .2, .4]])
    step = 1.e-5
    fd = np.stack([(dense(step*d) - dense(-step*d))/(2*step) for d in np.eye(2)])
    assert np.linalg.norm(fd) > 1.e-3

    @jax.jit
    def check(basis):
        fn = lambda p: tensor(p, basis)
        value, tangent = jax.jvp(fn, (point,), (direction,))
        _, pull = jax.vjp(fn, point)
        return value, tangent, pull(weights)[0], pull(jnp.zeros_like(weights))[0]

    rotation = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
    for basis in (frame, frame @ rotation):
        value, tangent, grad, zero = check(jnp.asarray(basis))
        np.testing.assert_allclose(value, dense(np.zeros(2)), atol=1.e-11, rtol=0)
        np.testing.assert_allclose(tangent, np.einsum("i,ijk->jk", direction, fd), atol=2.e-8, rtol=0)
        np.testing.assert_allclose(grad, np.einsum("jk,ijk->i", weights, fd), atol=2.e-8, rtol=0)
        np.testing.assert_allclose(grad @ direction, jnp.vdot(weights, tangent), atol=2.e-10, rtol=0)
        np.testing.assert_array_equal(zero, np.zeros(2))

def test_rpa_width_limits_parallel_work_and_keeps_direct_serial():
    small = jax.ShapeDtypeStruct((3906, 12), jnp.float64)
    large = jax.ShapeDtypeStruct((180000, 6), jnp.float64)
    assert _response_width(small, LinearSolverConfig(method='direct')) == 1
    assert _response_width(small, LinearSolverConfig(restart=32)) == 8
    assert _response_width(large, LinearSolverConfig(restart=32)) == 1


def test_tiled_rpa_shifted_adjoint_matches_serial_with_remainder(monkeypatch):
    from gradscf.solvers.eigen import structured_rpa

    n, k = 12, 9
    a = jnp.linspace(.8, 3., n)
    b = .17*jnp.ones(n)
    omega, basis = _dense_modes(np.diag(a), np.diag(b), k)
    probe = jnp.sin(.37*jnp.arange(2*n*k)).reshape(2*n, k)
    direction = jnp.cos(.23*jnp.arange(n))
    cfg = EigenSolverConfig(nroots=k)
    linear = LinearSolverConfig(restart=12, rtol=1e-10)

    def loss(t):
        def apply(v):
            x, y = jnp.split(v, 2)
            return jnp.concatenate([(a+t)*x+b*y, b*x+(a+t)*y])
        frame = _attach_response(apply, jnp.asarray(omega), jnp.asarray(basis),
                                 a+t, cfg, linear, jnp.array(True), joint=True)
        return jnp.sum(probe * frame)

    def evaluate(t):
        return jax.jvp(loss, (t,), (direction,))[1], jax.grad(loss)(t)

    tiled = jax.jit(evaluate)(jnp.zeros(n))
    monkeypatch.setattr(structured_rpa, '_response_width', lambda *_: 1)
    serial = jax.jit(lambda t: evaluate(t))(jnp.zeros(n))
    assert jnp.linalg.norm(serial[1]) > 1e-4
    for actual, expected in zip(tiled, serial):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(tiled[0], tiled[1] @ direction, rtol=1e-8, atol=1e-10)


def test_casida_and_joint_projector_respect_action_batch_limit(monkeypatch):
    from types import SimpleNamespace
    from gradscf.solvers.eigen import structured_rpa
    from gradscf.tddft.casida import _rpa_operators, solve_casida_from_tdhf_operator
    from gradscf.tools import nac

    widths = []

    def observed(*args, **kwargs):
        width = _response_width(*args, **kwargs)
        widths.append(width)
        return width

    monkeypatch.setattr(structured_rpa, "_response_width", observed)
    gaps = jnp.arange(1., 5.)[None, :]

    def action(t):
        a = jnp.diag(gaps[0]).at[0, 2].set(t).at[2, 0].set(t)

        def vind(rows):
            x, y = jnp.split(rows, 2, axis=1)
            return jnp.concatenate([x @ a, -y @ a], axis=1)

        vind.memory_plan = SimpleNamespace(batch_size=1)
        return vind

    def isolated(t):
        result = solve_casida_from_tdhf_operator(
            gaps, action(t), nstates=2, tda_gradient_mode="implicit_eigenvector",
            davidson_tol=1.e-10, eigenvector_adjoint_tol=1.e-10)
        x = result.x_amplitudes[:, 0]
        # Restricted Casida amplitudes have squared metric norm 1/2.
        return 2 * (x[:, 2] @ x[:, 0])

    def build(t):
        a, b, h = _rpa_operators(gaps, action(t))
        return nac.Operators(a, b, h=h)

    # The only first-order rotation is between modes 1 and 3.
    np.testing.assert_allclose(jax.jit(jax.grad(isolated))(0.), -.5, atol=1.e-9)
    assert widths and set(widths) == {1}
    widths.clear()
    problem = nac.Problem(jnp.array(0.), build, kind="rpa")
    out = nac.projector_jvp(problem, states=(1, 2), direction=1., probes=jnp.eye(8)[0])
    assert out.valid
    np.testing.assert_allclose(out.tangent[2], -.5, atol=1.e-9)
    assert widths and set(widths) == {1}


def test_response_limit_tracks_only_the_active_operators():
    import pytest
    from gradscf.solvers import LinearOperator
    from gradscf.solvers.eigen.structured_rpa import _response_batch_limit

    def op(width):
        return LinearOperator((3, 3), jnp.float64, lambda x: x, max_response_batch=width)

    assert _response_batch_limit(op(3), op(2).T, None) == 2
    assert _response_batch_limit(op(3), op(2), op(5)) == 5
    assert _response_batch_limit(op(None), op(None), None) is None
    for invalid in (0, -1, False, 2.5):
        with pytest.raises(ValueError, match="max_response_batch"):
            op(invalid)
