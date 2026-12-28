"""First-order couplings in models with known eigenframes and moving orbitals."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.solvers import EigenSolverConfig, LinearOperator
from gradscf.tools import nac


DENSE = EigenSolverConfig(method="dense", atol=1e-11)


def rotation(t):
    c, s = jnp.cos(t), jnp.sin(t)
    return jnp.array([[c, -s], [s, c]])


def rotating(*, full=False, degenerate=False, slope=1., first_order=True):
    # Rotate the eigenvectors in the moving virtual frame, and rotate that
    # frame again with respect to the laboratory. The two angles add.
    def build(r):
        x, y = r
        u = rotation(slope*x)
        e = jnp.array([1., 1. if degenerate else 1.7])
        a = (u*e) @ u.T
        b = None
        if full:
            # Nontrivial RPA metric. The two modes have distinct squeezes.
            f = jnp.array([.2, -.3])
            a = (u*(e*jnp.cosh(2*f))) @ u.T
            b = (u*(e*jnp.sinh(2*f))) @ u.T
        m = jnp.eye(3).at[1:, 1:].set(rotation(y))
        return nac.Operators(a, b, nac.orbital_transport(m, nocc=1))
    return nac.Problem(jnp.zeros(2), build, kind="rpa" if full else "tda",
                       first_order=first_order)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("method", ["dense", "davidson"])
def test_rotation_and_metric(full, method):
    p = rotating(full=full)
    solver = EigenSolverConfig(method=method)
    d = nac.coupling(p, states=(1, 2), solver=solver)
    assert d.valid
    np.testing.assert_allclose(np.abs(d.vector), np.cosh(.5) if full else 1., atol=1e-10)
    np.testing.assert_allclose(d.vector[0], d.vector[1], atol=1e-10)
    np.testing.assert_allclose(d.weighted, .7*d.vector, atol=1e-10)
    np.testing.assert_allclose(nac.coupling(p, states=(2, 1), solver=solver).vector, -d.vector)
    v = jnp.array([.3, -.8])
    directional = nac.directional(p, states=(1, 2), direction=v, solver=solver)
    np.testing.assert_allclose(directional, d.vector @ v, atol=1e-10)


@pytest.mark.parametrize("full", [False, True])
def test_degenerate_pair_and_cluster(full):
    p = rotating(full=full, degenerate=True)
    out = nac.coupling(p, states=(1, 2), solver=DENSE)
    assert not out.valid and np.isnan(out.vector).all()
    assert not nac.subspace(p, states=(1,), solver=DENSE).valid
    group = nac.subspace(p, states=(1, 2), solver=DENSE)
    assert group.valid
    np.testing.assert_allclose(group.projected_derivative, 0., atol=1e-11)


def test_moving_orbitals_cis_and_spin():
    def build(r):
        s = jnp.eye(3).at[:2,:2].set(rotation(r[0]))
        return nac.Operators(jnp.diag(jnp.array([.7, .9])),
                             transport=nac.orbital_transport(s, nocc=1))
    problem = nac.Problem(jnp.zeros(1), build, kind="cis", ground=True)
    data = nac.couplings(problem, states=(0, 1, 2), solver=DENSE)
    np.testing.assert_allclose(abs(data.vectors[0,1,0]), np.sqrt(2))
    np.testing.assert_allclose(data.vectors[0,2], 0.)
    np.testing.assert_allclose(data.vectors, -data.vectors.swapaxes(0,1))
    np.testing.assert_allclose(data.weighted, data.weighted.swapaxes(0,1))
    with pytest.raises(ValueError):
        nac.coupling(rotating(full=True), states=(0, 1))
    with pytest.raises(ValueError):
        nac.coupling(problem, states=(1, 1))


def test_matrix_free_and_guard():
    n = 64
    calls = []
    def build(t):
        calls.append(1)
        e = jnp.arange(1., n+1).at[2].set(2.)
        def apply(v):
            assert v.ndim == 1 or v.shape[1] <= 16
            return (v.T*e).T + t[0]*v
        return nac.Operators(LinearOperator((n,n), e.dtype, apply, diagonal=e, matmat=apply))
    p = nac.Problem(jnp.zeros(1), build)
    cfg = EigenSolverConfig(max_subspace=16, max_dense=1)
    d = nac.coupling(p, states=(1, 2), solver=cfg)
    assert not d.valid and np.isnan(d.vector).all()
    assert len(calls) == 1
    g = nac.subspace(p, states=(2, 3), solver=cfg)
    assert g.valid
    np.testing.assert_allclose(g.projected_derivative[..., 0], np.eye(2), atol=1e-9)
    np.testing.assert_allclose(g.external_gap, 1., atol=1e-9)


def test_mixed_ad_including_rotating_eigenframe():
    def coupling(t):
        def build(r):
            u = rotation(t + t**2*r[0])
            return nac.Operators((u*jnp.array([1., 2.])) @ u.T)
        p = nac.Problem(jnp.zeros(1), build, first_order=False)
        return nac.coupling(p, states=(1,2), solver=DENSE).vector[0]**2
    np.testing.assert_allclose(jax.jit(jax.grad(coupling))(.35), 4*.35**3, atol=1.e-10)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("method", ["dense", "davidson"])
def test_projector_motion_includes_external_and_negative_modes(full, method):
    """An exact doublet rotates into root 3. The RPA X/Y ratio also changes."""
    probe = jnp.arange(6 if full else 3, dtype=float)[:, None] + .4
    def exact(t):
        u = jnp.eye(3).at[1:,1:].set(rotation(t))
        s = jnp.array([.13 + t, -.2, .08])
        return u, s

    def model(t):
        u, s = exact(t)
        levels = jnp.array([1., 1., 2.4])
        if not full:
            return nac.Operators((u*levels) @ u.T)
        return nac.Operators((u*(levels*jnp.cosh(2*s))) @ u.T,
                             (u*(levels*jnp.sinh(2*s))) @ u.T)

    def reference(t):
        u, s = exact(t)
        right, left = (jnp.vstack((u*jnp.cosh(s), sign*u*jnp.sinh(s)))
                       for sign in (-1, 1)) if full else (u, u)
        return right[:, :2] @ (left[:, :2].T @ probe)

    t = jnp.array(.14)
    prob = nac.Problem(t, model, kind="rpa" if full else "tda")
    out = nac.projector_jvp(prob, states=(1, 2), direction=1., probes=probe,
                            solver=EigenSolverConfig(method=method, atol=1e-11))
    assert out.valid
    np.testing.assert_allclose(out.projection, reference(t), atol=2.e-10)
    np.testing.assert_allclose(out.tangent, jax.jacfwd(reference)(t), atol=2.e-9)


def test_recycle_lower_mode_without_projecting_it_out_of_the_response(monkeypatch):
    """An exactly degenerate doublet can rotate into the lower state."""
    observed = []
    attach = nac._attach_response

    def record(*args, **kwargs):
        observed.append(kwargs["recycle"][0].size)
        return attach(*args, **kwargs)

    monkeypatch.setattr(nac, "_attach_response", record)
    probe = jnp.arange(8.)[:, None] + .3
    levels = jnp.array([.55, .96, .96, 1.5])
    s = jnp.array([.12, .1, -.08, .13])

    def axes(t):
        return jnp.eye(4).at[:2, :2].set(rotation(t))

    def model(t):
        u = axes(t)
        return nac.Operators((u * (levels * jnp.cosh(2*s))) @ u.T,
                             (u * (levels * jnp.sinh(2*s))) @ u.T)

    def reference(t):
        u = axes(t)
        z = jnp.vstack((u * jnp.cosh(s), -u * jnp.sinh(s)))[:, 1:3]
        return z @ (z.T @ (probe * jnp.repeat(jnp.array([1., -1.]), 4)[:, None]))

    t = jnp.asarray(.16)
    out = nac.projector_jvp(nac.Problem(t, model, kind="rpa"), states=(2, 3),
                            probes=probe, direction=1., solver=EigenSolverConfig(atol=1.e-11))
    assert out.valid and observed == [1]
    np.testing.assert_allclose(out.projection, reference(t), atol=1.e-10)
    np.testing.assert_allclose(out.tangent, jax.jacfwd(reference)(t), atol=1.e-9)


def test_reject_unstable_and_invalid_inputs():
    bad = nac.Problem(jnp.zeros(1), lambda x: nac.Operators(jnp.eye(2), jnp.eye(2)*2), kind="rpa")
    out = nac.coupling(bad, states=(1, 2), solver=DENSE)
    assert not out.valid and np.isnan(out.vector).all()
    with pytest.raises(ValueError, match="batch_size"):
        nac.couplings(rotating(), states=(1, 2), batch_size=-1)
    with pytest.raises(NotImplementedError, match="Nested"):
        jax.grad(lambda s: nac.coupling(rotating(slope=s), states=(1, 2), solver=DENSE).vector[0])(1.)


def test_gauge_cancellation_and_batched_pullbacks():
    # A change of virtual frame alone leaves the laboratory states invariant.
    def build(t):
        v = jnp.eye(3).at[1:, 1:].set(rotation(t[0]))
        op = v.T @ jnp.diag(jnp.array([1., 1.6, 2.])) @ v
        m = jnp.eye(4).at[1:, 1:].set(v)
        return nac.Operators(op, transport=nac.orbital_transport(m, nocc=1))
    p = nac.Problem(jnp.zeros(1), build)
    out = nac.couplings(p, states=(3, 1, 2), solver=DENSE, batch_size=2)
    assert out.valid.all()
    np.testing.assert_allclose(out.vectors, 0., atol=1e-13)


@pytest.mark.parametrize("full", [True, False])
def test_degenerate_splitting_is_a_block_observable(full):
    # Two equal levels split linearly. The physical first-order slopes are
    # the eigenvalues of the projected derivative in any orthonormal frame.
    perturb = jnp.array([[.2, -.35], [-.35, -.2]])
    def build(t):
        a = jnp.eye(2)*1.25 + t*perturb
        return nac.Operators(a, jnp.eye(2)*.75 if full else None)
    p = nac.Problem(jnp.array(0.), build, kind="rpa" if full else "tda")
    block = nac.subspace(p, states=(1, 2), solver=DENSE)
    assert block.valid
    expected = np.linalg.eigvalsh(perturb) * (1.25 if full else 1.)
    np.testing.assert_allclose(np.linalg.eigvalsh(block.projected_derivative), expected, atol=1e-10)
