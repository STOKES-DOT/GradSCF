"""Collinear molecular response for distorted H3 doublet, STO-3G in Bohr."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, dft, gto, gw, scf
from gradscf_tools.gw_response import MolecularGW


@pytest.fixture(scope="module")
def h3():
    return gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", basis="sto-3g",
                 unit="Bohr", spin=1, cart=True)


@pytest.fixture(scope="module")
def uhf(h3):
    return scf.UHF(h3, conv_tol=1.e-12, max_cycle=120).run()


@pytest.mark.parametrize("method,auxbasis,options", [
    ("g0w0", None, {}), ("g0w0", "weigend", {}),
    ("evgw0", "weigend", {}), ("evgw", "weigend", {}),
    ("evgw0", "weigend", dict(ev_solver="adaptive", broadening="spectral"))])
def test_doublet_spectrum_and_optical_response(uhf, method, auxbasis, options, monkeypatch):
    from gradscf_tools import gw_response
    cfg = dict(method=method, eta=.001, nw=24, max_cycle=100,
               conv_tol=1.e-10, damp=.3, retarded_config=gw.RetardedBatch(4), **options)
    ref = gw.UGW(uhf, **cfg)
    if auxbasis:
        ref.density_fit(auxbasis)
    ref.run()
    assert ref.converged
    model = MolecularGW(uhf, **cfg, auxbasis=auxbasis)
    assert model.nocc == (2, 1)
    def repeated(*args, **kwargs):
        raise AssertionError("BSE must reuse both already transformed spin vertices")
    monkeypatch.setattr(gw_response, "_mo_factors", repeated)
    r = model.coordinates
    config = bse.BSEConfig(singlet=None, nroots=1, solver="dense", tda=True)
    def values(x):
        q, state, op, space = model.optical(x, config=config)
        assert isinstance(space, bse.SpinBSESpace)
        return jnp.concatenate([q.mo_energy.ravel(), state.excitation_energies,
                                bse.oscillator_strengths(state, op, space)])
    evaluate = jax.jit(values)
    y = evaluate(r)
    assert jnp.isfinite(y).all()
    np.testing.assert_allclose(y[:6].reshape(2,3), ref.mo_energy, atol=2.e-8, rtol=0.)
    assert not np.allclose(y[:3], y[3:6])
    if method == "g0w0" or options.get("broadening") == "spectral":
        direction = jnp.zeros_like(r).at[2,0].set(1.)
        tangent = jax.jit(lambda x: jax.jvp(values, (x,), (direction,))[1])(r)
        step = 1.e-4
        finite = (evaluate(r+step*direction)-evaluate(r-step*direction))/(2*step)
        np.testing.assert_allclose(tangent, finite, atol=3.e-6, rtol=3.e-5)
        w = jnp.linspace(-.3, .5, len(y))
        g = jax.jit(jax.grad(lambda x: w @ values(x)))(r)
        np.testing.assert_allclose(jnp.vdot(g, direction), w @ tangent, atol=1.e-8, rtol=1.e-6)
        np.testing.assert_allclose(g.sum(axis=0), 0., atol=1.e-8)


def test_uks_doublet_qp_geometry_and_spin_guards(h3):
    mf = dft.UKS(h3, xc="pbe", grids_level=0, conv_tol=1.e-12, max_cycle=120).run()
    assert mf.converged
    with pytest.raises(NotImplementedError, match="UGW"):
        MolecularGW(mf, method="qsgw")
    with pytest.raises(NotImplementedError, match="windows"):
        MolecularGW(mf, g_orbitals=(0,))
    model = MolecularGW(mf, nw=24, eta=.001, auxbasis="weigend")
    r = model.coordinates
    direction = jnp.zeros_like(r).at[1,2].set(1.)
    def loss(x):
        q = model(x)
        return q.mo_energy[0,1]-.4*q.mo_energy[1,0]
    f = jax.jit(loss)
    step = 1.e-4
    fd = (f(r+step*direction)-f(r-step*direction))/(2*step)
    tangent = jax.jit(lambda x: jax.jvp(loss, (x,), (direction,))[1])(r)
    assert jnp.isfinite(fd) and jnp.abs(fd) > 1.e-5
    np.testing.assert_allclose(tangent, fd, atol=2.e-6, rtol=3.e-5)


@pytest.mark.parametrize("auxbasis", [None, "weigend"])
def test_doublet_ht_uses_spin_dipoles_and_moving_centers(uhf, auxbasis):
    model = MolecularGW(uhf, nw=24, eta=.001, auxbasis=auxbasis)
    r = model.coordinates
    config = bse.BSEConfig(singlet=None, tda=False, nroots=1, solver="dense")
    direction = jnp.zeros_like(r).at[2, 0].set(1.)
    axis = jnp.array([[.3, -.1, .8]])
    @jax.jit
    def moment(r):
        _, state, position, space = model.optical(r, config=config)
        return bse.transition_dipoles(state, position, space)[0]
    q, state, mu, grad = jax.jit(lambda x: model.transition_dipole_response(
        x, config=config, cotangents=axis))(r)
    assert q.converged and state.response_valid.all()
    assert grad.shape == (1, 3, 3)
    h = 1.e-4
    plus, minus = moment(r+h*direction), moment(r-h*direction)
    fd = axis @ (plus*jnp.sign(plus@mu)-minus*jnp.sign(minus@mu))/(2*h)
    assert jnp.linalg.norm(fd) > 1.e-5
    np.testing.assert_allclose(jnp.vdot(grad[0], direction), fd[0], atol=3.e-6, rtol=3.e-5)
