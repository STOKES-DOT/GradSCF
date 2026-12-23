"""Continuous Ehrenfest forces, unitary propagation and parameter gradients."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gradscf import dynamic


def test_commuting_force_and_zero_gap():
    # A constant mixture of parallel slopes has a constant mean force.
    model = dynamic.LVC(jnp.zeros((2, 2)), jnp.diag(jnp.array([.25, -.25]))[None])
    c = jnp.array([.6, .8j])
    path = dynamic.ehrenfest(model, [0.], [.1], mass=2., amplitudes=c, dt=.1, steps=20)
    assert not path.resolved[0] and np.isnan(path.populations[0]).all()
    np.testing.assert_allclose(path.momentum[:, 0], .1+.07*path.time, atol=2.e-14)
    np.testing.assert_allclose(path.energy, path.energy[0], atol=2.e-14, rtol=0.)
    np.testing.assert_allclose(abs(path.amplitudes[-1]), abs(c), atol=1.e-14)
    with pytest.raises(ValueError):
        dynamic.ehrenfest(model, [0.], [.1], mass=2., dt=.1, steps=1)


@pytest.mark.parametrize("n", [2, 3])
def test_noncommuting_kick_and_differentiable_observable(n):
    rng = np.random.default_rng(90)
    g = rng.normal(size=(2,n,n))
    g = .5*(g + g.transpose(0,2,1))
    offset = np.diag(np.arange(n)*.3)
    c = np.arange(1., n+1)
    c = c/np.linalg.norm(c)
    q, p, mass = np.array([-.2, .11]), np.array([1.2, -.1]), np.array([2., 3.])
    def simulate(k, steps=16):
        m = dynamic.LVC(offset, k*g)
        return dynamic.ehrenfest(m, q, p, amplitudes=c, mass=mass, dt=2./steps, steps=steps)

    def ode(_, y):
        q, p, a = y[:2].real, y[2:4].real, y[4:]
        h = offset + .4*np.einsum('k,kij->ij', q, g)
        force = -.4*np.einsum('i,kij,j->k', a.conj(), g, a).real
        return np.concatenate([p/mass, force, -1j*h@a])

    exact = solve_ivp(ode, (0., 2.), np.r_[q,p,c].astype(complex),
                      rtol=1.e-12, atol=1.e-13).y[:, -1]
    errors = []
    for steps in (8, 16, 32):
        path = simulate(.4, steps)
        np.testing.assert_allclose(path.populations.sum(1), 1., rtol=0., atol=2.e-13)
        final = np.r_[path.position[-1],path.momentum[-1],path.amplitudes[-1]]
        errors.append(np.linalg.norm(final-exact))
    np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 4., atol=.15)
    def loss(k):
        return simulate(k).populations[-1, 0]
    h = 1.e-5
    fd = (loss(.4+h)-loss(.4-h))/(2*h)
    assert abs(fd) > .01
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(.4), fd, atol=2.e-8, rtol=0.)
