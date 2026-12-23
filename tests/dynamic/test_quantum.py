"""Multimode split-operator propagation in atomic units, CPU FP64."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.dynamic.quantum import wavepacket


class Packet(NamedTuple):
    position: tuple = (-.5, .1)
    momentum: tuple = (2., -.5)
    sigma: tuple = (.2, .26)


class Model(NamedTuple):
    slope: float = 0.
    coupling: float = .15

    def hamiltonian(self, q):
        a = self.slope*q[..., 0] + .2
        b = self.slope*q[..., 1] + self.coupling
        return jnp.stack((a, b, b, -a), axis=-1).reshape(q.shape[:-1] + (2, 2))


@pytest.mark.parametrize("state", (0, 1))
def test_free_gaussian_population_energy_and_ad(state):
    packet = Packet()
    mass = np.array((7., 10.))
    def run(p):
        return wavepacket(Model(), packet._replace(momentum=p), mass=mass, dt=.03,
                          steps=5, grid_size=64, half_width=2.5, initial_state=state)
    p = jnp.asarray(packet.momentum)
    result = run(p)
    e = (2*state-1)*.25 + np.sum((p**2 + .25/np.square(packet.sigma))/(2*mass))
    np.testing.assert_allclose(result.time, np.arange(6)*.03)
    np.testing.assert_allclose(result.populations[:, state], 1., atol=1.e-12, rtol=0)
    np.testing.assert_allclose(result.norm, 1., atol=1.e-12, rtol=0)
    np.testing.assert_allclose(result.energy, e, atol=1.e-11, rtol=0)
    assert max(result.edge_probability) < 1.e-12
    assert max(result.momentum_edge_probability) < 1.e-12
    grad = jax.jit(jax.grad(lambda p: run(p).energy[-1]))(p)
    np.testing.assert_allclose(grad, p/mass, atol=1.e-11, rtol=0)


def test_noncommuting_split_has_second_order_error_against_same_grid():
    # Directly exponentiate the discrete coupled Hamiltonian on a tiny grid.
    n, mass, end = 12, 4., 1.2
    q = np.arange(n)*(4./n) - 2. + 2./n
    k = 2*np.pi*np.fft.fftfreq(n, d=4./n)
    t = np.fft.ifft(k[:, None]**2 * np.fft.fft(np.eye(n), axis=0), axis=0).real/(2*mass)
    t2 = np.kron(t, np.eye(n)) + np.kron(np.eye(n), t)
    r = np.stack(np.meshgrid(q, q, indexing="ij"), axis=-1).reshape(-1, 2)
    model = Model(.4, .28)
    h = np.asarray(model.hamiltonian(r))
    htotal = np.kron(t2, np.eye(2))
    idx = np.arange(n*n)
    htotal.reshape(n*n, 2, n*n, 2)[idx, :, idx, :] += h
    packet = Packet(sigma=(.45, .37))
    u = np.linalg.eigh(h)[1][:, :, 1]
    ref = np.linalg.eigh(model.hamiltonian(np.asarray(packet.position)))[1][:, 1]
    u *= np.where(u @ ref < 0., -1., 1.)[:, None]
    x = r - packet.position
    psi = np.exp(-.25*np.sum((x/packet.sigma)**2, axis=1) + 1j*x@packet.momentum)[:, None]*u
    w, v = np.linalg.eigh(htotal)
    final = v @ (np.exp(-1j*end*w)*(v.T@psi.ravel()))/np.linalg.norm(psi)
    exact = np.sum(abs(np.sum(u*final.reshape(-1, 2), axis=-1))**2)
    errors = []
    for steps in [8, 16, 32]:
        out = wavepacket(model, packet, mass=mass, dt=end/steps, steps=steps, grid_size=n)
        np.testing.assert_allclose(out.norm, 1., atol=2.e-13, rtol=0.)
        np.testing.assert_allclose(out.populations.sum(axis=1), out.norm, atol=1.e-13, rtol=0.)
        errors.append(abs(float(out.populations[-1, 1])-exact))
    assert 0.1 < exact < .99
    np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 4., atol=.2)


def test_unresolved_center_and_grid_guards():
    with pytest.raises(ValueError, match="gap|degenerate"):
        wavepacket(Model(.4, -.04), Packet(), mass=4., dt=.1, steps=1)
    with pytest.raises(ValueError, match="even"):
        wavepacket(Model(), Packet(), mass=4., dt=.1, steps=1, grid_size=15)
    with pytest.raises(ValueError, match="Nyquist"):
        wavepacket(Model(), Packet(momentum=(60., 0.)), mass=4., dt=.1, steps=2, grid_size=32)


def test_cone_population_parameter_derivative():
    from gradscf.dynamic.models import Gaussian, LVC

    packet = Gaussian((-.36, .06), (16., 0.), (.075, .075))

    @jax.jit
    def lower(kappa):
        trajectory = wavepacket(LVC.cone(kappa), packet, mass=1836.15267343, dt=.5,
                                steps=128, half_width=2.5)
        return trajectory.populations[-1, 0]

    kappa, delta = .12525991306, 1.e-5
    finite = (lower(kappa + delta) - lower(kappa - delta))/(2*delta)
    assert abs(finite) > .1
    np.testing.assert_allclose(jax.jit(jax.grad(lower))(kappa), finite, atol=1.e-7, rtol=0.)


@pytest.mark.parametrize("sizes,widths", [(64, 2.5), ((32, 40, 48), (2., 2.5, 3.))])
def test_free_gaussian_multimode_and_multistate(sizes, widths):
    from gradscf.dynamic.models import Gaussian, LVC

    d = len(sizes) if isinstance(sizes, tuple) else 1
    m = jnp.arange(d, dtype=float) + 3.
    p = jnp.arange(d, dtype=float) - .7
    sigma = .125*jnp.broadcast_to(jnp.asarray(widths), (d,))
    model = LVC(jnp.diag(jnp.array([-.5, .1, .4])), jnp.zeros((d, 3, 3)))

    @jax.jit
    def run(momentum):
        packet = Gaussian(jnp.zeros(d), momentum, sigma)
        return wavepacket(model, packet, mass=m, dt=.05, steps=2,
                          grid_size=sizes, half_width=widths, initial_state=2)

    result = run(p)
    exact = .4 + .5*np.sum((p*p + .25/sigma**2)/m)
    np.testing.assert_allclose(result.norm, 1., atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(result.energy, exact, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(result.populations[:, 2], 1., atol=1.e-12, rtol=0.)
    if d == 1:
        gradient = jax.grad(lambda p: run(p).energy[-1])(p)
        np.testing.assert_allclose(gradient, p/m, atol=1.e-11, rtol=0.)


def test_four_modes_match_one_dimensional_coupled_motion():
    from gradscf.dynamic.models import Gaussian, LVC

    # Only the fourth mode couples the two electronic states. Three spectator
    # dimensions factor out of the population, even on a coarse discrete grid.
    def run(d):
        gradients = np.zeros((d, 2, 2))
        gradients[-1, 0, 0] = .8
        model = LVC([[.2, .3], [.3, -.2]], gradients)
        packet = Gaussian(np.zeros(d), np.ones(d), np.full(d, .32))
        return wavepacket(model, packet, mass=2., dt=.1, steps=6,
                          grid_size=(4,)*(d-1)+(32,), half_width=1.5)
    one, four = run(1), run(4)
    assert one.populations[-1, 0] > 1.e-3
    np.testing.assert_allclose(four.populations, one.populations, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(four.norm, 1., atol=1.e-12, rtol=0.)


def test_multimode_grid_limits_before_hamiltonian():
    def run(**controls):
        return wavepacket(None, Packet(), mass=2., dt=.1, steps=2, **controls)
    with pytest.raises(ValueError, match="max_grid_points"):
        run(grid_size=(2**32, 2**32))
    with pytest.raises(ValueError, match="max_grid_points"):
        run(grid_size=(16, 8), max_grid_points=127)
    with pytest.raises(ValueError, match="even"):
        run(grid_size=(10, 17))
    with pytest.raises(ValueError, match="half_width"):
        run(half_width=(2.,))
