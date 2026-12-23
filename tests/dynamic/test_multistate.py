"""Multistate probability currents, spectator states and electronic transport."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from gradscf import dynamic
from gradscf.dynamic.hopping import adiabatic, local
from gradscf.dynamic.hopping._electronic import eigenframe
from gradscf.dynamic.hopping.fssh import hop_probabilities
from gradscf.tools.nac import Subspace


def model():
    offset = np.array([[0., .035, 0.], [.035, .12, -.04], [0., -.04, .25]])
    slopes = np.array([np.diag([.5, 0., -.5]), [[0., .1, 0.], [.1, 0., .13], [0., .13, 0.]]])
    return dynamic.LVC(offset, slopes)


def test_subspace_to_multistate_and_quantum():
    m = model()
    projected = Subspace(m.gradients.transpose(1, 2, 0), .5, jnp.eye(3), True)
    restored = dynamic.LVC.from_subspace(projected, offset=m.offset)
    q = jnp.array([.1, .2])
    np.testing.assert_allclose(restored.hamiltonian(q), m.hamiltonian(q))
    with pytest.raises(ValueError):
        dynamic.LVC(jnp.eye(2), m.gradients)
    packet = dynamic.Gaussian([-.4, -.1], [2., 1.], [.15, .2])
    ref = dynamic.wavepacket(m, packet, mass=5., dt=.02, steps=8, initial_state=2, grid_size=32)
    assert ref.populations.shape == (9, 3)
    np.testing.assert_allclose(ref.populations[0], [0, 0, 1], atol=2e-14)
    np.testing.assert_allclose(ref.populations.sum(1), 1., atol=2e-14, rtol=0.)


def test_flux_is_positive_normalized_and_phase_covariant():
    # Only column a of the propagator is needed. With one initial state
    # the proposals are exactly the Born probabilities in the other states.
    c = jnp.array([0., 1., 0., 0.], dtype=complex)
    new = jnp.array([.6j, .48, -.64j, 0.])
    u = np.zeros((4,4), dtype=complex)
    u[:,1] = new
    p = hop_probabilities(1, c, new, u)
    np.testing.assert_allclose(p, [.36, 0, .4096, 0], atol=2e-15)
    # Two independent rotations. State 3 gains population from state 2,
    # but it must not be eligible for hops from state 0.
    u = jnp.kron(jnp.eye(2), jnp.array([[.8, -.6], [.6, .8]]))
    c = jnp.array([.8, 0., .6, 0.], dtype=complex)
    np.testing.assert_allclose(hop_probabilities(0, c, u@c, u), [0, .36, 0, 0])
    rng = np.random.default_rng(4261)
    for _ in range(10):
        c = rng.normal(size=4)+1j*rng.normal(size=4)
        c /= np.linalg.norm(c)
        u, _ = np.linalg.qr(rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4)))
        new = u@c
        a = 1
        # Signed net transfer has exactly the correct incoming/outgoing
        # balance, even when an occupied state gains and loses population.
        rows = jnp.stack([hop_probabilities(i, c, new, u) for i in range(4)])
        flows = rows * abs(c[:, None])**2
        assert np.all(rows >= 0.) and np.all(np.diag(rows) == 0.)
        np.testing.assert_allclose(flows.sum(1)-flows.sum(0), abs(c)**2-abs(new)**2, atol=2.e-15)
        p = rows[a]
        x, y = np.exp(1j*rng.normal(size=(2, 4)))
        other = hop_probabilities(a, c*x, new*y, u*y[:,None]*x.conj()[None,:])
        np.testing.assert_allclose(other, p, atol=2.e-15)


@pytest.mark.parametrize("propagate", [local.propagate, adiabatic.propagate])
def test_three_state_segment_matches_fixed_frame_quantum(propagate):
    m = model()
    l, r = jnp.array([-.12, .1]), jnp.array([.17, .11])
    v, w = [eigenframe(m.hamiltonian(q)) for q in (l, r)]
    dt = 4.
    u = np.asarray(v.vectors)
    for t in (np.arange(1024)+.5)/1024:
        h = m.hamiltonian((1-t)*l+t*r)
        u = expm(-1j*dt/1024*np.asarray(h))@u
    exact = np.asarray(w.vectors).T@u
    errs = []
    for n in (16, 32, 64):
        prop, ok = propagate(m, l, r, v, w, jnp.eye(3, dtype=complex), dt, n, 1.e-10)
        assert ok
        np.testing.assert_allclose(prop.conj().T@prop, np.eye(3), atol=2e-13, rtol=0.)
        errs.append(np.linalg.norm(prop-exact))
    assert errs[-1] < .001 and errs[0] > 10*errs[-1]


@pytest.mark.parametrize("method", ["local", "adiabatic"])
def test_three_state_hopping_and_ensemble(method):
    m = model()
    packet = dynamic.Gaussian([-.35, .07], [13., 0.], [.08, .08])
    opts = dict(key=jax.random.key(87), mass=1800., dt=.25, steps=400,
                initial_state=2, method=method)
    path = dynamic.trajectory(m, packet.position, packet.momentum, **opts)
    assert path.valid.all()
    assert path.probabilities.shape == (401, 3)
    np.testing.assert_allclose(path.probabilities.sum(axis=1), path.probability, atol=2.e-14)
    assert path.amplitudes.shape == (401, 3)
    np.testing.assert_allclose(jnp.sum(abs(path.amplitudes)**2, axis=1), 1., rtol=0, atol=2.e-12)
    np.testing.assert_allclose(path.energy, path.energy[0], atol=1.e-4, rtol=0.)
    out = dynamic.fssh(m, packet, ntraj=512, **opts)
    assert out.valid.all() and out.populations.shape == (401,3)
    assert out.populations[-1].min() > .02
    np.testing.assert_allclose(out.populations.sum(1), 1., atol=2.e-14)
    assert out.hops.sum() > 0 and out.norm_error.max() < 2.e-12
    with pytest.raises(ValueError, match="initial_state"):
        dynamic.trajectory(m, packet.position, packet.momentum, **dict(opts, initial_state=3))


def test_large_current_is_not_silently_clipped():
    u = 2./3*jnp.ones((3, 3))-jnp.eye(3)
    c = jnp.array([1., 7., -7.])/jnp.sqrt(99.)
    p = hop_probabilities(0, c, u@c, u)
    np.testing.assert_allclose(p.sum(), 32./9., atol=2.e-15)


def test_incoherent_mixture_and_post_hop_correction():
    packet = dynamic.Gaussian([-.35, .07], [13., 0.], [.08, .08])
    options = dict(mass=1800., dt=.25, steps=3, initial_state=[.2,.3,.5], ntraj=4096,
                   key=jax.random.key(32), method="local")
    result = dynamic.fssh(model(), packet, decoherence=.1, **options)
    assert result.valid.all() and result.norm_error.max() < 1.e-12
    np.testing.assert_allclose(result.populations[0], [.2,.3,.5], atol=.025)
    with pytest.raises(ValueError):
        dynamic.fssh(model(), packet, decoherence=-1., **options)
    with pytest.raises(ValueError):
        dynamic.fssh(model(), packet, **dict(options, initial_state=[.2, .8]))
    # A damped trajectory keeps its electronic norm but changes the amplitudes.
    path = dict(key=options['key'], mass=1800., dt=.25, steps=40, initial_state=2)
    def single(c):
        return dynamic.trajectory(model(), packet.position, packet.momentum, decoherence=c, **path)
    a, b = single(None), single(.1)
    assert a.valid.all() and b.valid.all()
    assert np.linalg.norm(abs(a.amplitudes)-abs(b.amplitudes)) > 1.e-4


def test_molecular_trajectory_recomputes_surfaces_and_handles_hop():
    from examples.dynamic.h3_on_the_fly import run

    states, path = run()
    _, reference = run(baseline=True)
    for name in ("valid", "target", "active", "hopped", "frustrated"):
        np.testing.assert_array_equal(getattr(path, name), getattr(reference, name))
    for name in ("position", "momentum", "surface_energies", "probabilities", "energy"):
        np.testing.assert_allclose(getattr(path, name), getattr(reference, name), atol=1.e-8, rtol=0.)
    # Different Ritz guesses may flip signs of isolated real eigenvectors.
    np.testing.assert_allclose(abs(path.amplitudes)**2, abs(reference.amplitudes)**2,
                               atol=1.e-8, rtol=0.)
    assert states == (0, 1, 2)
    assert path.position.shape == (41, 3, 3)
    assert np.max(abs(path.position[-1]-path.position[0])) > .01
    assert np.ptp(path.surface_energies[:, 2]) > 1.e-4
    assert path.minimum_overlap.min() > .999
    assert path.active[0] == 2 and path.active[-1] == 1
    assert np.all(path.target[path.hopped] == path.active[path.hopped])
    expected = path.surface_energies[np.arange(41), path.active] + (
        np.sum(path.momentum**2, axis=(1,2))/(2*1836.15267343))
    np.testing.assert_allclose(path.energy, expected, atol=2.e-12, rtol=0)
    assert np.max(abs(path.energy-path.energy[0])) < 3.e-5


def test_lost_molecular_window_stops_a_trajectory():
    class Window:
        coordinates = jnp.zeros((1, 3))

        def evaluate(self, q):
            return dynamic.Surface(jnp.array([.1, .2]), jnp.zeros((2, 2, 3)),
                                   jnp.eye(2), jnp.eye(2), jnp.asarray(True))

        def overlap(self, q0, old, q1, new):
            return jnp.diag(jnp.array([1., .1]))

    path = dynamic.trajectory(Window(), [[0.,0.,0.]], [[1.,0.,0.]], mass=1.,
                              dt=.1, steps=3, key=jax.random.key(4), method="local")
    np.testing.assert_array_equal(path.valid, [True, False, False, False])
    np.testing.assert_allclose(path.minimum_overlap[1], .1)
    np.testing.assert_allclose(path.position[:,0,0], [0., .1, .1, .1])
    assert not path.hopped.any()
