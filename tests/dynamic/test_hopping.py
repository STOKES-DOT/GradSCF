"""Real LVC, atomic units. Single-trajectory, gauge and sampling checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from gradscf import dynamic
from gradscf.dynamic.hopping import adiabatic, local
from gradscf.dynamic.hopping._electronic import eigenframe, unitary
from gradscf.dynamic.hopping.fssh import hop_probability, rescale

KEY = jax.random.key(51)


def test_propagator_and_gradient_at_exact_crossing():
    h = jnp.array([[.3, .2+.3j], [.2-.3j, -.1]])
    np.testing.assert_allclose(unitary(h, .9), expm(-.9j*h), atol=2e-15)
    u, du = jax.jvp(lambda t: unitary(t*h, .9), (0.,), (1.,))
    np.testing.assert_allclose(u, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(du, -.9j*h, atol=1e-15)


def test_population_loss_and_frustrated_hops():
    np.testing.assert_allclose(hop_probability(.8, .6), .25)
    assert hop_probability(.8, .9) == 0.
    assert hop_probability(.6, 0.) == 1.
    m, p, d = jnp.array([2., 3.]), jnp.array([1., 0.]), jnp.array([0., .4])
    unchanged, ok = rescale(p, m, d, .1)
    assert not ok
    np.testing.assert_array_equal(unchanged, p)
    for dh in (d, -d):
        changed, ok = rescale(p, m, dh, -.5)
        assert ok
        np.testing.assert_allclose(changed, [1., np.sqrt(3.)], atol=1e-14)
        recovered, ok = rescale(changed, m, dh, .5)
        assert ok
        np.testing.assert_allclose(recovered, p, atol=1e-7)


@pytest.mark.parametrize("propagate", [adiabatic.propagate, local.propagate])
def test_endpoint_phase_convention_and_electronic_limit(propagate):
    model = dynamic.LVC.cone(.15)
    start, end = jnp.array([-.2, .07]), jnp.array([.1, .04])
    left, right = [eigenframe(model.hamiltonian(x)) for x in (start, end)]
    c = jnp.array([.6, .8j])
    a, b = jnp.array([1., -1.]), jnp.array([-1., 1.])
    # Independent high-resolution propagation in the fixed diabatic basis.
    dt = 3.
    oracle = left.vectors @ c
    for t in (np.arange(512)+.5)/512:
        q = (1-t)*start+t*end
        oracle = expm(-1j*dt/512*np.asarray(model.hamiltonian(q))) @ oracle
    oracle = np.asarray(right.vectors.T @ oracle)
    errors = []
    for n in (32, 64, 128):
        new, ok = propagate(model, start, end, left, right, c, dt, n, 1e-10)
        assert ok
        np.testing.assert_allclose(jnp.linalg.norm(new), 1., atol=1.e-13, rtol=0)
        errors.append(np.linalg.norm(new-oracle))
    flipped, ok = propagate(model, start, end, left._replace(vectors=left.vectors*a),
                            right._replace(vectors=right.vectors*b), c*a, dt, n, 1e-10)
    assert ok
    np.testing.assert_allclose(flipped, b*new, rtol=0., atol=1.e-12)
    assert errors[-1] < 3.e-5 and errors[0] > 10*errors[-1]


def test_local_handles_crossing_inside_a_step_but_not_at_endpoint():
    model = dynamic.LVC.cone(1.)
    def path(p, method):
        return dynamic.trajectory(model, [-1., 0.], [p, 0.], key=KEY, mass=1.,
                                  method=method, dt=1., steps=1)
    through = path(1.5, "local")
    assert through.valid.all() and through.hopped[-1] and through.active[-1] == 0
    np.testing.assert_allclose(through.energy, through.energy[0], atol=2e-14)
    np.testing.assert_allclose(through.position[-1], [1., 0.])
    assert not path(1.5, "adiabatic").valid[-1]
    assert not path(.5, "local").valid[-1]


@pytest.mark.parametrize("method", ["local", "adiabatic"])
def test_ensemble_seed_energy_and_trajectory_agree(method):
    model = dynamic.LVC.cone(.12526)
    packet = dynamic.Gaussian([-.36, .06], [16., 0.], [.075, .075])
    kw = dict(mass=1836., dt=.25, steps=256, key=KEY, method=method)
    run = lambda: dynamic.fssh(model, packet, ntraj=256, **kw)
    out = run()
    assert out.valid.all() and out.time.shape == (257,)
    np.testing.assert_allclose(out.populations[0], [0., 1.])
    np.testing.assert_allclose(out.populations.sum(axis=-1), 1., atol=1e-13)
    np.testing.assert_allclose(out.electronic_populations.sum(axis=-1), 1., rtol=0, atol=1e-12)
    assert .45 < out.populations[-1, 0] < .85
    assert out.max_energy_error.max() < 1.e-3
    assert out.norm_error.max() < 1.e-12
    assert out.hops.sum() > 0
    repeated = jax.jit(run)()
    np.testing.assert_array_equal(repeated.populations, out.populations)
    np.testing.assert_array_equal(repeated.hops, out.hops)
    with pytest.raises(NotImplementedError, match="discrete"):
        jax.grad(lambda k: dynamic.fssh(dynamic.LVC.cone(k), packet, ntraj=2,
                                         **kw).populations[-1,0])(.12)


def test_no_coupling_preserves_surface_and_velocity():
    model = dynamic.LVC(jnp.diag(jnp.array([1., 2.])), jnp.zeros((2, 2, 2)))
    path = dynamic.trajectory(model, [0.,0.], [1., 2.], dt=.25, steps=10,
                              mass=[1., 2.], key=KEY, initial_state=0)
    np.testing.assert_allclose(path.position[-1], [2.5, 2.5])
    np.testing.assert_array_equal(path.active, 0)
    assert not path.hopped.any() and not path.frustrated.any()
    np.testing.assert_allclose(path.energy, 2.5, atol=1.e-13)
    with pytest.raises(ValueError):
        dynamic.trajectory(model, [0., 0.], [0., 1.], mass=-1., dt=.1, steps=2, key=KEY)


@pytest.mark.parametrize("method", ["adiabatic", "local"])
def test_single_individual_matches_ensemble_and_frame_rotation(method):
    model = dynamic.LVC.cone(.12526)
    packet = dynamic.Gaussian([-.36, .06], [16., 0.], [.075, .075])
    options = dict(mass=1836., dt=.4, steps=160, method=method)
    qkey, hkey = jax.random.split(KEY)
    q, p = packet.sample(qkey, 1)
    one = dynamic.trajectory(model, q[0], p[0], key=hkey, **options)
    all_one = dynamic.fssh(model, packet, key=KEY, ntraj=1, **options)
    assert one.valid.all() and all_one.valid.all()
    np.testing.assert_array_equal(one.active, np.argmax(all_one.populations, axis=1))
    np.testing.assert_array_equal(one.hopped, all_one.hops)
    np.testing.assert_allclose(one.energy, all_one.energy, rtol=0., atol=1.e-13)
    # A global orthogonal redefinition of the two-state Ritz frame can
    # flip eigenvector signs. Physical observables must be unchanged.
    r = jnp.array([[.6, .8], [.8, -.6]])
    rotated = dynamic.LVC(model.offset, r.T @ model.gradients @ r)
    other = dynamic.trajectory(rotated, q[0], p[0], key=hkey, **options)
    np.testing.assert_array_equal(one.active, other.active)
    np.testing.assert_allclose(abs(one.amplitudes)**2, abs(other.amplitudes)**2, atol=1e-12)
    np.testing.assert_allclose(one.position, other.position, atol=1e-12)


def test_traced_invalid_mass_and_nonhermitian_input():
    model = dynamic.LVC.cone(.2)
    def run(m, mass):
        return dynamic.trajectory(m, [.2, .1], [1., 2.], mass=mass,
                                  dt=.1, steps=1, key=KEY)
    assert not jax.jit(lambda mass: run(model, mass).valid[-1])(jnp.inf)
    def invalid(h):
        return run(dynamic.LVC(h, model.gradients), 1.).valid[-1]
    assert not jax.jit(invalid)(jnp.array([[1., .5], [0., 2.]]))
