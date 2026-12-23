"""Overlap transport in a real moving electronic frame."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.dynamic.tracking import excitation_overlap, polar_overlap, track


def test_polar_signed_transport_and_derivative():
    rot = np.array([[0., 1.], [1., 0.]])
    r = jax.jit(polar_overlap)(rot @ np.diag([.91, .89]))
    assert r.valid and abs(r.minimum-.89) < 1.e-12
    np.testing.assert_allclose(r.rotation, rot, atol=1.e-14)
    direction = jnp.array([[.2, .3], [-.1, .7]])
    _, dx = jax.jvp(lambda o: polar_overlap(o).rotation, (jnp.eye(2),), (direction,))
    np.testing.assert_allclose(dx, (direction-direction.T)/2)
    for value in [0., .3, jnp.nan, jnp.inf]:
        assert not polar_overlap(jnp.diag(jnp.array([1., value]))).valid


def test_assign_or_rotate_complete_blocks():
    mix = jnp.array([[1., 1.], [-1., 1.]])/jnp.sqrt(2.)
    perm = jnp.array([2, 0, 1])
    o = jnp.eye(3).at[:2,:2].set(mix).at[2,2].set(-1.)[:,perm]
    assert not track(o).valid
    match = jax.jit(lambda t: track(t, clusters=((0, 1),)))(o)
    assert match.valid
    np.testing.assert_allclose(o @ match.rotation.T, np.eye(3), atol=1.e-13)
    p = track(jnp.eye(3)[:, perm] * jnp.array([-1., 1., -1.]))
    assert p.valid
    np.testing.assert_array_equal(p.permutation, np.argsort(perm))
    # Three convincing diagonal matches can still span only two states.
    assert not track(jnp.eye(3) - jnp.ones((3, 3))/3).valid
    with pytest.raises(ValueError):
        track(o, clusters=((0, 1), (1, 2)))


def _strings(occ, vir, n):
    base = np.arange(n)
    return np.asarray([base]+[np.where(base == i, a, base) for i in occ for a in vir])


def _spin(m, n, occ, vir):
    strings = _strings(occ, vir, n)
    return np.linalg.det(m[strings[:, None, :, None], strings[None, :, None, :]])


@pytest.mark.parametrize("singlet", [True, False])
def test_cis_slater_minors_including_frozen_spectator_orbitals(singlet):
    rng = np.random.default_rng(297)
    n, occ, vir = 6, (5, 0, 2), (8, 6)
    a, _ = np.linalg.qr(np.eye(9)+.15*rng.normal(size=(9,9)))
    x, y = rng.normal(size=(7, 2)), rng.normal(size=(7, 3))
    def trial(m):
        return excitation_overlap(m, x, y, nocc=n, occupied=occ, virtual=vir,
                                  singlet=singlet, ground=True)
    def ref(m):
        d = _spin(m, n, occ, vir)
        block = d[0, 0]*d
        if singlet:
            block[1:,1:] += np.outer(d[1:,0], d[0,1:])
            block[1:,0] *= np.sqrt(2.)
            block[0,1:] *= np.sqrt(2.)
        else:
            block[1:,1:] -= np.outer(d[1:,0], d[0,1:])
            block[1:,0] = block[0,1:] = 0.
        return x.T @ block @ y
    np.testing.assert_allclose(jax.jit(trial)(a), ref(a), atol=1e-12)
    direction = rng.normal(size=(9,9))
    _, tangent = jax.jvp(trial, (jnp.eye(9),), (direction,))
    eye = np.eye(9)
    np.testing.assert_allclose(tangent, (ref(eye+1.e-6*direction)-ref(eye-1.e-6*direction))/2.e-6,
                               atol=2.e-8, rtol=0.)


def test_spin_and_neutral_metric():
    rng = np.random.default_rng(31)
    nocc = (2, 1)
    m = np.stack([np.linalg.qr(np.eye(4)+rng.normal(size=(4,4))*.24)[0] for _ in range(2)])
    x, y = rng.normal(size=(8, 2)), rng.normal(size=(8, 3))
    ref = np.kron(*[_spin(a, n, range(n), range(n, 4)) for n, a in zip(nocc, m)])
    # Determinant products in reference, alpha-single, beta-single order.
    indices = [0, 4, 8, 12, 16, 1, 2, 3]
    actual = excitation_overlap(m, x, y, nocc=nocc, ground=True, singlet=None)
    np.testing.assert_allclose(actual, x.T @ ref[np.ix_(indices, indices)] @ y, atol=1.e-12)

    # Trim the optical window in different alpha/beta spaces.
    z = rng.normal(size=(4,3))
    t = excitation_overlap(m, z, z, nocc=nocc, full=True, singlet=None,
                           occupied=((1,), (0,)), virtual=((2,), (3,)))
    k = np.diag([m[0,1,1]*m[0,2,2], m[1,0,0]*m[1,3,3]])
    np.testing.assert_allclose(t, z[:2].T@k@z[:2] - z[2:].T@k@z[2:], atol=1.e-12)


def test_singular_occupied_minor_still_admits_single_replacement():
    swap = np.eye(6)
    swap[:, [0, 5]] = swap[:, [5, 0]]
    z = np.eye(5)
    got = excitation_overlap(swap, z, z, nocc=5)
    np.testing.assert_allclose(got, np.diag([1., 0., 0., 0., 0.]), atol=1.e-12)


def test_global_assignment_matches_independent_optimum():
    from scipy.optimize import linear_sum_assignment
    samples = np.random.default_rng(16).normal(size=(10, 8, 8))
    expected = np.stack([linear_sum_assignment(-abs(o))[1] for o in samples])
    actual = jax.jit(jax.vmap(lambda x: track(x).permutation))(samples)
    np.testing.assert_array_equal(actual, expected)
