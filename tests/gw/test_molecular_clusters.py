"""Cold prediction uses only complete same-spin, same-occupation clusters."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.gw import _adaptive as ev


def test_complete_groups_keep_order_and_respect_spin_occupation_and_static_split():
    # The requested rows are in arbitrary order. Only alpha 1,2 form
    # a complete eligible cluster. Beta 1,2 have a resolved exchange split.
    reference = jnp.array([-.1, .3, .3+4e-7, .3+9e-6]*2)
    base = reference.at[6].add(.0002)
    rows = jnp.array([2, 0, 1, 3, 6, 4, 5, 7])
    def grouped(ref, start, ids):
        return ev._predictor_groups(ref, start, ids, (1, 1))
    group = jax.jit(grouped)(reference, base, rows)
    np.testing.assert_array_equal(group.leader, [0, 1, 0, 3, 4, 5, 6, 7])
    # A partial selection cannot fold just two members of a triplet.
    triplet = reference.at[3].set(.3)
    np.testing.assert_array_equal(grouped(triplet, base, rows[:3]).leader, [0, 1, 2])
    close = jnp.array([-.1, -.1+1.e-7])
    np.testing.assert_array_equal(ev._predictor_groups(close, close, jnp.arange(2), 1).leader, [0, 1])


def test_predictor_near_doublet_uses_the_trace_without_changing_a_warm_branch():
    # Each diagonal couples to the same bath. The trace has an analytic
    # secular equation even when individual diagonal residues differ.
    ref = jnp.array([-.5, 0., .54, .54+3e-7])
    rows = jnp.array([2, 3])
    def solve(start, limit):
        return ev._predict(start, ref, ref, jnp.zeros((1, 1)),
            jnp.sqrt(jnp.array([[.004, .006]])), rows, jnp.array([1]),
            jnp.array([0]), jnp.array([1]), jnp.array([1.]), False, .001,
            limit, 1.e-10, 1, spectral_width=True)[0]
    solution = solve(ref, 48)
    np.testing.assert_allclose(solution[2], solution[3], atol=1.e-10, rtol=0)
    x = solution[2]-.5
    np.testing.assert_allclose(solution[2]-ref[2:].mean(), .01*x/(x*x+1.e-6), atol=1.e-10, rtol=0)
    initial = ref.at[3].set(.41)
    np.testing.assert_array_equal(solve(initial, 1), initial)


def test_molecular_matrix_dyson_rotation_and_complete_selection():
    import pytest
    from gradscf import gw

    e = np.array([-.6, .4, .4])
    eta = .002
    vertex = np.array([.08, .11])
    b = np.zeros((1, 3, 3))
    b[0, 0, 1:] = b[0, 1:, 0] = vertex
    u = np.eye(3)
    u[1:, 1:] = [[.6, -.8], [.8, .6]]

    def solve(v, orbs):
        return gw.subspace_qp(np.diag(e), e, 1, np.ones(1), v, orbs=orbs, eta=eta)

    with pytest.raises(ValueError, match="complete"):
        solve(b, (1,))
    ref = solve(b, (1, 2))
    rot = solve(u.T@b@u, (1, 2))
    for result in (ref, rot):
        assert np.all(result["converged"])
        w = result["roots"][1]
        np.testing.assert_allclose(result["roots"][0], .4, atol=1.e-10, rtol=0)
        np.testing.assert_allclose(w, .4 + .5*(vertex@vertex)*np.real(1/(w+1.6-1j*eta)),
                                   atol=1.e-9, rtol=0)
    np.testing.assert_allclose(ref["projected_weight"], rot["projected_weight"], atol=2e-12, rtol=0.)
    assert np.all((ref["projected_weight"] > 0.) & (ref["projected_weight"] <= 1.))
    np.testing.assert_allclose(abs(ref["vectors"].T.conj()@u[1:, 1:]@rot["vectors"]),
                               np.eye(2), atol=1.e-9, rtol=0)


def test_trace_seed_leaves_physical_splitting_and_implicit_response_live():
    from gradscf import gw
    from test_gw_outer_response import _AD

    e = jnp.array([-.5, .4, .4000003])
    b = jnp.array([[[.10, .08, .04], [.08, .19, .02], [.04, .02, .11]]])

    def splitting(t):
        vertices = (1.+t)*b
        # Cancel the static exchange exactly. Only dynamical screening
        # distinguishes the two virtual levels at the final endpoint.
        potential = -vertices[0, :, :1] @ vertices[0, :1, :]
        r = gw.evgw_cd_restricted(mo_energy=e, mo_coeff=jnp.eye(3), nocc=1,
            df_factors=vertices, v_mf_matrix=potential, fock_matrix=jnp.diag(e),
            hcore_matrix=jnp.diag(e), density_matrix=jnp.diag(jnp.array([2., 0., 0.])),
            nw=36, max_iter=60, tol=1.e-11, eta=.002, update_w=False,
            ev_solver="adaptive", broadening="spectral", differentiation=_AD)
        return r.mo_energy[2]-r.mo_energy[1]

    run = jax.jit(splitting)
    h = 1.e-4
    fd = (run(h)-run(-h))/(2*h)
    value, tangent = jax.jit(lambda x: jax.jvp(splitting, (x,), (1.,)))(0.)
    gradient = jax.jit(jax.grad(splitting))(0.)
    assert abs(value) > 1.e-6 and abs(gradient) > 1.e-6
    np.testing.assert_allclose(tangent, gradient, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(gradient, fd, atol=1.e-8, rtol=0.)
