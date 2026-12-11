"""A fixed-grid imaginary-time response with independent frequency oracles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_fit_validates_kernel_and_gap_derivative():
    from gradscf.gw.freq import scaled_legendre_grid
    from gradscf.gw.imaginary_time import fit_imaginary_time_grid

    freqs, _ = scaled_legendre_grid(48)
    grid = fit_imaginary_time_grid(freqs, gap_min=.4, gap_max=12.)
    assert grid.times.size < freqs.size
    # Use intervals offset from the fitter's logarithmic validation samples.
    gaps = np.exp(np.linspace(np.log(.401), np.log(11.99), 817))[:, None]
    omega = np.asarray(freqs)[None, :]
    basis = np.exp(-gaps*np.asarray(grid.times))
    exact = gaps/(gaps**2+omega**2)
    derivative = (omega**2-gaps**2)/(gaps**2+omega**2)**2
    np.testing.assert_allclose(basis @ np.asarray(grid.transform).T, exact, rtol=1e-8, atol=0)
    error = (-grid.times*basis) @ grid.transform.T - derivative
    assert np.max(np.abs(error)*gaps/exact) < 1e-6

    with pytest.raises(ValueError, match="accuracy"):
        fit_imaginary_time_grid(freqs, gap_min=.4, gap_max=12., max_points=4)


def test_selected_w_imaginary_time_matches_iw_with_live_ri_and_gap_response():
    from gradscf.gw.freq import scaled_legendre_grid
    from gradscf.gw.imaginary_time import fit_imaginary_time_grid, screen_restricted_imaginary_time
    from gradscf.gw.integrals import prepare_restricted, screen_restricted

    rng = np.random.default_rng(249)
    e = jnp.array([-1.8, -.7, -.3, .2, 1., 3., 8.])
    c = jnp.asarray(np.linalg.qr(rng.standard_normal((7, 7)))[0])
    b = jnp.asarray(.05*rng.standard_normal((9, 7, 7)))
    b = .5*(b+b.swapaxes(1, 2))
    d = jnp.diag(jnp.array([2., 2., 2., 0., 0., 0., 0.]))
    f = jnp.diag(e)
    freqs, _ = scaled_legendre_grid(48)
    grid = fit_imaginary_time_grid(freqs, gap_min=.4, gap_max=12.)
    seed = jnp.asarray(.2)

    def response(t, time_grid):
        energy = e + t*jnp.linspace(-.02, .03, e.size)
        data = prepare_restricted(
            b*(1+.04*t), c, energy, nocc=3, orbs=(2, 3), g_orbitals=tuple(range(e.size)),
            screening_occupied=(2, 0, 1), screening_virtual=(6, 4, 5, 3),
            nw=freqs.size, fock=f, hcore=f, density=d,
        )
        pairs = energy[jnp.array([2, 0, 1])], energy[jnp.array([6, 4, 5, 3])]
        if time_grid:
            return screen_restricted_imaginary_time(data, pairs, grid)
        return screen_restricted(data, pairs, jnp.concatenate((jnp.zeros(1), freqs)))

    analytic = lambda t: response(t, False)
    fitted = lambda t: response(t, True)
    exact, exact_dot = jax.jvp(analytic, (seed,), (jnp.ones_like(seed),))
    measured, measured_dot = jax.jit(lambda t: jax.jvp(fitted, (t,), (jnp.ones_like(t),)))(seed)
    np.testing.assert_array_equal(measured[0], exact[0])
    np.testing.assert_allclose(measured, exact, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(measured_dot, exact_dot, rtol=1e-6, atol=2e-9)
    weight = jnp.linspace(.1, .7, exact.size).reshape(exact.shape)
    direct_grad = jax.grad(lambda t: jnp.sum(weight*analytic(t)))(seed)
    fitted_grad = jax.grad(lambda t: jnp.sum(weight*fitted(t)))(seed)
    np.testing.assert_allclose(fitted_grad, direct_grad, rtol=1e-6, atol=2e-9)


def test_time_response_rejects_gaps_outside_calibration():
    from gradscf.gw.imaginary_time import fit_imaginary_time_grid, rho_response_time_moments

    grid = fit_imaginary_time_grid(jnp.array([.5, 2.]), gap_min=.3, gap_max=4.)
    with pytest.raises(ArithmeticError, match="imaginary-time gap range"):
        rho_response_time_moments((jnp.array([-.1]), jnp.array([.1])), jnp.ones((2, 1, 1)), grid)


def test_gap_validation_keeps_full_derivative_at_interval_edge():
    from gradscf.gw.imaginary_time import fit_imaginary_time_grid, rho_response_time_moments

    gap = jnp.asarray(.3)
    grid = fit_imaginary_time_grid(jnp.array([.5, 2.]), gap_min=float(gap), gap_max=4.)
    def moments(g):
        return rho_response_time_moments((jnp.zeros(1), jnp.reshape(g, (1,))),
                                         jnp.ones((2, 1, 1)), grid)
    value, tangent = jax.jvp(moments, (gap,), (jnp.ones_like(gap),))
    np.testing.assert_allclose(tangent, -grid.times[:, None]*value, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("method", ["g0w0", "evgw0", "evgw"])
@pytest.mark.parametrize("matrix_free_retarded", [False, True])
def test_time_grid_selected_cd_matches_direct_quasiparticle_energies(method, matrix_free_retarded):
    from gradscf.gw import evgw_cd_restricted, g0w0_cd_restricted
    from gradscf.solvers import LinearSolverConfig
    from gradscf.gw.freq import scaled_legendre_grid
    from gradscf.gw.imaginary_time import fit_imaginary_time_grid

    e = jnp.array([-.8, .3, .9])
    factors = jnp.array([[[.2, .02, .03], [.02, .15, .06], [.03, .06, .1]],
                         [[.03, .01, .02], [.01, .08, -.03], [.02, -.03, .12]]])
    args = dict(mo_energy=e, mo_coeff=jnp.eye(3), nocc=1, df_factors=factors,
                density_matrix=jnp.diag(jnp.array([2., 0., 0.])), fock_matrix=jnp.diag(e),
                hcore_matrix=jnp.diag(e), orbs=(0, 1), nw=12, eta=1e-3)
    frequencies, _ = scaled_legendre_grid(args["nw"])
    grid = fit_imaginary_time_grid(frequencies, gap_min=.8, gap_max=2.2)
    if method == "g0w0":
        driver = g0w0_cd_restricted
    else:
        driver = evgw_cd_restricted
        args.update(update_w=method == "evgw", damping=.4, max_iter=50, tol=1e-8)
    expected = driver(**args)
    controls = {"retarded_config": LinearSolverConfig(method="gmres", rtol=1e-11, atol=1e-13)}
    actual = driver(**args, iw_time_grid=grid, **(controls if matrix_free_retarded else {}))
    assert bool(expected.converged) and bool(actual.converged)
    for field in ("mo_energy", "sigma_qp", "qp_residual", "qp_weight",
                  "converged_mask", "qp_branch_valid"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field),
                                   atol=1e-9, rtol=0, equal_nan=True)
