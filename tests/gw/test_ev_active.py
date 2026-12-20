"""Small exact CD column updates and branch diagnostics for molecular evGW."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw import _adaptive as ev
from test_gw_outer_response import _open_shell_inputs


def test_coupled_inverse_replaces_only_selected_columns():
    rng = np.random.default_rng(76)
    x = jnp.arange(8, dtype=jnp.float64)/10
    a = jnp.eye(8)+jnp.asarray(rng.normal(size=(8, 8)))*.06
    model = a+.1*jnp.eye(8)
    # An unrequested level has a large diagnostic error. Row 1 is below
    # the active threshold. Both remain in the ordinary coupled block.
    error = jnp.array([3., .001, .4, .07, .02, .3, .001, .6])
    rows = jnp.array([1, 2, 3, 4, 5, 6, 7])
    def residual(z):
        return a@z + z**2
    inverse = jax.jit(lambda y: ev._refresh_inverse(
        residual, y, error, jnp.linalg.inv(model), rows))(x)
    target = jnp.array([2, 3, 5, 7])
    exact = jax.jacfwd(residual)(x)
    mixed = model.at[:, target].set(exact[:, target])
    np.testing.assert_allclose(inverse@mixed, jnp.eye(8), atol=1.e-12, rtol=0.)


def test_singular_column_refresh_keeps_previous_model():
    x = jnp.ones(5)
    old = jnp.eye(5)
    updated = ev._refresh_inverse(lambda z: z.at[2].set(0.), x,
                                  jnp.array([0., 0., 1., 0., 0.]), old, jnp.arange(5))
    np.testing.assert_array_equal(updated, old)


def test_secondary_peak_check_skips_current_root_and_inactive_rows():
    # Two positive-slope roots near ±sqrt(0.001). Both have similar weight.
    x = jnp.full(2, jnp.sqrt(.001-1.e-6))
    search = ev._repair(x, jnp.zeros(2), jnp.zeros((1, 1)), jnp.full((2, 1, 1), .001),
                        1.e-6, jnp.array([True, False]), .1, incumbent=jnp.full(2, 2.))
    np.testing.assert_allclose(search, jnp.array([-x[0], x[1]]), atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("update_w", [False, True])
def test_unequal_spin_ri_eri_and_perturbed_continuation(update_w):
    inputs = _open_shell_inputs()
    b = inputs.pop("df_factors")
    def solve(**kw):
        return gw.evgw_cd_unrestricted(**inputs, ev_solver="adaptive", update_w=update_w,
                                        eta=.008, damping=.3, **kw)
    ri = solve(df_factors=b)
    four = solve(eri=jnp.einsum("Qij,Qkl->ijkl", b, b))
    assert ri.converged and four.converged
    np.testing.assert_allclose(four.mo_energy, ri.mo_energy, atol=2.e-11, rtol=0.)
    guess = ri.mo_energy.at[1, 1].add(1.e-5)
    continued = solve(df_factors=b, initial_guess=guess)
    assert continued.converged and continued.ev_iterations.predictor_steps == 1
    assert not continued.ev_iterations.competing.any()
    np.testing.assert_allclose(continued.mo_energy, ri.mo_energy, atol=2.e-11, rtol=0.)


def test_predictor_restarts_only_a_cold_weak_root():
    # A single bath pole at 0.5 Ha. The selected virtual does not feed
    # back into G or W. Both roots satisfy the finite-width equation.
    eta = .001
    roots = np.roots([1., -.04, eta**2-.01, -.04*eta**2])
    weak, _, strong = np.sort(roots.real)+.5
    initial = jnp.array([-.5, 0., weak])

    def predict(limit):
        return ev._predict(initial, initial.at[2].set(.54), initial,
            jnp.zeros((1, 1)), jnp.array([[jnp.sqrt(.005)]]),
            jnp.array([2]), jnp.array([1]), jnp.array([0]), jnp.array([1]),
            jnp.array([1.]), False, eta, limit, 1.e-10, 1, spectral_width=True)

    warm, _, _, _, checked = predict(1)
    np.testing.assert_array_equal(warm, initial)
    assert not checked.any()
    cold, _, repaired, _, checked = predict(32)
    assert repaired[2] and checked[2]
    np.testing.assert_allclose(cold, [-.5, 0., strong], atol=1.e-10, rtol=0)


def test_promotion_excludes_near_ties_and_tangent_crossings():
    # Higher score means a larger Z increase. Preserve equal gains.
    slope = jnp.array([2., 3., 4., 5., 6., 7., 8., 3., 3.])
    candidates = jnp.array([1.95, 1., 1., 1., 1., 1., .5, 1., 2.])
    np.testing.assert_array_equal(ev._promotions(slope, candidates),
                                  [False, False, True, True, True, True, False, False, False])
