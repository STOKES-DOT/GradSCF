"""Ordered four-center CD pole derivatives and restricted continuation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import evgw_cd_restricted
from gradscf.gw._memory import GWExecutionPlan
from gradscf.gw._pole_response import _pole_rows, make_pole_inverse
from gradscf.gw.conventional import residue
from gradscf.scf.autodiff import SCFDifferentiationConfig
from gradscf.solvers import LinearSolverConfig


@pytest.mark.parametrize("method", ["direct", "gmres"])
@pytest.mark.parametrize("update_w", [False, True])
def test_ordered_conventional_pole_derivative_and_inverse(method, update_w):
    rng = np.random.default_rng(470)
    energy = jnp.array([-1.1, -.42, .03, .29, .65])
    targets, green = (4, 0, 3), (2, 1, 3, 4, 0)
    occ, vir = (1, 0), (4, 2)
    # Keep V nonsymmetric and L != R so an accidental transpose is visible.
    vertices = dict(matrix=jnp.asarray(rng.normal(size=(4, 4))*.02),
                    left_r=jnp.asarray(rng.normal(size=(3, 4, 5))*.04),
                    right=jnp.asarray(rng.normal(size=(3, 4, 5))*.04))
    fixed = None if update_w else energy * 1.08
    cfg = LinearSolverConfig(method=method, rtol=1.e-12, atol=1.e-14, restart=8)
    plan = GWExecutionPlan(100., 0, 0, 1, 1, screening_config=cfg)
    options = dict(targets=targets, green=green, occupied=occ, virtual=vir,
                   nocc=2, eta=.014, plan=plan, fixed_screen=fixed)

    def direct(e):
        w = e if update_w else fixed
        gaps = (w[jnp.array(vir)][None, :] - w[jnp.array(occ)][:, None]).ravel()
        shared = dict(transition=dict(matrix=vertices["matrix"], gap=gaps),
                      mo_energy=e[jnp.array(green)], ef=-.2, eta=.014, execution_plan=plan,
                      wmn_static=jnp.zeros(5), occupation_sign=jnp.where(jnp.array(green)<2, -1., 1.))
        return jnp.stack([residue(e[p], dict(shared, c_left=vertices["left_r"][k],
                                            c_right=vertices["right"][k])).real
                          for k, p in enumerate(targets)])

    expected = jax.jacfwd(direct)(energy)
    actual = _pole_rows(energy, vertices, **options)
    np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-9)
    strength = .43
    pre = make_pole_inverse(energy, vertices, **options, strength=strength)
    a = jnp.eye(energy.size).at[jnp.array(targets)].add(-strength*expected)
    x = jnp.asarray(rng.normal(size=5))
    np.testing.assert_allclose(a @ pre(x), x, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(a.T @ jax.linear_transpose(pre, x)(x)[0], x,
                               atol=1.e-10, rtol=1.e-9)


def _model():
    e = jnp.array([-.9, -.4, .3, .8])
    b = jnp.asarray(np.random.default_rng(713).normal(size=(5, 4, 4))*.05)
    b = .5*(b+b.swapaxes(1, 2))
    return b, dict(mo_energy=e, mo_coeff=jnp.eye(4), nocc=2, fock_matrix=jnp.diag(e),
                   hcore_matrix=jnp.diag(e), density_matrix=jnp.diag(jnp.array([2., 2., 0., 0.])),
                   orbs=(0, 2, 3), g_orbitals=(3, 0, 1, 2), nw=12, eta=.02,
                   tol=1.e-10, max_iter=50, damping=.2)


@pytest.mark.parametrize("update_w, mode", [(True, "arclength"), (False, "coupling")])
def test_four_center_continuation_retains_live_response(monkeypatch, update_w, mode):
    from gradscf.integrals.molecular import factorization

    def forbidden(*args, **kwargs):
        pytest.fail("Four-center continuation must not factorize the AO-pair matrix")

    monkeypatch.setattr(factorization, "eri_to_df_factors", forbidden)
    monkeypatch.setattr(factorization, "eri_pair_matrix_to_df_factors", forbidden)
    b, kw = _model()
    ad = SCFDifferentiationConfig(tolerance=1.e-10, max_iter=40, restart=4)

    def solve(t, tracked):
        factors = b*(1.+.05*t)
        controls = (dict(eri=jnp.einsum("Pij,Pkl->ijkl", factors, factors),
                         continuation_steps=3, continuation_method=mode,
                         response_preconditioner=True, diis_space=4)
                    if tracked else dict(df_factors=factors))
        return evgw_cd_restricted(**dict(kw, mo_energy=kw["mo_energy"]+t*.01*jnp.arange(4)),
                                  **controls, update_w=update_w, differentiation=ad)

    f = lambda t: solve(t, True).mo_energy
    weights = jnp.array([.4, .2, -.3, .7])
    actual, tangent = jax.jit(lambda t: jax.jvp(f, (t,), (jnp.ones_like(t),)))(0.)
    gradient = jax.jit(jax.grad(lambda t: weights @ f(t)))(0.)
    reference = jax.jit(lambda t: solve(t, False).mo_energy)
    np.testing.assert_allclose(actual, reference(0.), atol=2.e-10, rtol=0)
    np.testing.assert_allclose(tangent[1], .01, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(weights @ tangent, gradient, atol=1.e-10, rtol=1.e-9)
    h = 1.e-4
    fd = (reference(h)-reference(-h))/(2*h)
    np.testing.assert_allclose(tangent, fd, atol=2.e-8, rtol=2.e-6)


def test_empty_window_and_memory_gate():
    b, kw = _model()
    eri = jnp.einsum("Pij,Pkl->ijkl", b, b)
    kw.update(screening_occupied=())
    out = evgw_cd_restricted(**kw, eri=eri, continuation_steps=2)
    reference = evgw_cd_restricted(**kw, df_factors=b)
    np.testing.assert_allclose(out.mo_energy, reference.mo_energy, atol=1.e-10, rtol=0)
    with pytest.raises(ValueError, match="budget|memory"):
        evgw_cd_restricted(**kw, eri=eri, continuation_steps=2, max_memory=1.e-6)


def test_batched_ev_pole_preconditioner_preserves_checked_screening(monkeypatch):
    """The panel schedule only changes batched evaluations, not local solves."""
    from gradscf.gw import RetardedBatch, conventional

    b, kw = _model()
    eri = jnp.einsum("Pij,Pkl->ijkl", b, b)
    config = LinearSolverConfig(method="direct", rtol=1.e-12, atol=1.e-14)
    original = conventional.product
    seen = []

    def check(matrix, weights, left, right, actual):
        if jnp.iscomplexobj(weights):
            seen.append(actual)
            assert actual == config
        return original(matrix, weights, left, right, actual)

    monkeypatch.setattr(conventional, "product", check)
    result = evgw_cd_restricted(**kw, eri=eri, continuation_method="arclength",
                                continuation_steps=3, screening_config=config,
                                retarded_config=RetardedBatch(3))
    assert seen and result.converged
    reference = evgw_cd_restricted(**kw, df_factors=b)
    np.testing.assert_allclose(result.mo_energy, reference.mo_energy, atol=2.e-10, rtol=0)
