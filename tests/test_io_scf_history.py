"""Opt-in history for molecular SCF preserves the default result and scan contracts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.scf import ghf, gks, rks, rohf, roks, uks
from gradscf.solvers.scf import SCFConfig, SCFHistory, SCFState, solve_scf


def _solve(method, *, record=True, shift=0., max_cycle=5):
    s = jnp.eye(3)
    h = jnp.diag(jnp.array([-2., -1., 1.])) + shift * s
    args = dict(overlap=s, hcore=h, eri=jnp.zeros((3,) * 4), nuclear_repulsion=.3)
    cfg = dict(max_cycle=max_cycle, record_history=record)
    if method not in (ghf, rohf):
        cfg["xc_spec"] = "hf"
        args.update(ao=jnp.zeros((0, 3)), ao_deriv1=jnp.zeros((4, 0, 3)), grid_weights=jnp.zeros(0))
    if method is rks:
        return rks.run_rks_from_integrals_traceable(
            **args, nelectron=2, config=rks.RKSConfig(**cfg))
    if method in (gks, ghf):
        args["hcore"] = jnp.kron(jnp.eye(2), h) + jnp.diag(jnp.repeat(jnp.array([0., .2]), 3))
        args["nelectron"] = 3
    else:
        args.update(nalpha=2, nbeta=1)
    name = method.__name__.split(".")[-1]
    run = getattr(method, f"run_{name}_from_integrals")
    return run(**args, config=getattr(method, name.upper() + "Config")(**cfg))


@pytest.mark.parametrize("method", [rks, uks, roks, gks, rohf, ghf])
def test_record_history_is_opt_in_and_scalar_only(method):
    plain = _solve(method, record=False)
    assert getattr(plain, "history", None) is None
    result = _solve(method)
    assert isinstance(result, type(plain))
    history = result.history
    assert isinstance(history, SCFHistory) and history.iterates == ()
    assert all(x.shape == (5,) for x in jax.tree_util.tree_leaves(history))
    assert result.cycles == plain.cycles == result.advance_evaluations == 2
    assert result.fresh_evaluations == 0
    n = int(result.cycles)
    np.testing.assert_array_equal(history.converged[:n], [False, True])
    np.testing.assert_allclose(history.energy[n - 1], plain.total_energy, atol=1e-12)
    np.testing.assert_allclose(history.energy_change[1:n], abs(jnp.diff(history.energy[:n])), atol=1e-12)
    np.testing.assert_allclose(history.density_rms[n - 1], 0., atol=1e-12)
    np.testing.assert_allclose(history.gradient[n - 1], 0., atol=1e-12)


def test_recorded_restricted_scf_keeps_jit_and_ad_and_incomplete_history():
    run = jax.jit(lambda shift: _solve(rks, shift=shift, max_cycle=1))
    first, second = run(0.), run(.25)
    assert not first.converged and first.cycles == 1
    assert first.history.energy.shape == (1,)
    np.testing.assert_allclose(second.history.energy - first.history.energy, [.5], atol=1e-12)
    np.testing.assert_allclose(jax.grad(lambda shift: run(shift).total_energy)(0.), 2., atol=1e-12)
    np.testing.assert_allclose(jax.jvp(lambda shift: run(shift).history.energy, (0.,), (1.,))[1],
                               [2.], atol=1e-12)


def test_recorded_energies_include_fresh_rebuild_without_extra_cycle():
    h = jnp.diag(jnp.array([-1., 1.]))
    dm = jnp.diag(jnp.array([2., 0.]))
    initial = SCFState(dm, jnp.eye(2), jnp.diag(h), jnp.asarray(0.), h)

    def evaluate(density, coeff, energies, previous):
        return jnp.asarray(.5 if previous is None else .4), h, ()

    result = solve_scf(
        initial, evaluate=evaluate, diagonalize=jnp.linalg.eigh,
        density_from_coeff=lambda _: dm, diis_error=lambda f, state: jnp.zeros_like(f),
        orbital_gradient=lambda state: jnp.asarray(0.),
        config=SCFConfig(max_cycle=5, record_energy=True, refresh_on_convergence=True),
    )
    assert result.cycles == result.advance_evaluations == 3
    assert result.fresh_evaluations == 1
    np.testing.assert_allclose(result.history.energy[:3], [.4, .5, .5], atol=1e-13)
    np.testing.assert_allclose(result.history.energy_change[:3], [.4, .1, 0.], atol=1e-13)
    np.testing.assert_array_equal(result.history.converged[:3], [False, False, True])
