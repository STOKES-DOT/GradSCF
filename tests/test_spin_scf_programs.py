"""Reuse spin SCF executables without freezing Hamiltonians or occupations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.scf import gks, roks, uks


def _solve(module, shift, interaction=0., *, cycles=13, level_shift=0.):
    eye = jnp.eye(3)
    h = jnp.diag(jnp.array([-2., -1., 1.])) + shift * eye
    eri = interaction * jnp.einsum("pq,rs->pqrs", eye, eye)
    kwargs = dict(overlap=eye, hcore=h, eri=eri, nuclear_repulsion=0.,
                  ao=jnp.zeros((0, 3)), ao_deriv1=jnp.zeros((4, 0, 3)),
                  grid_weights=jnp.zeros(0))
    if module is gks:
        # Lift spin degeneracy when checking the differentiated spinor problem.
        kwargs["hcore"] = jnp.kron(jnp.eye(2), h) + jnp.diag(jnp.repeat(jnp.array([0., .2]), 3))
        return gks.run_gks_from_integrals(
            **kwargs, nelectron=3, config=gks.GKSConfig(xc_spec="hf", max_cycle=cycles))
    fn, cls = ((uks.run_uks_from_integrals, uks.UKSConfig) if module is uks
               else (roks.run_roks_from_integrals, roks.ROKSConfig))
    return fn(**kwargs, nalpha=2, nbeta=1, config=cls(
        xc_spec="hf", max_cycle=cycles, level_shift=level_shift))


@pytest.mark.parametrize("module", [uks, roks, gks])
def test_spin_scf_reuses_program_with_fresh_physical_arrays(monkeypatch, module):
    name = "generalized_energy_and_fock" if module is gks else "_raw_fock_and_energy_for_state"
    evaluate = getattr(module, name)
    calls = []

    def observed(*args, **kwargs):
        calls.append(1)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(module, name, observed)
    initial = _solve(module, 0.)
    traces = len(calls)
    updated = _solve(module, .03, .01)
    assert initial.converged and updated.converged
    np.testing.assert_allclose(updated.total_energy - initial.total_energy, .12, atol=2e-12, rtol=0)
    assert traces > 0 and len(calls) == traces
    _solve(module, 0., cycles=14)
    assert len(calls) > traces


@pytest.mark.parametrize("module", [uks, roks, gks])
def test_spin_scf_dynamic_hamiltonian_derivatives(module):
    def energy(x):
        return _solve(module, x, x * .1, cycles=7).total_energy

    x = jnp.array(.02)
    tangent = jax.jvp(energy, (x,), (jnp.ones_like(x),))[1]
    np.testing.assert_allclose(tangent, 3.3, rtol=0., atol=2e-10)
    np.testing.assert_allclose(jax.grad(energy)(x), tangent, rtol=0., atol=2e-10)



def test_rohf_traced_level_shift_retains_the_response_path():
    # A diagonal stationary solution is unchanged by a small virtual shift.
    def energy(shift):
        return _solve(roks, 0., .01, level_shift=shift).total_energy

    value, tangent = jax.jvp(energy, (jnp.array(.1),), (jnp.array(1.),))
    np.testing.assert_allclose(value, -4.97, rtol=0., atol=2.e-12)
    np.testing.assert_allclose(tangent, 0., rtol=0., atol=2.e-12)


def test_roks_forwards_grid_screening():
    from gradscf import dft, gto

    mol = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1)
    mf = dft.ROKS(mol, xc="pbe", grid_screen_tol=1.e-12)
    assert mf._config().grid_screen_tol == 1.e-12
