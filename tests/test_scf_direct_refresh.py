"""An accumulated direct J/K estimate must pass a fresh convergence check."""
import jax
import jax.numpy as jnp
import pytest

from gradscf.scf.rks import RKSConfig
from gradscf.scf.iteration import run_restricted_scf


def run(kind, *, backend="direct", fallback=False, max_cycle=3):
    h = jnp.diag(jnp.array([-1., 1.]))
    eye, zero = jnp.eye(2), jnp.zeros((2, 2))
    occ = jnp.array([2., 0.])
    def builder(density, coeff, occupation, energies, previous, j, k):
        energy, fock = jnp.asarray(0.), h
        if previous is None:
            if kind == "fock":
                fock = fock+jnp.array([[0., 1e-6], [1e-6, 0.]])
            elif kind == "energy":
                energy = jnp.asarray(1e-6)
            elif kind == "nonfinite":
                energy = jnp.asarray(jnp.nan)
        return energy, jnp.asarray(0.), fock, zero, zero
    options = dict(refresh_on_convergence=True) if fallback else {}
    return run_restricted_scf(
        h=h, s=eye, x=eye, energy_and_fock_builder=builder,
        cfg=RKSConfig(xc_spec="hf", jk_backend=backend, max_cycle=max_cycle,
            conv_tol=1e-12, conv_tol_density=1e-11, conv_tol_grad=1e-10),
        mo_occ_fixed=occ, diis_basis=eye, skip_first_fock_damping=True,
        density=jnp.diag(occ), mo_coeff=eye, mo_occ=occ, mo_energy=jnp.diag(h),
        raw_fock=h, j_mat=zero, k_mat=zero, **options)


@pytest.mark.parametrize("kind", ["fock", "nonfinite"])
def test_incremental_false_convergence_is_rejected_under_jit(kind):
    result = jax.jit(lambda: run(kind))()
    assert not bool(result[0]), "The fresh physical Fock/energy must meet the original gates"


@pytest.mark.parametrize(
    ("max_cycle", "expected_converged"), [(2, False), (3, True)],
    ids=["reject-incremental", "converge-after-refresh"],
)
def test_energy_refresh_rejects_false_convergence_and_recovers(max_cycle, expected_converged):
    result = jax.jit(lambda: run("energy", max_cycle=max_cycle))()
    assert bool(result[0]) is expected_converged
    assert int(result[1]) == max_cycle
    assert float(result[5]) == pytest.approx(1e-6, abs=1e-12, rel=0)


def test_full_backend_is_unchanged_and_matching_direct_build_converges():
    assert bool(jax.jit(lambda: run("fock", backend="full"))()[0])
    assert bool(jax.jit(lambda: run("matched"))()[0])


def test_native_provider_in_full_facade_can_request_the_same_refresh():
    assert not bool(jax.jit(lambda: run("fock", backend="full", fallback=True))()[0])


def test_same_density_refresh_reuses_live_terms_and_preserves_response():
    from gradscf.solvers.scf import SCFConfig, SCFState, solve_scf

    calls = []

    def solve(theta):
        dm = jnp.diag(jnp.array([2., 0.]))
        coeff = jnp.eye(2)
        eps = jnp.array([-1., 1.])
        h = jnp.diag(eps)

        def prepare(d, c, e):
            jax.debug.callback(lambda: calls.append(1), ordered=True)
            return theta**2 * d[0, 0]

        def evaluate(d, c, e, previous, term):
            # A fresh J/K check is required even though the grid term is shared.
            return term, h, ()

        initial = SCFState(dm, coeff, eps, jnp.asarray(0.), h)
        result = solve_scf(initial, prepare=prepare, evaluate=evaluate,
            diagonalize=jnp.linalg.eigh, density_from_coeff=lambda _: dm,
            diis_error=lambda f, state: jnp.zeros_like(f),
            orbital_gradient=lambda state: jnp.asarray(0.),
            config=SCFConfig(max_cycle=4, refresh_on_convergence=True))
        return result.state.energy, (result.cycles, result.fresh_evaluations)

    (energy, (cycles, fresh)), slope = jax.jit(jax.value_and_grad(solve, has_aux=True))(.7)
    jax.effects_barrier()
    assert int(cycles) == len(calls) == 2
    assert int(fresh) == 1
    assert float(energy) == pytest.approx(.98)
    assert float(slope) == pytest.approx(2.8)
