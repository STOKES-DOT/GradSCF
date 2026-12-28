"""A small Ritz residual alone does not identify the lowest RPA modes."""
import jax
import jax.numpy as jnp
import numpy as np

from gradscf.solvers import EigenSolverConfig, solve_rpa
from gradscf.solvers.eigen.rpa import implicit_differential_davidson_lowest_tdhf
from gradscf.tddft.casida import solve_casida_from_tdhf_operator


def test_casida_finds_bright_doublet_outside_lowest_diagonal_sector():
    # Each hidden 2x2 block has diagonal 3 but eigenvalues 1 and 5.
    # The uncoupled spectator modes give exact, dark Ritz pairs at higher energy.
    n, b = 18, 0.2
    a = np.diag(np.r_[np.linspace(1.6, 2., n - 4), np.full(4, 3.)])
    a[-4:, -4:] += np.kron(np.eye(2), [[0., 2.], [2., 0.]])
    probes = np.zeros((n, 2))
    probes[-4:] = np.kron(np.eye(2), [[1.], [-1.]]) / np.sqrt(2.)
    shift = jnp.diag(jnp.arange(n) >= n - 4)

    def energy_sum(t):
        matrix = jnp.asarray(a) + t * shift

        def apply(rows):
            x, y = jnp.split(rows, 2, axis=1)
            return jnp.concatenate([x @ matrix + b*y, -b*x - y @ matrix], axis=1)

        result = solve_casida_from_tdhf_operator(
            jnp.diag(matrix)[None, :], apply, nstates=2,
            davidson_initial_guess_count=6, davidson_max_subspace=12,
            davidson_tol=1e-9, davidson_max_iter=100,
        )
        w = result.excitation_energies
        x, y = result.x_amplitudes[:, 0], result.y_amplitudes[:, 0]
        z = jnp.concatenate([x, y], axis=1)
        residual = jnp.linalg.norm(apply(z) - w[:, None]*z, axis=1)
        # Restricted Casida amplitudes have metric norm 1/2.
        f = (8./3.) * jnp.sum(w[:, None] * ((x + y) @ probes)**2)
        return w.sum(), (result.converged, residual, w, f)

    (_, (ok, residual, w, strength)), derivative = jax.jit(
        jax.value_and_grad(energy_sum, has_aux=True)
    )(0.)
    # B = bI, so the same dense eigenbasis diagonalizes A+B and A-B.
    d = np.linalg.eigvalsh(a)[:2]
    exact = np.sqrt(d**2 - b**2)
    assert ok and np.max(residual) < 1e-9
    np.testing.assert_allclose(w, exact, atol=1e-9, rtol=0)
    np.testing.assert_allclose(strength, 4./3.*np.sum(d - b), atol=1e-8, rtol=0)
    np.testing.assert_allclose(derivative, np.sum(d / exact), atol=1e-8, rtol=0)

    # The vector-response entry also solves an external guard. Its two
    # eigenvalues are valid, but individual degenerate vector AD is not.
    out = solve_rpa(jnp.asarray(a), b*jnp.eye(n),
                    config=EigenSolverConfig(nroots=2, max_subspace=12))
    assert out.stable and np.all(out.converged) and not np.any(out.response_valid)
    np.testing.assert_allclose(out.values, exact, atol=1e-9, rtol=0)


def test_extra_ritz_directions_are_internal_and_diagonal_corrections_do_not_stall():
    diag = jnp.linspace(.6, 4., 36)
    events = []

    def apply(rows):
        x, y = jnp.split(rows, 2, axis=1)
        return jnp.concatenate([x * diag, -y * diag], axis=1)

    w, x, y, ok = implicit_differential_davidson_lowest_tdhf(
        apply, nroots=2, size=diag.size, diag=diag, max_subspace=12,
        max_iter=100, tol=1e-9, workload_callback=events.append)
    jax.block_until_ready(w)
    jax.effects_barrier()
    assert ok and x.shape == y.shape == (36, 2)
    np.testing.assert_allclose(w, diag[:2], atol=1e-9, rtol=0)
    calls = [e for e in events if e["event"] == "apply_end"]
    assert any(e["purpose"] == "append" and e["columns"] > 2 for e in calls)
    assert all(e["columns"] <= 12 and len(e["residual_norms"]) == 2 for e in calls)
    assert calls[-1]["purpose"] == "implicit_metric" and calls[-1]["columns"] == 2


def test_low_energy_doublet_is_resolved_at_default_td_tolerance():
    n = 18
    a = np.diag(np.linspace(1.6, 2., n))
    a[-4:, -4:] = np.kron(np.eye(2), [[3., 2.], [2., 3.]])

    def solve(scale):
        matrix = jnp.asarray(a) * scale

        def action(rows):
            x, y = jnp.split(rows, 2, axis=1)
            return jnp.concatenate([x @ matrix, -y @ matrix], axis=1)

        result = solve_casida_from_tdhf_operator(
            jnp.diag(matrix)[None], action, nstates=2, davidson_initial_guess_count=6,
            davidson_max_subspace=12)
        return result.excitation_energies, result.converged

    evaluate = jax.jit(solve)
    for scale in (.01, .005, .002):
        values, ok = evaluate(scale)
        assert ok
        np.testing.assert_allclose(values, scale, atol=1e-5, rtol=0)
