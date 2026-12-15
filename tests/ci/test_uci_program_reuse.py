"""Prepared open-shell Davidson keeps Hamiltonian data and device budgets live."""
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import ci, _memory
from gradscf.ci import direct, hamiltonian, solver
from gradscf.ci.integrals import _raw_integrals


def _inputs(n):
    rng = np.random.default_rng(246)
    a, b = rng.normal(size=(2, 4, n, n))
    a, b = (.08*(x+x.swapaxes(-1, -2)) for x in (a, b))
    g = tuple(jnp.asarray(np.einsum("Lpq,Lrs->pqrs", x, y)) for x, y in ((a,a), (a,b), (b,b)))
    h = tuple(jnp.diag(jnp.linspace(-1., v, n)) for v in (.6, .8))
    return h, g


@pytest.mark.parametrize("rank", [1, 2])
def test_uci_reuses_program_with_live_integrals_and_budget(monkeypatch, rank):
    h, g = _inputs(3)
    space = ci.make_uci_space(3, (2, 1), max_excitation=rank)
    solve = solver.solve_ucis_from_integrals if rank == 1 else solver.solve_ci_from_integrals
    traces = []
    original = solver._eigenpairs

    def counted(*args, **kwargs):
        traces.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver, "_eigenpairs", counted)
    config = ci.CIConfig(conv_tol=1e-11, max_cycle=71)
    for scale in (1., .85):
        hs = tuple(scale*x for x in h)
        data, _ = _raw_integrals(hs, g, space, max_memory=32.)
        result = solve(data, space, config=config, max_memory=32.)
        assert bool(result.converged[0])
        matrix = np.asarray(hamiltonian.hamiltonian_matrix(hs, g, space))
        if rank == 1:
            energy = result.excitation_energies[0]
            expected = np.linalg.eigvalsh(matrix[1:, 1:])[0] - matrix[0, 0]
        else:
            energy = result.total_energies[0]
            expected = np.linalg.eigvalsh(matrix)[0]
        np.testing.assert_allclose(energy, expected, atol=2e-11, rtol=0.)
    assert len(traces) == 1
    monkeypatch.setattr(_memory, "available_memory_bytes", lambda device: 0)
    with pytest.raises(ValueError, match="No memory"):
        solve(data, space, config=config, max_memory=32.)


@pytest.mark.parametrize("budget", [None, 32.])
def test_rectangular_grouping_handles_open_shell_quadruples(monkeypatch, budget):
    h, g = _inputs(6)
    space = ci.make_uci_space(6, (3, 2), max_excitation=4)
    assert space.size == 294
    x = jnp.cos(jnp.arange(space.size, dtype=h[0].dtype))

    def forbidden(*args, **kwargs):
        pytest.fail("The compact maps should fit the existing string-map budget")

    monkeypatch.setattr(direct, "_contract", forbidden)
    sigma = direct.build_direct_hamiltonian(h, g, space, max_memory=budget).apply(x)
    expected = hamiltonian.hamiltonian_action(h, g, space, x)
    np.testing.assert_allclose(sigma, expected, atol=2e-11, rtol=0.)
