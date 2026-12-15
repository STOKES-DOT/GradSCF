"""UCC programs must use the current RI factors and orbital energies."""
from dataclasses import replace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import cc
from gradscf.cc._spin_triples import evaluate_ucc_triples_from_integrals
from gradscf.cc.unrestricted_integrals import from_orbitals


def _frame(scale):
    factors = np.random.default_rng(315).normal(scale=.08, size=(5, 10))
    fock = jnp.diag(jnp.array([-1.3, -.7, .4, .8]))
    return from_orbitals(
        (jnp.eye(4), jnp.eye(4)), (fock, fock.at[1, 1].set(.2 * scale)),
        (2, 1), jnp.asarray(-3.), df_factors=jnp.asarray(factors * scale),
        vvvv="blocks", max_memory=32.,
    )


@pytest.mark.parametrize("method", ["ccsd", "ccd"])
def test_fresh_spin_blocks_reuse_programs(method):
    from jax._src import compiler

    cfg = cc.CCConfig(method=method, conv_tol=1.e-11, residual_tol=1.e-10)

    def evaluate(frame, config=cfg):
        ints, occupied, virtual = frame
        result = cc.run_ucc_from_integrals(ints, occupied, virtual, config=config, max_memory=32.)
        assert result.converged
        triples = None
        if method == "ccsd":
            triples = evaluate_ucc_triples_from_integrals(ints, result, max_memory=32.)
            assert triples.valid
        return jax.block_until_ready((result, triples))

    initial = evaluate(_frame(1.))
    moved = _frame(1.07)
    with patch.object(compiler, "backend_compile_and_load",
                      wraps=compiler.backend_compile_and_load) as compile_program:
        updated = evaluate(moved)
    assert compile_program.call_count == 0
    assert abs(initial[0].correlation_energy - updated[0].correlation_energy) > 1.e-8
    if method == "ccsd":
        assert abs(initial[1].energy - updated[1].energy) > 1.e-12
    # An array-valued solver control selects the same equations without outer JIT.
    expected = evaluate(moved, replace(cfg, damping=jnp.asarray(cfg.damping)))
    for actual, reference in zip(jax.tree.leaves(updated), jax.tree.leaves(expected)):
        np.testing.assert_allclose(actual, reference, atol=1.e-12, rtol=1.e-10)
