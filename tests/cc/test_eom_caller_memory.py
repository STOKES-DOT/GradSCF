"""Eager EOM retains known SCF, reference and Lambda owners at its boundary."""
import importlib
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from gradscf import cc
from gradscf._memory import tree_storage_bytes


@pytest.mark.parametrize('prepared', [False, True])
def test_eom_facade_forwards_held_source_and_lambda_arrays(prepared, monkeypatch):
    module = importlib.import_module('gradscf.cc.eom.api')
    # Declared owner metadata, not an artificial numerical CC reference.
    reference = SimpleNamespace(h1=jnp.ones((2, 2)), eri=jnp.ones((2,)*4),
                                metadata=jnp.ones(17), nocc=1)
    ints = SimpleNamespace(block=jnp.ones(9)) if prepared else None
    state = SimpleNamespace(t2=jnp.ones(5))
    ground = SimpleNamespace(max_memory=8., reference=reference, _integrals=ints,
        result=state, lambda_result=SimpleNamespace(left=jnp.ones(19)),
        mf=SimpleNamespace(held=jnp.ones(13)), frozen=None,
        _config=lambda: cc.CCConfig())
    method = cc.EOMEE(ground)
    method._source = lambda: reference
    callee_owned = (ints, state) if prepared else (reference.h1, reference.eri, state)
    expected = tree_storage_bytes(ground.mf, reference, ground.lambda_result,
                                  exclude=callee_owned)

    class Captured(Exception):
        pass

    def checked(*args, **kwargs):
        assert kwargs['max_memory'] == 8.
        assert kwargs.get('reserved_bytes') == expected
        raise Captured

    monkeypatch.setattr(module, 'run_eom_from_integrals' if prepared else 'run_eom', checked)
    with pytest.raises(Captured):
        method.kernel()


def test_prepared_davidson_reuses_trace_but_not_numerical_state(monkeypatch):
    """A second geometry must keep live integrals and reuse the Davidson graph."""
    from gradscf import scf, gto
    from gradscf.cc.eom import api, operators

    api._prepared_davidson.clear_cache()
    calls = []
    original = operators._run_operator

    def count(*args, **kw):
        calls.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(operators, "_run_operator", count)
    energies = []
    for distance in (1.50, 1.61):
        mol = gto.M(atom=f"Li 0 0 0; H 0 0 {distance}", basis="sto-3g")
        hf = scf.RHF(mol).density_fit("weigend").run()
        cc_ref = cc.CCSD(hf, frozen=1).run()
        assert cc_ref.converged
        sol = cc.EOMEE(cc_ref, solver="davidson", max_space=21, conv_tol=1.e-8).run()
        assert sol.converged.all()
        energies.append(float(sol.e[0]))
    assert abs(energies[1] - energies[0]) > 1.e-6
    assert len(calls) == 1
