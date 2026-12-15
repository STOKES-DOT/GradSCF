"""Host storage must stream Qov and never charge the host table as GPU data."""
from dataclasses import replace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, mp, scf
from gradscf.ao2mo import MOIntegralProvider
from gradscf.ao2mo.scf import prepare_scf_source
from gradscf.integrals.molecular.host_ri import HostRIFactors
from gradscf.mp.integrals import from_scf, from_orbitals


def _observe_reads(monkeypatch):
    calls = []
    original = HostRIFactors.read

    def observe(self, start, count):
        calls.append(count)
        return original(self, start, count)

    monkeypatch.setattr(HostRIFactors, "read", observe)
    return calls


def test_host_mo_tile_budget_and_coefficient_derivatives(monkeypatch):
    n, q = 32, 127
    rng = np.random.default_rng(701)
    raw = rng.normal(scale=.02, size=(q, n*(n+1)//2))
    table = HostRIFactors(raw, n)
    c = jnp.asarray(np.linalg.qr(rng.normal(size=(n, n)))[0])
    focks = (jnp.diag(jnp.arange(n, dtype=c.dtype)),)
    calls = _observe_reads(monkeypatch)
    assert table.nbytes > 400_000

    def prepare(coeff, b, budget):
        return from_orbitals(coeff, focks, 1, -1., df_factors=b, max_memory=budget).factors[0]

    with pytest.raises(ValueError, match="(memory|budget|workspace)"):
        prepare(c, table, .01)
    assert not calls

    def loss(coeff, b, budget):
        panel = prepare(coeff, b, budget)
        return jnp.sum(jnp.sin(panel))

    ref = jax.value_and_grad(lambda x: loss(x, jnp.asarray(raw), 8.))(c)
    got = jax.jit(jax.value_and_grad(lambda x: loss(x, table, .4)))(c)
    assert calls and 0 < max(calls) < q
    for a, b in zip(ref, got):
        np.testing.assert_allclose(a, b, rtol=1.e-11, atol=1.e-11)
    with pytest.raises(NotImplementedError, match="Host"):
        MOIntegralProvider({'x': c}, df_factors=table).request("xxxx")


def test_fixed_host_ri_mp2_api_retains_reference_guards():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", cart=False)
    mf = scf.RHF(mol, execution_device="cpu", integral_storage="packed").density_fit("weigend").run()
    assert mf.converged
    expected = mp.MP2(mf, frozen=1, with_t2=False).run()
    source = from_scf(mf, frozen=1)
    inputs = mf._scf_inputs
    host = HostRIFactors(inputs.df_factors, len(mf.mo_coeff))
    mf._scf_inputs = replace(inputs, df_factors=host)
    got = mp.MP2(mf, frozen=1, with_t2=False).run()
    assert got.converged and expected.converged
    np.testing.assert_allclose(got.e_tot, expected.e_tot, atol=1e-11, rtol=0.)
    np.testing.assert_allclose(from_scf(mf, frozen=1).factors[0], source.factors[0], atol=1e-12)
    with pytest.raises(NotImplementedError, match="Host"):
        mf.to_reference()
    with pytest.raises(NotImplementedError, match="Host"):
        prepare_scf_source(mf)
    with pytest.raises(NotImplementedError, match="Host"):
        mp.MP3(mf).run()
    mf.damp = .2
    with pytest.raises(RuntimeError, match="changed"):
        mp.MP2(mf).run()


def test_uhf_host_ri_uses_solved_spin_focks_without_reference(monkeypatch):
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", cart=False, spin=1, charge=1)
    mf = scf.UHF(mol, execution_device="cpu", integral_storage="packed", conv_tol=1.e-12,
                 conv_tol_grad=1.e-10).density_fit("weigend").run()
    assert mf.converged

    def forbidden(*args, **kwargs):
        pytest.fail("UMP2 must reuse solved UHF inputs without constructing a reference")

    monkeypatch.setattr(mf, "_ensure_reference", forbidden)
    expected = mp.UMP2(mf).run()
    source = from_scf(mf)
    inputs = mf._scf_inputs
    host = HostRIFactors(inputs.df_factors, mf.mo_coeff.shape[1])
    mf._scf_inputs = replace(inputs, df_factors=host)
    got = mp.MP2(mf).run()
    assert got.converged and expected.converged
    for actual, reference in zip(jax.tree.leaves(got.result), jax.tree.leaves(expected.result)):
        np.testing.assert_allclose(actual, reference, atol=1.e-11, rtol=1.e-11)
    data = from_scf(mf)
    assert data.nocc == (2, 1) and len(data.factors) == 2
    for actual, reference in zip(data.factors, source.factors):
        np.testing.assert_allclose(actual, reference, atol=1.e-12)
    with pytest.raises(NotImplementedError, match="Host"):
        prepare_scf_source(mf)
    with pytest.raises(NotImplementedError, match="Host"):
        mp.MP3(mf).run()
    with pytest.raises(NotImplementedError, match="Host"):
        mp.UMP2(mf, algorithm="series").run()
    mf.only_dfj = True
    with pytest.raises(NotImplementedError, match="RI-J"):
        mp.UMP2(mf).run()


def test_ump2_tiled_host_panels_keep_both_orbital_gradients_and_reuse_channels(monkeypatch):
    from jax._src import compiler
    from gradscf.mp.mp2 import evaluate_mp2

    n, q = 32, 127
    rng = np.random.default_rng(702)
    raw = rng.normal(scale=.02, size=(q, n*(n+1)//2))
    table = HostRIFactors(raw, n)
    coeff = jnp.asarray(np.linalg.qr(rng.normal(size=(2, n, 6)))[0])
    focks = (jnp.diag(jnp.arange(6, dtype=coeff.dtype)),) * 2
    cfg = mp.MPConfig(with_t2=False)
    calls = _observe_reads(monkeypatch)

    def prepare(c, factors, budget):
        return from_orbitals(c, focks, (3, 2), -1., df_factors=factors, max_memory=budget)

    def loss(c, factors, budget):
        return evaluate_mp2(prepare(c, factors, budget), cfg).e2

    with pytest.raises(ValueError, match="memory|workspace|budget"):
        prepare(coeff, table, .01)
    assert not calls
    expected = jax.value_and_grad(lambda c: loss(c, jnp.asarray(raw), 8.))(coeff)
    actual = jax.jit(jax.value_and_grad(lambda c: loss(c, table, .2)))(coeff)
    jax.block_until_ready(actual)
    assert calls and 0 < max(calls) < q and table.nbytes > 200_000
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1.e-11, atol=1.e-11)
    assert all(float(jnp.linalg.norm(g)) > 0 for g in actual[1])

    data = prepare(coeff, table, .2)
    first = jax.block_until_ready(evaluate_mp2(data, cfg))
    moved = data._replace(factors=tuple(1.1 * f for f in data.factors))
    with patch.object(compiler, "backend_compile_and_load",
                      wraps=compiler.backend_compile_and_load) as compile_program:
        updated = jax.block_until_ready(evaluate_mp2(moved, cfg))
    assert compile_program.call_count == 0
    np.testing.assert_allclose(updated.e2, first.e2 * 1.1**4, rtol=1.e-11, atol=1.e-12)
