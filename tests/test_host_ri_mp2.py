"""Host storage must stream Qov and never charge the host table as GPU data."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, mp, scf
from gradscf.ao2mo import MOIntegralProvider
from gradscf.ao2mo.scf import prepare_scf_source
from gradscf.integrals.molecular.host_ri import HostRIFactors
from gradscf.mp.integrals import from_scf, from_orbitals


def test_host_mo_tile_budget_and_coefficient_derivatives(monkeypatch):
    n, q = 32, 127
    rng = np.random.default_rng(701)
    raw = rng.normal(scale=.02, size=(q, n*(n+1)//2))
    table = HostRIFactors(raw, n)
    c = jnp.asarray(np.linalg.qr(rng.normal(size=(n, n)))[0])
    focks = (jnp.diag(jnp.arange(n, dtype=c.dtype)),)
    calls = []
    original = HostRIFactors.read

    def observe(self, start, count):
        calls.append(count)
        return original(self, start, count)

    monkeypatch.setattr(HostRIFactors, "read", observe)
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
