"""Fixed native shell masks permit reuse of a real RPA action across Ritz solves."""
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis
from gradscf.tddft import casida, execution, unrestricted
from gradscf.tddft.response import build_restricted_tdhf_operator
from gradscf.tddft._semilocal_response import SemilocalResponseFunctional
from test_direct_td_program_reuse import driver, reference


def _check_pairs(action, dim):
    assert action.reuse_linear_action
    z = jnp.asarray(np.random.default_rng(772).normal(size=(2, 2*dim)))
    swap = lambda v: jnp.concatenate(jnp.split(v, 2, axis=-1)[::-1], axis=-1)
    value = jax.jit(action)(z)
    np.testing.assert_allclose(action(swap(z)), -swap(value), atol=1e-11, rtol=1e-11)
    coeff = jnp.array([[.5, -.23], [-.7, .1]])
    np.testing.assert_allclose(action(coeff @ z), coeff @ value, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize('cutoff', [0., .08])
@pytest.mark.parametrize('projected', [False, True])
def test_native_restricted_linear_pairs(cutoff, projected):
    ref = reference()
    if projected:
        ref = replace(ref, direct_basis=ProjectedNativeDirectBasis(
            ref.direct_basis, jnp.eye(ref.direct_basis.nao) * .97))
    op = build_restricted_tdhf_operator(ref, SemilocalResponseFunctional("hf"),
        response_kernel_options=dict(two_electron_mode="direct", direct_tol=cutoff,
                                     integral_cache="none", direct_workers=1))
    _check_pairs(op, op.delta_eps.size)
    *_, h = casida._rpa_operators(op.delta_eps, op)
    assert h.reuse_linear_action


def test_native_reuse_excludes_unknown_providers_and_callbacks():
    class Custom(NativeDirectBasis):
        pass

    ref = reference()
    basis = ref.direct_basis
    custom = Custom(basis.plan, basis.parameters)
    hf = SemilocalResponseFunctional("hf")
    for provider in (custom, ProjectedNativeDirectBasis(custom, jnp.eye(basis.nao))):
        op = build_restricted_tdhf_operator(replace(ref, direct_basis=provider), hf)
        assert not op.reuse_linear_action

    class Opaque:
        exact_exchange_fraction = 0.
        def ao_kernel_action(self, molecule, density):
            return jnp.clip(density, -.2, .3)

    assert not build_restricted_tdhf_operator(ref, Opaque()).reuse_linear_action


def test_strict_cuda_direct_allows_program_reuse_without_cpu_eri_cache():
    from gradscf.tddft.response_options import _response_memory_inputs

    ref = reference()
    gpu = replace(ref, direct_basis=replace(ref.direct_basis, integral_device='gpu'))
    assert not execution._cacheable(driver(ref, True, cutoff=0., cache='auto')._build_solver())
    assert execution._cacheable(driver(gpu, True, cutoff=0., cache='auto')._build_solver())
    pbe = SemilocalResponseFunctional("pbe")
    assert not _response_memory_inputs(ref, pbe)['orbital_grid_bytes']
    fields = 4 * len(gpu.grid.weights) * gpu.mo_coeff.shape[-1]
    assert _response_memory_inputs(gpu, pbe)['orbital_grid_bytes'] == 8 * fields


def test_native_casida_vector_response_propagates_reuse(monkeypatch):
    from gradscf.solvers.eigen import structured_rpa

    calls = []
    solve = structured_rpa._davidson_lowest_tdhf

    def record(*args, **kwargs):
        calls.append(kwargs.get('reuse_linear_action', False))
        return solve(*args, **kwargs)

    monkeypatch.setattr(structured_rpa, '_davidson_lowest_tdhf', record)
    action = build_restricted_tdhf_operator(reference(), SemilocalResponseFunctional("hf"),
        response_kernel_options=dict(two_electron_mode="direct", integral_cache="none"))
    states = [casida.solve_casida_from_tdhf_operator(
        action.delta_eps, op, nstates=1, tda_gradient_mode="implicit_eigenvector",
        davidson_tol=1.e-9) for op in (action, lambda v: action(v))]
    assert calls == [True, False] and all(bool(s.converged) for s in states)
    np.testing.assert_allclose(states[0].excitation_energies, states[1].excitation_energies,
                               rtol=0., atol=2.e-11)


@pytest.mark.parametrize("beta", [0, 1])
def test_native_unrestricted_pairs_and_casida_flag(monkeypatch, beta):
    ref = reference()
    n = ref.direct_basis.nao
    occ = jnp.stack([jnp.arange(n) < 1, jnp.arange(n) < beta]).astype(jnp.float64)
    mol = SimpleNamespace(mo_coeff=ref.mo_coeff, mo_occ=occ, mo_energy=ref.mo_energy,
        nocc_alpha=1, nocc_beta=beta, direct_basis=ref.direct_basis,
        exact_exchange_fraction=1., ao=ref.ao, grid=ref.grid, rdm1=jax.vmap(jnp.diag)(occ))
    action, da, db = unrestricted.build_unrestricted_tdhf_operator(
        mol, "hf", response_kernel_options=dict(two_electron_mode="direct",
        direct_tol=.05, integral_cache="none", direct_workers=1))
    _check_pairs(action, da.size + db.size)
    calls = []
    solve = unrestricted.implicit_differential_davidson_lowest_tdhf

    def record(vind, **kwargs):
        calls.append(kwargs.get("reuse_linear_action", False))
        return solve(vind, **kwargs)

    monkeypatch.setattr(unrestricted, 'implicit_differential_davidson_lowest_tdhf', record)
    result = unrestricted.solve_unrestricted_casida_from_tdhf_operator(
        da, db, action, nstates=1, davidson_tol=1.e-9)
    assert bool(result.converged) and calls == [True]
