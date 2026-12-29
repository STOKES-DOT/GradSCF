"""Minimal-basis molecular drivers, including live amplitudes and cutoff selection."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dft, gto, tdscf
from gradscf.tddft._semilocal_response import SemilocalResponseFunctional
from gradscf.tddft.response_options import normalize_response_kernel_options
from gradscf.tdscf.ris import _exchange_window
from gradscf.tools.spectra import HARTREE_TO_EV


@pytest.fixture(scope="module")
def water():
    from gradscf.dft.xc import load_jax_xc, MissingJAXXCError
    try:
        load_jax_xc()
    except MissingJAXXCError:
        pytest.skip("PBE0 requires jax_xc")
    mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587", basis="sto-3g")
    mf = dft.RKS(mol, xc="pbe0", grids_level=0, init_guess="hcore",
                 jk_backend="direct", direct_scf_tol=0., direct_scf_workers=1,
                 conv_tol=1.e-12, conv_tol_grad=1.e-9, conv_tol_density=1.e-9).run()
    assert mf.converged
    return mf


def test_presets_are_explicit_and_do_not_change_ground_state(water, monkeypatch):
    ref = water.to_reference()
    def forbidden(*args):
        raise AssertionError("The minimal model has no explicit grid kernel")
    monkeypatch.setattr(SemilocalResponseFunctional, "grid_response_tensor", forbidden)
    for module, ranks in ((tdscf.ris, (3, 3)), (tdscf.risp, (6, 3))):
        td = module.TDA(water, aux_chunk_size=2, k_cutoff_ev=40.)
        td.kernel()
        assert td.converged
        state = td._solver.molecule
        assert (state.response_df_factors_j.shape[0], state.response_df_factors_k.shape[0]) == ranks
        assert state.response_df_metadata[-1] == (4, 2)
        assert state.mo_coeff is ref.mo_coeff
        assert ref.response_df_factors_j is None and ref.response_df_factors_k is None
        assert td._solver._memory_plan(3).grid_block_size == 0
        assert td._solver._memory_plan(3).ri_half_cache_bytes >= 2*3*7*4*8
    assert module.TDA(water, k_cutoff_ev=0)._response_options().ris_k_cutoff_ev is None
    pure = module.TDA(water, xc_functional="pbe", exclude_hydrogen=True)._build_solver()
    assert pure.molecule.response_df_factors_j.shape[0] == 4
    assert pure.molecule.response_df_factors_k is None


@pytest.mark.parametrize("driver", [tdscf.risp.TDA, tdscf.risp.TDDFT])
def test_weighted_energy_and_intensity_loss_vjp(water, driver):
    ref = driver(water)._build_solver().molecule

    def loss(scale):
        current = replace(ref, response_df_factors_j=scale * ref.response_df_factors_j)
        td = driver(current, xc_functional="pbe0", nstates=2, davidson_tol=1.e-10,
                    tda_gradient_mode="implicit_eigenvector", eigenvector_adjoint_tol=1.e-10)
        td.kernel()
        return .4*td.e[0] + td.oscillator_strength()[0]

    t = jnp.asarray(1.)
    h = 2.e-5
    observed = jax.jit(jax.grad(loss))(t)
    expected = (loss(t+h) - loss(t-h))/(2*h)
    assert abs(expected) > 1.e-6
    np.testing.assert_allclose(observed, expected, rtol=2.e-6, atol=2.e-8)


def test_exchange_window_and_stale_fit_guards(water):
    ref = water.to_reference()
    energies = jnp.array([-90., -24., -18., -15., -7., 4., 23.]) / HARTREE_TO_EV
    ref = replace(ref, mo_energy=energies, mo_coeff=water.mo_coeff, mo_occ=water.mo_occ)
    assert _exchange_window(ref, 25.) == (3, 1)
    with pytest.raises(ValueError, match="HOMO-LUMO"):
        _exchange_window(ref, 10.)
    with pytest.raises(ValueError, match="canonical"):
        jax.jit(lambda x: _exchange_window(replace(ref, mo_energy=x), 25.))(energies)
    for key, value in [('ris_k_cutoff_ev', -1), ('ris_theta', np.nan),
                        ('ris_aux_chunk_size', .5), ('ris_exclude_hydrogen', 1)]:
        with pytest.raises(ValueError, match=key):
            normalize_response_kernel_options({"two_electron_mode": "risp", key: value})
    prepared = tdscf.risp.TDA(water)._build_solver().molecule
    with pytest.raises(ValueError, match="do not match"):
        tdscf.ris.TDA(prepared, xc_functional="pbe0").kernel()


def test_response_fit_signature_round_trips_in_cache(water, tmp_path):
    h5py = pytest.importorskip("h5py")
    from gradscf.data.hdf5_cache import write_restricted_molecule, read_restricted_molecule

    original = tdscf.ris.TDA(water, k_cutoff_ev=40.)._build_solver().molecule
    with h5py.File(tmp_path/"fit.h5", "w") as file:
        write_restricted_molecule(file, original)
        cached = read_restricted_molecule(file)
    assert cached.response_df_metadata == original.response_df_metadata
    assert hash(cached.response_df_metadata) == hash(original.response_df_metadata)
