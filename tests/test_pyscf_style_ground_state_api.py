import importlib
from pathlib import Path
import types

import jax.numpy as jnp
import pytest

from gradscf import gto, scf


def test_gto_m_stores_pyscf_style_molecule_fields():
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="sto-3g",
        unit="Angstrom",
        charge=0,
        spin=0,
        cart=True,
        verbose=0,
    )

    assert mol.atom.startswith("O")
    assert mol.basis == "sto-3g"
    assert mol.unit == "Angstrom"
    assert mol.charge == 0
    assert mol.spin == 0
    assert mol.cart is True
    assert mol.verbose == 0
    assert mol.nelectron == 10
    assert mol.to_spec().symbols == ("O", "H", "H")


def test_rks_kernel_runs_ground_state_without_building_reference(monkeypatch):
    captured = {}
    cache_calls = []

    def forbidden_reference_builder(**kwargs):
        raise AssertionError("RKS.kernel() should not build a response reference")

    def fake_cache(**kwargs):
        cache_calls.append(kwargs)
        return kwargs["cache_dir"]

    def fake_inputs(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(
            geometry_is_traced=False,
            integral_backend="libcint",
            grid_ao_backend=kwargs["grid_ao_backend"],
            direct_basis=None,
            as_rks_kwargs=lambda *, config: {
                "overlap": "s",
                "hcore": "h",
                "eri": "eri",
                "eri_pair_matrix": None,
                "nelectron": 2,
                "nuclear_repulsion": 0.7,
                "ao": "ao",
                "ao_deriv1": "ao_deriv1",
                "grid_weights": "weights",
                "df_factors": None,
                "direct_basis": None,
                "init_mo_coeff": None,
                "init_mo_occ": None,
                "init_mo_energy": None,
            },
        )

    def fake_runner(**kwargs):
        assert kwargs["config"].xc_spec == "pbe"
        return types.SimpleNamespace(
            total_energy=-76.0,
            mo_energy="mo_energy",
            mo_coeff="mo_coeff",
            mo_occ="mo_occ",
            density_matrix="density",
            converged=True,
            cycles=7,
        )

    monkeypatch.setattr(
        "gradscf.scf.facade._build_restricted_reference",
        forbidden_reference_builder,
    )
    monkeypatch.setattr("gradscf.scf.facade.configure_jax_persistent_cache", fake_cache)
    monkeypatch.setattr(
        "gradscf.scf.facade.build_rks_integral_inputs",
        fake_inputs,
        raising=False,
    )
    monkeypatch.setattr(
        "gradscf.scf.facade.run_rks_from_integrals",
        fake_runner,
        raising=False,
    )

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mf = scf.RKS(mol, xc="pbe")
    energy = mf.kernel()

    assert energy == -76.0
    assert mf.e_tot == -76.0
    assert mf.reference is None
    assert mf.mo_energy == "mo_energy"
    assert mf.mo_coeff == "mo_coeff"
    assert mf.mo_occ == "mo_occ"
    assert mf.converged is True
    assert captured["atom"].symbols == ("H", "H")
    assert captured["basis"] == "sto-3g"
    assert captured["xc_spec"] == "pbe"
    assert captured["init_guess"] == "hcore"
    assert captured.get("integral_backend", "libcint") == "libcint"
    assert captured["libcint_geometry_grad_policy"] == "analytic"
    assert captured["config"].jk_backend == "full"
    assert captured["include_dipole_integrals"] is False
    assert len(cache_calls) == 1


def test_rks_lazy_reference_passes_hfx_feature_options(monkeypatch):
    captured = {}

    def fake_builder(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(
            mf_energy=-76.0,
            mo_energy=None,
            mo_coeff=None,
            mo_occ=None,
        )

    monkeypatch.setattr(
        "gradscf.scf.facade._build_restricted_reference",
        fake_builder,
    )

    mf = scf.RKS(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", cart=True))
    mf.compute_local_hfx_features = True
    mf.compute_local_hfx_aux = True
    mf.hfx_omega_values = (0.0, 0.4)
    mf.hfx_chunk_size = 128
    mf.e_tot = -76.0
    mf.converged = True
    mf._cached_scf_key = mf._scf_signature()
    mf._cached_orbital_key = mf._orbital_signature()
    reference = mf.to_reference()

    assert reference.mf_energy == -76.0
    assert captured["compute_local_hfx_features"] is True
    assert captured["compute_local_hfx_aux"] is True
    assert captured["hfx_omega_values"] == (0.0, 0.4)
    assert captured["hfx_chunk_size"] == 128


def test_tdscf_builds_reference_lazily_after_ground_state_kernel(monkeypatch):
    def fake_builder(**kwargs):
        return types.SimpleNamespace(
            mf_energy=-1.0,
            mo_energy="ref_mo_energy",
            mo_coeff=jnp.eye(2),
            mo_occ=jnp.array([1.0, 0.0]),
        )

    monkeypatch.setattr(
        "gradscf.scf.facade._build_restricted_reference",
        fake_builder,
    )

    mf = scf.RKS(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g"))
    mf.e_tot = -1.0
    mf.converged = True
    mf._cached_scf_key = mf._scf_signature()
    mf._cached_orbital_key = mf._orbital_signature()

    td = mf.TDA()

    assert mf.reference is None
    assert td.reference is mf.reference
    assert mf.reference.mf_energy == -1.0


def test_uks_kernel_forwards_spherical_default_without_building_reference(monkeypatch):
    captured = {}
    cache_calls = []

    def fake_inputs(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(as_uks_kwargs=lambda *, config: {})

    def fake_runner(**kwargs):
        assert kwargs["config"].xc_spec == "pbe"
        return types.SimpleNamespace(
            total_energy=-39.0,
            mo_energy_alpha=jnp.zeros(1),
            mo_energy_beta=jnp.zeros(1),
            mo_coeff_alpha=jnp.eye(1),
            mo_coeff_beta=jnp.eye(1),
            mo_occ_alpha=jnp.ones(1),
            mo_occ_beta=jnp.zeros(1),
            converged=True,
        )

    def forbidden_reference_builder(**kwargs):
        raise AssertionError("UKS.kernel() should not build a response reference")

    def fake_cache(**kwargs):
        cache_calls.append(kwargs)
        return kwargs["cache_dir"]

    monkeypatch.setattr(
        "gradscf.scf.facade._build_unrestricted_reference",
        forbidden_reference_builder,
    )
    monkeypatch.setattr("gradscf.scf.builders.build_uks_integral_inputs", fake_inputs)
    monkeypatch.setattr("gradscf.scf.builders.run_uks_from_integrals", fake_runner)
    monkeypatch.setattr("gradscf.scf.facade.configure_jax_persistent_cache", fake_cache)

    mol = gto.M(atom="O 0 0 0", basis="sto-3g", spin=2)
    mf = scf.UKS(mol, xc="pbe")
    energy = mf.kernel()

    assert energy == -39.0
    assert vars(mf).get("reference") is None
    assert captured["atom"].symbols == ("O",)
    assert captured["basis"] == "sto-3g"
    assert captured["xc_spec"] == "pbe"
    assert captured["cart"] is False
    assert captured.get("integral_backend", "libcint") == "libcint"
    assert captured["libcint_geometry_grad_policy"] == "analytic"
    assert captured["config"].max_cycle == mf.max_cycle
    assert len(cache_calls) == 1


def test_rks_run_and_backend_helpers(monkeypatch):
    monkeypatch.setattr(
        "gradscf.scf.facade.build_rks_integral_inputs",
        lambda **kwargs: types.SimpleNamespace(
            geometry_is_traced=False,
            integral_backend="libcint",
            grid_ao_backend=kwargs["grid_ao_backend"],
            as_rks_kwargs=lambda *, config: {},
        ),
    )
    monkeypatch.setattr(
        "gradscf.scf.facade.run_rks_from_integrals",
        lambda **kwargs: types.SimpleNamespace(
            total_energy=-1.0,
            mo_energy=None,
            mo_coeff=None,
            mo_occ=None,
            converged=True,
        ),
    )

    mf = scf.RKS(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g"))

    assert mf.density_fit() is mf
    assert mf.jk_backend == "df"
    assert mf.direct_scf() is mf
    assert mf.jk_backend == "direct"
    assert mf.run() is mf
    assert mf.e_tot == -1.0


def test_nuc_grad_method_reports_explicit_scf_gradient_is_disabled():
    mf = scf.RKS(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g"))
    with pytest.raises(NotImplementedError, match="implicit-differential"):
        mf.nuc_grad_method().kernel()


def test_top_level_import_exposes_gto_and_scf_modules():
    assert importlib.import_module("gradscf.gto") is gto
    assert importlib.import_module("gradscf.scf") is scf


def test_real_rks_kernel_smoke_sto3g_h2():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mf = scf.RKS(mol, xc="pbe")
    mf.max_cycle = 4
    energy = mf.kernel()

    assert energy < 0.0
    assert mf.reference is None
    assert mf.mo_coeff is not None


def test_real_rks_kernel_smoke_sto3g_water():
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="sto-3g",
    )
    mf = scf.RKS(mol, xc="pbe")
    mf.max_cycle = 6
    energy = mf.kernel()

    assert energy < -50.0
    assert mf.reference is None
    assert mf.mo_coeff is not None
