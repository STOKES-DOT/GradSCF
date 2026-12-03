"""Check frozen orbital formulas and inverse-archive provenance."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gradscf.model.autoxc.workflows.xc100.molecule import file_hash
from gradscf.model.autoxc.workflows.xc100.orbital_terms import FrozenOrbitalTerms


def _archive(tmp_path):
    from pyscf import gto, scf

    atoms = 'O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587'
    mol = gto.M(atom=atoms, basis='sto-3g', verbose=0)
    mean_field = scf.RHF(mol).run(conv_tol=1e-14, conv_tol_grad=1e-11)
    density = mean_field.make_rdm1()
    overlap, kinetic, nuclear = (mol.intor_symmetric(k)
                                 for k in ('int1e_ovlp', 'int1e_kin', 'int1e_nuc'))
    j = mean_field.get_j(dm=density)
    nao = mol.nao
    case = SimpleNamespace(
        system_id='mock', archive_hash='density', metadata_hash='metadata',
        atom_string=list(zip(['O', 'H', 'H'], mol.atom_coords())), basis_definitions='sto-3g',
        metadata=dict(nelec=mol.nelectron, charge=0, canonical_basis_sha256='basis'),
        arrays=dict(overlap=overlap, kinetic=kinetic, nuclear=nuclear, hartree=j, density=density,
                    atom_coords_bohr=mol.atom_coords(), spherical_to_cartesian=mol.cart2sph_coeff(),
                    source_to_canonical=np.eye(nao)),
    )
    fock = mean_field.get_fock(dm=density)
    energies, coeff = mean_field.eig(fock, overlap)
    occupations = mean_field.mo_occ
    reference_density = (coeff*occupations)@coeff.T
    data = dict(
        mo_coeff=coeff, mo_energy=energies, mo_occ=occupations, fock=fock,
        density_target=density, density_reference=reference_density, hartree_target=j,
        **{k: v for k, v in case.arrays.items() if k not in ('density', 'hartree')},
    )
    folder = tmp_path/case.system_id
    folder.mkdir()
    packed = folder/'archive.npz'
    np.savez_compressed(packed, **data)
    digest = file_hash(packed)
    name = f'orbitals-{digest}.npz'
    packed.rename(folder/name)
    metadata = dict(
        schema=1, status='qualified', layout='rks', spin=0, system=case.system_id,
        archive_sha256=case.archive_hash, archive_metadata_sha256=case.metadata_hash,
        canonical_basis_sha256='basis', orbitals_sha256=digest, orbitals_file=name,
        electrons=mol.nelectron, inverse_diagnostics=dict(
            valid=True, w_ref_hartree=float(occupations@energies-np.trace((fock-kinetic)@density)),
        ),
    )
    (folder/'metadata.json').write_text(json.dumps(metadata))
    return case, mean_field, folder/name


def test_frozen_exchange_and_pt2_match_independent_rhf(tmp_path):
    pytest.importorskip('pyscf')
    from pyscf import lib, mp

    with lib.with_omp_threads(1):
        case, mean_field, _ = _archive(tmp_path)
        provider = FrozenOrbitalTerms(case, tmp_path)
        exchange, energy = provider.exchange('coulomb', 'full', None)
        density = provider.reference['density_reference']
        assert not exchange.flags.writeable
        np.testing.assert_allclose(exchange, -.5*mean_field.get_k(dm=density), atol=1e-11, rtol=0.)
        assert energy == pytest.approx(.5*np.trace(density@exchange))
        independent = mp.MP2(mean_field).kernel(
            mo_energy=provider.reference['mo_energy'], mo_coeff=provider.reference['mo_coeff']
        )[0]
        assert provider.pt2('coulomb', 'full', None) == pytest.approx(independent, abs=1e-11)
        low, high = [provider.exchange('erf', s, .4)[0] for s in ('short', 'long')]
        np.testing.assert_allclose(low+high, exchange, atol=1e-11, rtol=0.)
        assert abs(provider.pt2('erf', 'cross', .4)) > 1e-6
        closed_spectrum = np.zeros(provider.mol.nao)
        with pytest.raises(ValueError, match='gapped'):
            provider.pt2_on_orbitals('coulomb', 'full', None,
                                     provider.reference['mo_coeff'], closed_spectrum)


def test_frozen_provider_rejects_missing_or_changed_archive(tmp_path):
    pytest.importorskip('pyscf')
    from pyscf import lib

    with lib.with_omp_threads(1):
        case, _, file = _archive(tmp_path)
        with pytest.raises(ValueError, match='No qualified inverse-KS orbital archive'):
            FrozenOrbitalTerms(case, tmp_path/'missing')
        with file.open('ab') as handle:
            handle.write(b'changed')
        with pytest.raises(ValueError, match='checksum'):
            FrozenOrbitalTerms(case, tmp_path)
