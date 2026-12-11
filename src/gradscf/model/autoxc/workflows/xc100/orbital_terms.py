"""Frozen inverse-KS exact exchange and doubles-only PT2 channels for XC100."""

from functools import lru_cache
import json
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.special import roots_laguerre

from gradscf._memory import validate_memory_mb
from .molecule import file_hash


GAP_TOLERANCE = 1e-7
YUKAWA_NODES = 128


def _kernel_key(kernel, range_, scale, *, pt2=False):
    if kernel == 'coulomb' and range_ == 'full' and scale is None:
        return kernel, range_, None
    ranges = {'short', 'long', 'cross'} if pt2 else {'short', 'long'}
    if (kernel not in {'erf', 'yukawa'} or range_ not in ranges
            or isinstance(scale, bool) or not isinstance(scale, Real)
            or not isfinite(scale) or scale <= 0):
        raise ValueError('Invalid frozen-orbital Coulomb kernel or range scale')
    return kernel, range_, float(scale)


@lru_cache(maxsize=1)
def _laguerre():
    # (1-exp(-scale*r))/r = integral exp(-t) erf(scale*r/(2*sqrt(t)))/r dt.
    return roots_laguerre(YUKAWA_NODES)


def _yukawa_nodes(scale):
    nodes, weights = _laguerre()
    return zip(scale/(2*np.sqrt(nodes)), weights)


def _load_reference(case, reference_root):
    folder = Path(reference_root)/case.system_id
    try:
        metadata = json.loads((folder/'metadata.json').read_text())
    except FileNotFoundError as exc:
        raise ValueError(f'No qualified inverse-KS orbital archive for XC100 {case.system_id}') from exc
    if (metadata.get('schema') != 1 or metadata.get('status') != 'qualified'
            or metadata.get('layout') != 'rks' or metadata.get('spin') != 0
            or metadata.get('system') != case.system_id
            or metadata.get('archive_sha256') != case.archive_hash
            or metadata.get('archive_metadata_sha256') != case.metadata_hash
            or metadata.get('canonical_basis_sha256') != case.metadata['canonical_basis_sha256']):
        raise ValueError(f'Inverse-KS archive provenance differs for XC100 {case.system_id}')

    digest = metadata.get('orbitals_sha256', '')
    filename = metadata.get('orbitals_file')
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)
            or filename != f'orbitals-{digest}.npz' or file_hash(folder/filename) != digest):
        raise ValueError('Inverse-KS orbital file does not match its archive checksum')
    required = {
        'overlap': 'overlap',
        'density_target': 'density',
        'kinetic': 'kinetic',
        'nuclear': 'nuclear',
        'hartree_target': 'hartree',
        'atom_coords_bohr': 'atom_coords_bohr',
        'spherical_to_cartesian': 'spherical_to_cartesian',
        'source_to_canonical': 'source_to_canonical',
    }
    with np.load(folder/filename, allow_pickle=False) as data:
        for key, source in required.items():
            if not np.array_equal(data[key], case.arrays[source]):
                raise ValueError(f'Inverse-KS archive differs from XC100 input {source}')
        reference = {key: data[key] for key in
                     ('mo_coeff', 'mo_energy', 'mo_occ', 'fock', 'overlap', 'density_reference')}
    if any(x.dtype.kind not in 'fiu' or not np.isfinite(x).all() for x in reference.values()):
        raise ValueError('Inverse-KS orbitals and Fock matrix must be finite and real')

    overlap = reference['overlap']
    coeff, energies, occ = (reference[k] for k in ('mo_coeff', 'mo_energy', 'mo_occ'))
    fock, density = reference['fock'], reference['density_reference']
    nao = overlap.shape[0]
    electrons = case.metadata['nelec']
    nocc = electrons//2
    if (metadata.get('electrons') != electrons or electrons != 2*nocc or not 0 < nocc < nao
            or coeff.shape != (nao, nao) or fock.shape != (nao, nao)
            or density.shape != (nao, nao) or energies.shape != (nao,)
            or not np.array_equal(occ, np.r_[np.full(nocc, 2.), np.zeros(nao-nocc)])
            or np.any(np.diff(energies) < -1e-8)
            or energies[nocc] - energies[nocc-1] <= GAP_TOLERANCE):
        raise ValueError('Inverse-KS archive has no complete gapped closed-shell spectrum')
    if (not np.allclose(coeff.T@overlap@coeff, np.eye(nao), atol=1e-9, rtol=0.)
            or not np.allclose((coeff*occ)@coeff.T, density, atol=1e-9, rtol=0.)
            or not np.allclose(fock, fock.T, atol=1e-9, rtol=0.)
            or not np.allclose(coeff.T@fock@coeff, np.diag(energies), atol=1e-8, rtol=0.)):
        raise ValueError('Inverse-KS density and eigensystem fail AO validation')

    diagnostics = metadata.get('inverse_diagnostics', {})
    w_reference = diagnostics.get('w_ref_hartree')
    w_rebuilt = occ@energies - np.einsum('ij,ji->', fock-case.arrays['kinetic'], case.arrays['density'])
    if (diagnostics.get('valid') is not True or not isinstance(w_reference, Real)
            or not isfinite(w_reference) or not np.isclose(w_reference, w_rebuilt, atol=1e-8, rtol=1e-12)):
        raise ValueError('Inverse-KS archive has no validated Wu–Yang reference score')
    for array in reference.values():
        array.flags.writeable = False
    return reference, digest, float(w_reference)


def _doubles_energy(blocks, energies, nocc):
    """Accumulate closed-shell PT2 over one occupied row of ovov at a time."""
    occupied, virtual = energies[:nocc], energies[nocc:]
    if np.min(virtual) - np.max(occupied) <= GAP_TOLERANCE:
        raise ValueError('PT2 requires a gapped occupied–virtual spectrum')
    nv = len(virtual)
    virtual_sum = virtual[:, None, None] + virtual[None, None, :]
    energy = 0.
    for i, e_i in enumerate(occupied):
        integral = blocks(i).reshape(nv, nocc, nv)
        denominator = e_i + occupied[None, :, None] - virtual_sum
        numerator = integral*(2*integral - integral.swapaxes(0, 2))
        energy += np.sum(numerator/denominator)
    if not np.isfinite(energy):
        raise ValueError('Nonfinite frozen-orbital PT2 energy')
    return float(energy)


def pt2_doubles(eri, coefficients, energies, nocc):
    """Evaluate doubles-only PT2 using bounded caller-owned packed Coulomb ERIs."""
    from pyscf import ao2mo
    occ, vir = coefficients[:, :nocc], coefficients[:, nocc:]
    nv = vir.shape[1]
    ovov = ao2mo.general(eri, (occ, vir, occ, vir), compact=False)
    return _doubles_energy(lambda i: ovov[i*nv:(i+1)*nv], energies, nocc)


class FrozenOrbitalTerms:
    """Cache small operator and energy terms for one qualified closed-shell system.

    Full Coulomb and erf-restricted exchange use shell-direct K builds. PT2
    transforms only ovov and streams occupied blocks from a temporary HDF5 file.
    Yukawa uses a fixed positive quadrature over erf kernels. The small-system
    packed Yukawa PT2 route is guarded by the explicit memory budget.
    """

    def __init__(self, case, reference_root, *, max_memory=256.):
        try:
            from pyscf import gto
        except ImportError as exc:
            raise ImportError('Frozen XC100 orbital channels require the PySCF extra') from exc
        self.case = case
        self.max_memory = validate_memory_mb(max_memory)
        self.reference, self.fingerprint, self.w_reference = _load_reference(case, reference_root)
        self.nocc = case.metadata['nelec']//2
        self.mol = gto.M(atom=case.atom_string, basis=case.basis_definitions,
                         charge=case.metadata['charge'], spin=0, unit='Bohr', cart=False,
                         verbose=0, max_memory=self.max_memory)
        if not np.allclose(self.mol.intor_symmetric('int1e_ovlp'), self.reference['overlap'],
                           atol=1e-10, rtol=0.):
            raise ValueError('PySCF spherical AO convention differs from XC100 archive')
        self._exchange_cache = lru_cache(maxsize=8)(self._exchange_channel)
        self._pt2_cache = lru_cache(maxsize=16)(self._pt2_channel)
        self._pt2_operator_cache = lru_cache(maxsize=8)(self._pt2_operator_channel)

    def exchange(self, kernel, range, scale):
        """Return the frozen hybrid AO operator -K/2 and its exchange energy."""
        return self._exchange_cache(*_kernel_key(kernel, range, scale))

    def _exchange_channel(self, kernel, range_, scale):
        from pyscf.scf.hf import get_jk
        density = self.reference['density_reference']
        mol = self.mol.copy()

        def operator(omega):
            return -.5*get_jk(mol, density, with_j=False, omega=omega)[1]

        if 8*8*density.size > self.max_memory*1e6:
            raise ValueError('Frozen exchange matrices exceed max_memory')
        if kernel == 'coulomb':
            matrix = operator(None)
        elif kernel == 'erf':
            matrix = operator(scale if range_ == 'long' else -scale)
        else:
            matrix = np.zeros_like(density)
            # The weighted sum of the complementary erfc kernels gives short range.
            sign = 1 if range_ == 'long' else -1
            for width, weight in _yukawa_nodes(scale):
                matrix += weight*operator(sign*width)
        matrix = .5*(matrix+matrix.T)
        energy = .5*np.einsum('ij,ji->', matrix, density)
        if not np.isfinite(matrix).all() or not np.isfinite(energy):
            raise ValueError('Nonfinite frozen HF exchange')
        matrix.flags.writeable = False
        return matrix, float(energy)

    def _packed_bytes(self):
        n = self.mol.nao
        pairs = n*(n+1)//2
        return 8*pairs*(pairs+1)//2

    def packed_eri(self, kernel, range, scale):
        """Provide s8 integrals for bounded in-core response calculations."""
        kernel, range_, scale = _kernel_key(kernel, range, scale)
        if 3*self._packed_bytes() > self.max_memory*1e6:
            raise ValueError('Packed frozen orbital integrals exceed max_memory')
        mol = self.mol.copy()
        if kernel == 'coulomb':
            return mol.intor('int2e_sph', aosym='s8')
        sign = 1 if range_ == 'long' else -1
        if kernel == 'erf':
            with mol.with_range_coulomb(sign*scale):
                return mol.intor('int2e_sph', aosym='s8')
        result = np.zeros(self._packed_bytes()//8)
        for width, weight in _yukawa_nodes(scale):
            with mol.with_range_coulomb(sign*width):
                result += weight*mol.intor('int2e_sph', aosym='s8')
        return result

    def pt2(self, kernel, range, scale):
        """Return a frozen canonical-orbital doubles energy in Hartree."""
        return self._pt2_cache(*_kernel_key(kernel, range, scale, pt2=True))

    def pt2_operator(self, kernel, range, scale):
        """Return the frozen approximate local AO PT2 OEP."""
        operator, _ = self._pt2_operator_cache(*_kernel_key(kernel, range, scale, pt2=True))
        return operator

    def pt2_operator_diagnostics(self, kernel, range, scale):
        """Return diagnostics from the same calculation used for the cached OEP."""
        _, diagnostics = self._pt2_operator_cache(*_kernel_key(kernel, range, scale, pt2=True))
        return dict(diagnostics)

    def _pt2_operator_channel(self, kernel, range_, scale):
        from .pt2_ad import pt2_fock_gradient
        from .pt2_ad_integrals import frozen_ov_integrals
        from .pt2_oep import pt2_oep

        components = (((1., 'coulomb', 'full', None), (-1., kernel, 'long', scale),
                       (-1., kernel, 'short', scale)) if range_ == 'cross'
                      else ((1., kernel, range_, scale),))
        energies = self.reference['mo_energy']
        gradient = np.zeros((len(energies), len(energies)))
        widths = []
        try:
            for weight, interaction, region, width in components:
                with frozen_ov_integrals(self, interaction, region, width) as integrals:
                    contribution, ad_info = pt2_fock_gradient(
                        integrals, energies, self.nocc, max_memory=self.max_memory
                    )
                gradient += weight * contribution
                widths.append(ad_info)
        except MemoryError as exc:
            raise ValueError(
                f'PT2-OEP AD exceeds the {self.max_memory:g} MB workspace '
                f'for XC100 {self.case.system_id}: {exc}'
            ) from exc
        operator, diagnostics = pt2_oep(self.case, self.reference, fock_gradient=gradient)
        diagnostics.update(
            ad_virtual_block_size=min(info['ad_virtual_block_size'] for info in widths),
            ad_occupied_block_size=min(info['ad_occupied_block_size'] for info in widths),
            ad_workspace_limit_mb=self.max_memory,
        )
        operator = np.asarray(operator)
        operator.flags.writeable = False
        return operator, diagnostics

    def _pt2_channel(self, kernel, range_, scale):
        if range_ == 'cross':
            return (
                self.pt2('coulomb', 'full', None)
                - self.pt2(kernel, 'long', scale)
                - self.pt2(kernel, 'short', scale)
            )
        return self.pt2_on_orbitals(kernel, range_, scale, self.reference['mo_coeff'],
                                    self.reference['mo_energy'])

    def pt2_on_orbitals(self, kernel, range, scale, coefficients, energies):
        """Evaluate the selected kernel at a perturbed gapped orbital reference."""
        from pyscf import ao2mo, lib

        kernel, range_, scale = _kernel_key(kernel, range, scale, pt2=True)
        coefficients, energies = np.asarray(coefficients), np.asarray(energies)
        if (coefficients.shape != (self.mol.nao, self.mol.nao) or energies.shape != (self.mol.nao,)
                or np.iscomplexobj(coefficients) or np.iscomplexobj(energies)
                or not np.isfinite(coefficients).all() or not np.isfinite(energies).all()):
            raise ValueError('PT2 requires a complete finite real orbital spectrum')
        if range_ == 'cross':
            return (
                self.pt2_on_orbitals('coulomb', 'full', None, coefficients, energies)
                - self.pt2_on_orbitals(kernel, 'long', scale, coefficients, energies)
                - self.pt2_on_orbitals(kernel, 'short', scale, coefficients, energies)
            )
        occ, vir = coefficients[:, :self.nocc], coefficients[:, self.nocc:]
        nv = vir.shape[1]
        if np.min(energies[self.nocc:])-np.max(energies[:self.nocc]) <= GAP_TOLERANCE:
            raise ValueError('PT2 requires a gapped occupied–virtual spectrum')
        budget = self.max_memory*1e6
        row_workspace = 8*5*self.nocc*nv**2
        if row_workspace > .5*budget:
            raise ValueError('Frozen PT2 occupied-row workspace exceeds max_memory')
        if kernel == 'yukawa':
            pairs = self.mol.nao*(self.mol.nao+1)//2
            ov = self.nocc*nv
            if 3*self._packed_bytes()+16*ov*(pairs+ov)+row_workspace > budget:
                raise ValueError('Packed Yukawa PT2 workspace exceeds max_memory')
            eri = self.packed_eri(kernel, range_, scale)
            return pt2_doubles(eri, coefficients, energies, self.nocc)

        omega = None if kernel == 'coulomb' else (scale if range_ == 'long' else -scale)
        mol = self.mol.copy()
        with lib.H5TmpFile() as scratch:
            with mol.with_range_coulomb(omega):
                ao2mo.general(mol, (occ, vir, occ, vir), scratch, compact=False,
                              max_memory=.5*self.max_memory)
            integrals = scratch['eri_mo']
            return _doubles_energy(lambda i: integrals[i*nv:(i+1)*nv], energies, self.nocc)
