"""Relaxed highest-weight common-orbital GW geometry maps in atomic units."""

from numbers import Integral

import jax.numpy as jnp
import numpy as np

from gradscf import gw, scf
from gradscf._memory import resolve_memory_mb, tree_storage_bytes
from gradscf.ao2mo.frame import project_frame
from gradscf.gw._ro_conventional import common_eri
from gradscf.gw.ro import _ro_frequency
from gradscf.gw.g0w0 import _mo_factors
from gradscf.gw.outer_response import require_valid
from ._gw_geometry import geometry_auxiliary, geometry_factors, geometry_source
from .molecular_response import MolecularEnergy


class MolecularROGW:
    """Map nuclear coordinates (Bohr) to a relaxed high-spin ROGWResult.

    The input ROHF/ROKS orbitals define the closed, singly occupied and
    virtual subspaces. Projecting the anchor separately into each moving
    subspace fixes its internal gauge. The GW driver constructs the scalar
    or semicanonical poles and spin-resolved QP corrections. Only isolated
    block eigenvalues and smooth QP branches have individual derivatives.

    An auxiliary basis applies to post-SCF GW only. Without one, CD and
    analytic evGW use four-center MO tensors. The G0W0 poles reference
    or explicit conventional=False retains dense exact-pair factors.
    Pass the result to gradscf.bse.xbse for the spin-adapted static model.
    """

    def __init__(self, mf, *, starting_point="scalar", method="g0w0", frequency=None, wac=None,
                 auxbasis=None, conventional=None, max_aux=1024, max_memory=None, jk_backend=None,
                 forward="minimize", **controls):
        if not isinstance(mf, scf.ROKS):
            raise TypeError("MolecularROGW requires an ROHF/ROKS reference.")
        frequency, wac = _ro_frequency(frequency, wac, method)
        if wac is not None:
            controls["wac"] = wac
        mf._check_reference_source()
        self.max_memory = resolve_memory_mb(max_memory, mf)
        self.reference = MolecularEnergy(
            mf, _restricted_open=True, forward=forward, jk_backend=jk_backend,
            max_memory=self.max_memory, gradient_tolerance=1.e-10)
        self.coordinates = self.reference.coordinates
        occ = np.asarray(mf.mo_occ)
        self.order = np.argsort(-occ.astype(float), kind="stable")
        self.ncore = int(np.count_nonzero(occ == 2))
        self.nopen = int(np.count_nonzero(occ == 1))
        pole_reference = frequency == "poles" and method == "g0w0"
        if conventional is None:
            conventional = auxbasis is None and not pole_reference
        if conventional and (auxbasis is not None or pole_reference):
            raise ValueError("Conventional RO-GW excludes auxbasis and the G0W0 poles reference")
        self.conventional = conventional
        self.auxiliary = geometry_auxiliary(mf, self.reference, auxbasis)
        if not conventional:
            n = mf.mo_coeff.shape[0]
            q = self.auxiliary[0].auxiliary.nao if self.auxiliary else n*(n+1)//2
            if not isinstance(max_aux, Integral) or isinstance(max_aux, bool) or q > max_aux:
                raise ValueError("RO-GW factors exceed max_aux. Choose a smaller auxiliary basis.")
        self.options = dict(starting_point=starting_point, method=method, frequency=frequency,
                            max_aux=max_aux, max_memory=self.max_memory, **controls)

    def __call__(self, coordinates):
        """Return spin pole energies and neutral-response data in the moving common frame."""
        state, inputs = self.reference.solve_with_inputs(coordinates)
        require_valid(state.stationary, state.gradient_norm, "RO-GW reference")
        anchor = self.reference.coefficients[:, self.order]
        c = state.mo_coeff[:, self.order]
        overlap = inputs["overlap"]
        nocc = self.ncore+self.nopen
        occupied = project_frame(c[:, :nocc], anchor[:, :nocc], overlap, self.ncore)
        virtual = project_frame(c[:, nocc:], anchor[:, nocc:], overlap, 0)
        c = jnp.concatenate((occupied, virtual), axis=1)
        defect = jnp.max(jnp.abs(c.T @ overlap @ c-jnp.eye(c.shape[1])))
        require_valid(defect < 1.e-8, defect, "RO-GW orbital frame")
        owners = self.reference._memory_inputs(), coordinates, inputs, state, c
        if self.conventional:
            source = geometry_source(inputs)
            interaction = dict(eri=common_eri(c, source, self.max_memory,
                reserved_bytes=tree_storage_bytes(*owners, exclude=(source, c))))
        else:
            factors = geometry_factors(self.reference, coordinates, inputs, c, self.auxiliary,
                max_memory=self.max_memory, packed=True, reserved_bytes=tree_storage_bytes(*owners))
            interaction = dict(factors=_mo_factors(factors, c, max_memory=self.max_memory))
        result = gw.ro_gw_from_integrals(
            c.T @ state.fock_matrix @ c, c.T @ inputs["hcore"] @ c, **interaction,
            ncore=self.ncore, nopen=self.nopen, **self.options)
        # Only gaps within a diagonalized block enter its eigenvector response.
        cuts = jnp.arange(1, result.e0.shape[1])
        if result.starting_point == "scalar":
            within = (cuts != self.ncore) & (cuts != nocc)
        else:
            within = cuts != jnp.array([[nocc], [self.ncore]])
        gap = jnp.min(jnp.where(within, jnp.diff(result.e0), jnp.inf), initial=jnp.inf)
        require_valid(gap > 1.e-8, gap, "RO-GW isolated pole blocks")
        return result
