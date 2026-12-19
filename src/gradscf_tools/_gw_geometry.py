"""Moving molecular Coulomb sources for fixed-primitive GW geometry maps."""
from dataclasses import replace

import numpy as np

from gradscf._memory import array_device, tree_storage_bytes, workspace_bytes
from gradscf.gw.integrals import _auxiliary_plan
from gradscf.integrals.molecular.density_fitting import unpack_factors
from gradscf.integrals.molecular.factorization import eri_pair_matrix_to_df_factors_traceable


def geometry_auxiliary(mf, reference, auxbasis):
    """Build the integral topology once. Both sets of shell centers move."""
    if auxbasis is None:
        return None
    plan, orbital, aux = _auxiliary_plan(mf, auxbasis)
    return plan, orbital, aux, reference.center_owners(aux)


def geometry_factors(reference, coordinates, inputs, coefficients, auxiliary, *,
                     max_memory, reserved_bytes=0, tol=1.e-12, packed=False):
    """Whiten the moving RI integrals or build exact AO factors where required."""
    n = coefficients.shape[-2]
    pairs = n*(n+1)//2
    if auxiliary is not None:
        plan, orbital, aux, owners = auxiliary
        q = plan.auxiliary.nao
        workspace_bytes(max_memory, device=array_device(coordinates),
                        resident_bytes=reserved_bytes+tree_storage_bytes(orbital, aux)
                        +8*(5*q*pairs+8*q*q+(0 if packed else 2*q*n*n)))

        def moving(basis, indices):
            return replace(basis, centers=coordinates[indices], nuclear_coords=coordinates)
        factors = plan.geometry_factors(moving(orbital, reference.owners),
                                        moving(aux, owners), lindep=tol)
        return factors if packed else unpack_factors(factors, n)

    workspace_bytes(max_memory, device=array_device(coordinates),
                    resident_bytes=reserved_bytes+8*(5*pairs*pairs+2*pairs*n*n))
    direct, eri = inputs.get("direct_basis"), inputs.get("eri")
    if direct is not None:
        if getattr(direct, "integral_device", None) == "gpu" or not hasattr(direct, "response_eri_pair_matrix"):
            raise NotImplementedError("This direct basis requires an explicit post-SCF GW auxbasis")
        pair = direct.response_eri_pair_matrix()
    elif eri.ndim == 2:
        pair = eri
    else:
        rows, cols = np.tril_indices(n)
        pair = eri[rows, cols][:, rows, cols]
    return eri_pair_matrix_to_df_factors_traceable(pair, nao=n, tol=tol)


def geometry_source(inputs, *, cache_small=False, available=0):
    """Keep one bounded CPU pair buffer when repeated direct shell walks dominate."""
    direct = inputs.get("direct_basis")
    if direct is None:
        eri = inputs["eri"]
        return {"eri_pair_matrix" if eri.ndim == 2 else "eri": eri}
    if (cache_small and hasattr(direct, "response_eri_pair_matrix")
            and direct.integral_device in ("auto", "cpu")):
        pair = direct.nao*(direct.nao+1)//2
        if 8*pair**2 <= min(1 << 20, available//32):
            return dict(eri_pair_matrix=direct.response_eri_pair_matrix())
    return dict(direct_basis=direct)
