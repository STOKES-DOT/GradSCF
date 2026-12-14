"""Public one-electron products from the single libcint interface."""
import jax
import jax.numpy as jnp
from ..libcint import bind_cartesian


def overlap_matrix(basis):return bind_cartesian(basis).evaluate('overlap')
def kinetic_matrix(basis):return bind_cartesian(basis).evaluate('kinetic')


def nuclear_attraction_matrix(basis,*,atom_coords=None,atom_charges=None):
    if (basis.atom_coords is None and atom_coords is None) or (basis.atom_charges is None and atom_charges is None):
        raise ValueError('Nuclear coordinates and charges are required.')
    return bind_cartesian(basis,atom_coords=atom_coords,
                          atom_charges=atom_charges).evaluate('nuclear')


def build_hcore(basis,*,atom_coords=None,atom_charges=None):
    return kinetic_matrix(basis)+nuclear_attraction_matrix(basis,atom_coords=atom_coords,atom_charges=atom_charges)


def overlap_hcore_matrices(basis,*,atom_coords=None,atom_charges=None):
    return overlap_matrix(basis),build_hcore(basis,atom_coords=atom_coords,atom_charges=atom_charges)


def dipole_matrix(basis,*,origin=None):return bind_cartesian(basis).evaluate('dipole',origin=origin)


def rinv_matrix(basis, *, origin, zeta=None, integral_device="auto"):
    """Potential about one point or a Gaussian source with static zeta in Bohr**-2."""
    return bind_cartesian(basis).rinv(origin, zeta, integral_device=integral_device)


def rinv_matrices(basis, origins, *, zeta=None, grid_chunk_size=128, integral_device="cpu"):
    """Tile grid potentials. Existing local HFX callers keep CPU integral placement.

    Request integral_device="gpu" for s–g CUDA grids or "auto" to follow
    the execution platform where the device recurrence is supported.
    """
    origins=jnp.asarray(origins,dtype=jnp.float64)
    if origins.ndim!=2 or origins.shape[1]!=3 or grid_chunk_size<1:
        raise ValueError('Expected grid origins (ngrid,3) and a positive tile size.')
    if not origins.shape[0]:return jnp.zeros((0,basis.nao,basis.nao),dtype=origins.dtype)
    binding = bind_cartesian(basis)
    tile = min(int(grid_chunk_size), origins.shape[0])
    limit = max(binding.plan.topology.angular_momenta)
    if integral_device != "cpu" and limit <= 4:
        from ..backends.native.one_electron import _indices
        # Bound Hermite temporaries per primitive pair as in SCF attraction.
        tile = min(tile, max(1, 1024 // _indices(2*limit)[0].shape[1]))
    # Select partial AO views before collecting the complete grid.
    return jax.lax.map(lambda point: binding.rinv(point, zeta, integral_device=integral_device),
                       origins, batch_size=tile)


def overlap_element(basis,i,j):return overlap_matrix(basis)[i,j]
def kinetic_element(basis,i,j):return kinetic_matrix(basis)[i,j]
def nuclear_attraction_element(basis,i,j,**kwargs):return nuclear_attraction_matrix(basis,**kwargs)[i,j]
def dipole_element(basis,i,j,*,axis,origin=None):return dipole_matrix(basis,origin=origin)[axis,i,j]


def rinv_element(basis, i, j, *, origin, zeta=None, integral_device="auto"):
    return rinv_matrix(basis, origin=origin, zeta=zeta, integral_device=integral_device)[i, j]


__all__=['overlap_matrix','kinetic_matrix','nuclear_attraction_matrix','build_hcore',
         'overlap_hcore_matrices','dipole_matrix','rinv_matrix','rinv_matrices',
         'overlap_element','kinetic_element','nuclear_attraction_element','dipole_element','rinv_element']
