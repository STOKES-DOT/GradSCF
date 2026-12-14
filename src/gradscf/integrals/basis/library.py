"""Named and explicit basis construction."""
from .data import load_basis_from_snapshot
from .types import BasisTopology, BasisParameters

def prepare_basis(atom, basis, *, unit="Angstrom", charge=0, spin=0, cart=True):
    """Parse a named/raw basis once into static topology and raw JAX parameters.

    Parameters are not sorted or normalized here. Subsequent evaluations use
    the supplied parameter arrays and include their normalization derivatives.
    Nuclear charges are host-static nonnegative int32 values; zero-charge
    centers supplied through ``MoleculeSpec`` are preserved.
    """
    import jax.numpy as jnp
    import numpy as np
    from gradscf.data.molecule import MoleculeSpec, parse_molecule_spec

    spec = atom if isinstance(atom, MoleculeSpec) else parse_molecule_spec(
        atom, unit=unit, charge=charge, spin=spin)
    charge_error = "Basis nuclear charges must be static nonnegative int32 integers, one per atom."
    try:
        charges = np.asarray(spec.charges)
    except (TypeError, ValueError) as exc:
        raise ValueError(charge_error) from exc
    if (charges.shape != (len(spec.symbols),) or charges.dtype.kind not in "iuf"
            or not np.all(np.isfinite(charges)) or np.any(charges < 0)
            or np.any(charges > np.iinfo(np.int32).max)
            or np.any(charges != np.trunc(charges))):
        raise ValueError(charge_error)

    def parse(blocks, *, named=False):
        for block in blocks:
            l, rows = int(block[0]), block[1:]
            if not rows or not isinstance(rows[0], (list, tuple)):
                raise ValueError("Expected nonrelativistic [l, [exponent, coefficients...], ...] shells.")
            # Snapshot rows are host literals. Split them before device placement
            # to avoid two compiled slices for every distinct shell shape.
            data = np.asarray(rows) if named else jnp.asarray(rows)
            if data.ndim != 2 or data.shape[1] < 2:
                raise ValueError("Each primitive requires an exponent and contraction coefficients.")
            yield l, jnp.asarray(data[:, 0]), jnp.asarray(data[:, 1:])

    # Named shells share immutable leaves only within this binding. Each
    # occurrence still has a separate slot in the differentiable PyTree.
    templates = {}
    ls, nprim, nctr, exponents, coefficients, owners = [], [], [], [], [], []
    for i, symbol in enumerate(spec.symbols):
        value = basis[symbol] if isinstance(basis, dict) else basis
        if isinstance(value, str):
            if symbol not in templates:
                templates[symbol] = tuple(parse(load_basis_from_snapshot(value, symbol), named=True))
            shells = templates[symbol]
        else:
            shells = parse(value)
        for l, alpha, c in shells:
            ls.append(l)
            nprim.append(alpha.shape[0])
            nctr.append(c.shape[1])
            exponents.append(alpha)
            coefficients.append(c)
            owners.append(i)
    topology = BasisTopology(tuple(ls), tuple(nprim), tuple(nctr),
                              tuple(int(z) for z in charges), bool(cart))
    xyz = jnp.asarray(spec.coords_bohr)
    parameters = BasisParameters(tuple(exponents), tuple(coefficients),
                                 xyz[np.asarray(owners, dtype=np.int32)], xyz)
    return topology, parameters
