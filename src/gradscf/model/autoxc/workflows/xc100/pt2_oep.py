"""A finite local OEP for frozen-reference, doubles-only perturbation theory."""

import jax.numpy as jnp
import numpy as np

from gradscf.dft.iks import project_potential


def solve_local_oep(reference, panels, *, fock_gradient, relative_cutoff=1e-8):
    """Solve chi*v=dE/db on density-responsive directions of a local AO basis.

    The input is the PT2 energy gradient in the archived MO frame.
    The solution has zero trace in the orthonormal reference basis.
    """
    coeff = np.asarray(reference["mo_coeff"])
    values = np.asarray(reference["mo_energy"])
    occupations = np.asarray(reference["mo_occ"])
    overlap = np.asarray(reference["overlap"])
    panels = np.asarray(panels)
    gradient = np.asarray(fock_gradient)
    nao = len(values)
    nocc = int(np.count_nonzero(occupations))
    if (not 0 < nocc < nao or not np.all(occupations[:nocc] == 2)
            or not np.all(occupations[nocc:] == 0)):
        raise ValueError("PT2 OEP requires a closed-shell Aufbau reference")
    gap = np.min(values[nocc:]) - np.max(values[:nocc])
    if not np.isfinite(values).all() or gap <= 1e-7 or np.any(np.diff(values) < -1e-8):
        raise ValueError("PT2 OEP requires a finite gapped spectrum")
    if not 0 < relative_cutoff < 1:
        raise ValueError("Invalid PT2 OEP response cutoff")
    if (panels.ndim != 3 or panels.shape[1:] != (nao, nao) or not np.isfinite(panels).all()
            or np.iscomplexobj(panels)):
        raise ValueError("PT2 OEP requires finite real local AO panels")
    if (gradient.shape != (nao, nao) or not np.isfinite(gradient).all()
            or np.iscomplexobj(gradient)):
        raise ValueError("PT2 OEP requires a finite real gradient in the archived MO frame")

    # Whiten the local operator basis in the archived MO metric before
    # truncating density response. This makes the cutoff insensitive to the
    # normalization of the spatial Gaussian functions.
    operators = coeff.T@panels@coeff
    operators = .5*(operators + np.swapaxes(operators, -1, -2))
    operators -= (np.trace(operators, axis1=-2, axis2=-1)/nao)[:, None, None]*np.eye(nao)
    flat = operators.reshape(len(operators), -1)
    gram_values, gram_vectors = np.linalg.eigh(flat@flat.T)
    supported = gram_values > 1e-12*gram_values[-1]
    if not np.any(supported):
        raise ValueError("No gauge-free local potential directions for PT2 OEP")
    basis = np.einsum("pk,pij->kij", gram_vectors[:, supported]/np.sqrt(gram_values[supported]),
                      operators, optimize=True)

    virtual_gaps = values[None, nocc:] - values[:nocc, None]
    transitions = basis[:, :nocc, nocc:]/np.sqrt(virtual_gaps)
    transitions = transitions.reshape(len(basis), -1)
    # For a spin-summed closed-shell density, chi = -4 X X.T.
    strength, modes = np.linalg.eigh(4.*transitions@transitions.T)
    retained = strength > relative_cutoff*strength[-1]
    if not np.any(retained):
        raise ValueError("Local potential basis has no occupied-virtual density response")
    directions = np.einsum("pk,pij->kij", modes[:, retained], basis, optimize=True)
    strengths = strength[retained]

    rhs = np.einsum("kij,ij->k", directions, gradient)
    weights = -rhs/strengths

    in_mo = np.einsum("k,kij->ij", weights, directions, optimize=True)
    metric_coeff = overlap@coeff
    matrix = metric_coeff@in_mo@metric_coeff.T
    diagnostics = {
        "local_basis_rank": int(len(basis)),
        "response_rank": int(np.count_nonzero(retained)),
        "relative_response_cutoff": float(relative_cutoff),
        "smallest_retained_response": float(strengths[0]),
        "observable_source_norm": float(np.linalg.norm(rhs)),
        "source_method": "ad",
    }
    return .5*(matrix+matrix.T), diagnostics


def pt2_oep(case, reference, *, fock_gradient):
    """Project atom-centered Gaussians and assemble a local PT2 AO potential.

    The gradient uses the frozen candidate kernel.
    """
    exponents = (.1, .3, 1., 3.)
    coords = case.grid.coords
    centers = jnp.asarray(case.arrays["atom_coords_bohr"])
    radii2 = jnp.sum((coords[:, None, :] - centers[None, :, :])**2, axis=-1)
    fields = jnp.exp(-radii2[:, :, None]*jnp.asarray(exponents))
    raw = project_potential(case.grid, fields.reshape(coords.shape[0], -1))
    transform = case.transform
    matrix, diagnostics = solve_local_oep(
        reference, transform.T@raw@transform, fock_gradient=fock_gradient
    )
    diagnostics["gaussian_exponents_bohr_inv2"] = list(exponents)
    return matrix, diagnostics
