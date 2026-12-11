"""Check the finite-basis OEP response sign and common-potential gauge."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from gradscf.model.autoxc.workflows.xc100.pt2_oep import solve_local_oep


def test_frozen_pt2_oep_reports_ad_workspace_failure(monkeypatch):
    from gradscf.model.autoxc.workflows.xc100 import pt2_ad, pt2_ad_integrals
    from gradscf.model.autoxc.workflows.xc100.orbital_terms import FrozenOrbitalTerms

    provider = FrozenOrbitalTerms.__new__(FrozenOrbitalTerms)
    provider.case = SimpleNamespace(system_id="test-case")
    provider.reference = {"mo_energy": np.array([-1., 1.])}
    provider.nocc = 1
    provider.max_memory = 1.
    capacity_error = MemoryError("test AD workspace error")

    def exhausted(*args, **kwargs):
        raise capacity_error

    monkeypatch.setattr(pt2_ad_integrals, "frozen_ov_integrals", lambda *_: nullcontext(None))
    monkeypatch.setattr(pt2_ad, "pt2_fock_gradient", exhausted)

    with pytest.raises(ValueError, match=r"PT2-OEP AD.*workspace") as error:
        provider._pt2_operator_channel("coulomb", "full", None)
    assert error.value.__cause__ is capacity_error


def test_response_projected_oep_recovers_a_known_local_potential():
    spatial_panel = np.array([[.2, .3], [.3, -.2]])
    overlap = np.eye(2)
    teacher = .37 * spatial_panel + .8 * overlap
    reference = {
        "mo_coeff": np.eye(2),
        "mo_energy": np.array([-1., .5]),
        "mo_occ": np.array([2., 0.]),
        "overlap": overlap,
    }

    occupied, virtual = reference["mo_energy"]
    source = 2.*teacher[0, 1]/(occupied-virtual)
    fock_gradient = np.array([[0., source], [source, 0.]])
    matrix, diagnostics = solve_local_oep(
        reference, np.stack([spatial_panel, overlap]), fock_gradient=fock_gradient,
    )
    np.testing.assert_allclose(matrix, .37*spatial_panel, atol=1e-8, rtol=0.)
    assert np.linalg.trace(matrix) == pytest.approx(0., abs=1e-12)
    assert diagnostics["response_rank"] == 1


def test_ad_pt2_gradient_reproduces_reference_and_respects_degenerate_rotations():
    from gradscf.model.autoxc.workflows.xc100.pt2_ad import pt2_fock_gradient

    nocc = 2
    energies = np.array([-1., -1., .25, .25, .8])
    nmo = len(energies)
    indices = np.arange(nmo)
    lower = np.minimum(indices[:, None], indices[None, :])
    higher = np.maximum(indices[:, None], indices[None, :])
    pairs = higher*(higher+1)//2+lower
    rng = np.random.default_rng(24)
    factors = .12*rng.normal(size=(pairs.max()+1, 4))
    packed_eri = factors@factors.T
    eri = packed_eri[pairs[:, :, None, None], pairs[None, None, :, :]]

    def transformed_ov(coeff, compact=False):
        occ, vir = coeff[:, :nocc], coeff[:, nocc:]
        left, right = (coeff, coeff) if compact else (occ, vir)
        integrals = np.einsum("pi,qa,rj,sb,pqrs->iajb", left, right, occ, vir, eri, optimize=True)
        return integrals[np.tril_indices(nmo)].reshape(pairs.max()+1, -1) if compact else integrals

    def energy(fock):
        eig, coeff = np.linalg.eigh(fock)
        gap = eig[:nocc, None]-eig[None, nocc:]
        denominators = gap[:, :, None, None]+gap[None, None, :, :]
        integral = transformed_ov(coeff)
        return np.sum(integral*(2*integral-integral.transpose(0, 3, 2, 1))/denominators)

    identity = np.eye(nmo)
    integrals = transformed_ov(identity, compact=True)
    gradient, _ = pt2_fock_gradient(integrals, energies, nocc, max_memory=32.)
    tiled_gradient, diagnostics = pt2_fock_gradient(integrals, energies, nocc, max_memory=.0032)
    assert diagnostics["ad_virtual_block_size"] < nmo-nocc
    assert diagnostics["ad_occupied_block_size"] < nocc
    np.testing.assert_allclose(tiled_gradient, gradient, rtol=0., atol=1e-12)
    fock = np.diag(energies)
    perturbation = rng.normal(size=fock.shape)
    perturbation = .5*(perturbation+perturbation.T)
    def central(step):
        return (energy(fock+step*perturbation)-energy(fock-step*perturbation))/(2*step)

    step = 5e-5
    finite_difference = (4*central(step/2)-central(step))/3
    np.testing.assert_allclose(np.vdot(gradient, perturbation), finite_difference, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(np.trace(gradient), 0., atol=1e-12, rtol=0.)

    rotation = identity.copy()
    for start, angle in ((0, .37), (nocc, -.53)):
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation[start:start+2, start:start+2] = [[cosine, -sine], [sine, cosine]]
    rotated, _ = pt2_fock_gradient(
        transformed_ov(rotation, compact=True), energies, nocc, max_memory=32.)
    np.testing.assert_allclose(rotated, rotation.T@gradient@rotation, atol=1e-12, rtol=0.)
