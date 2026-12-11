"""Exercise a frozen double-hybrid potential against the archived H2 iKS reference."""

import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.model.autoxc import Candidate, Evaluator
from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
from gradscf.model.autoxc.workflows.xc100.molecule import XC100Case


def _candidate(orbital_terms, formula="-n**(1/3)"):
    return Candidate.from_json({
        "kind": "potential",
        "formula": formula,
        "hypothesis": "",
        "parameters": [
            {"name": name, "value": .25, "lower": 0., "upper": 1.}
            for name in ("ax", "ac")
            if any(term["coefficient"] == name for term in orbital_terms)
        ],
        "orbital_terms": orbital_terms,
    })


@pytest.fixture(scope="module")
def h2_reference():
    data = os.environ.get("GRADSCF_XC100_FROZEN_DATA")
    reference = os.environ.get("GRADSCF_XC100_FROZEN_ORBITALS")
    if not (data and reference):
        pytest.skip("Set both XC100 frozen acceptance archive paths")
    pytest.importorskip("pyscf")
    case = XC100Case(Path(data), "032", max_parameters=None)
    case.prepare(include_energy=False)
    case.configure_orbital_terms(Path(reference))
    return case, Path(reference)


def test_frozen_h2_exchange_operator_and_perturbative_energy(h2_reference):
    """The published frozen reference fixes the HF and PT2 term expectations."""
    case, _ = h2_reference
    local = _candidate([])
    hybrid = _candidate([
        {"kind": "hf_exchange", "kernel": "coulomb", "range": "full", "coefficient": "ax"},
        {"kind": "pt2_energy", "kernel": "coulomb", "range": "full", "coefficient": "ac"},
    ])

    p = {"ax": .25, "ac": .50}
    base = case.bind(local, complete_potential=True)["032"]
    bound = case.bind(hybrid, complete_potential=True)["032"]
    matrix = bound.potential(p)
    assert not np.allclose(matrix, base.potential({}))
    np.testing.assert_allclose(bound.potential(dict(p, ac=0.)), matrix, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(bound.potential(dict(p, ax=0.)), base.potential({}), atol=1e-13, rtol=0.)

    vec = jnp.asarray([p[param.name] for param in hybrid.parameters])
    value, gradient = bound.loss_and_grad(vec)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    names = tuple(param.name for param in hybrid.parameters)
    assert float(gradient[names.index("ac")]) == pytest.approx(0., abs=1e-14)
    step = 1e-5
    numerical = -(bound(dict(p, ax=p["ax"]+step)).reward -
                  bound(dict(p, ax=p["ax"]-step)).reward)/(2*step)
    assert float(gradient[names.index("ax")]) == pytest.approx(float(numerical), abs=2e-7)

    target = case.target.density
    energy = case.energy_report(hybrid, p, target)
    local_energy = case.energy_report(local, {}, target)
    # The references use qualified H2 orbitals and energies in the canonical cc-pVTZ frame.
    expected_hf = -.6604353350550224
    expected_pt2 = -.047808942012340636
    assert energy["xc_energy_hartree"] - local_energy["xc_energy_hartree"] == pytest.approx(
        p["ax"]*expected_hf + p["ac"]*expected_pt2, abs=5e-8)


@pytest.mark.parametrize("kernel", [("coulomb", "full", None), ("erf", "long", .4)])
def test_frozen_h2_ad_oep_agrees_with_finite_difference_response(h2_reference, kernel):
    from gradscf.dft.iks import project_potential
    from gradscf.model.autoxc.workflows.xc100.orbital_terms import pt2_doubles

    case, _ = h2_reference
    provider = case.orbital_terms
    matrix_ad = provider.pt2_operator(*kernel)
    diagnostics = provider.pt2_operator_diagnostics(*kernel)
    assert diagnostics.get("source_method") == "ad"
    assert diagnostics["response_rank"] == diagnostics["local_basis_rank"]

    center = jnp.asarray(case.arrays["atom_coords_bohr"][0])
    field = jnp.exp(-.3*jnp.sum((case.grid.coords-center)**2, axis=1))
    panel = case.transform.T@project_potential(case.grid, field)@case.transform
    coeff = provider.reference["mo_coeff"]
    eigenvalues = provider.reference["mo_energy"]
    nocc = provider.nocc
    direction = np.asarray(coeff.T@panel@coeff)
    oep_in_mo = coeff.T@matrix_ad@coeff
    gaps = eigenvalues[:nocc, None]-eigenvalues[None, nocc:]
    oep_response = 4.*np.sum(direction[:nocc, nocc:]*oep_in_mo[:nocc, nocc:]/gaps)

    eri = provider.packed_eri(*kernel)
    fock = np.diag(eigenvalues)

    def energy_at(step):
        energies, rotation = np.linalg.eigh(fock+step*direction)
        return pt2_doubles(eri, coeff@rotation, energies, nocc)

    step = 2e-4
    coarse = (energy_at(step)-energy_at(-step))/(2.*step)
    fine = (energy_at(step/2.)-energy_at(-step/2.))/step
    assert oep_response == pytest.approx((4.*fine-coarse)/3., abs=1e-8)


def test_frozen_h2_pt2_oep_enters_the_wu_yang_campaign(h2_reference, tmp_path):
    case, reference = h2_reference
    hybrid = _candidate([
        {"kind": "hf_exchange", "kernel": "coulomb", "range": "full", "coefficient": "ax"},
        {"kind": "pt2_oep", "kernel": "coulomb", "range": "full", "coefficient": "ac"},
    ], formula="(ax-1)*.9847450218426965*n**(1/3)")
    campaign = Campaign(tmp_path, candidate_mode="frozen_hybrid", orbital_reference_root=reference)
    campaign.cases["032"] = case
    campaign.rows = [{
        "system_id": "032", "nelec": case.target.nelec,
        "inverse_wu_yang_hartree": case.orbital_terms.w_reference,
        "reference_xc_energy_hartree": case.metadata["labels"]["Exc_TZ"],
    }]
    bound = campaign.bind(hybrid)["032"]
    params = {"ax": .25, "ac": .50}
    response = (bound.potential(params) - bound.potential(dict(params, ac=0.))) / params["ac"]
    assert float(jnp.linalg.norm(response)) == pytest.approx(.16092255, abs=2e-7)
    coeff = case.orbital_terms.reference["mo_coeff"]
    assert float(jnp.trace(coeff.T@response@coeff)) == pytest.approx(0., abs=1e-10)
    assert float(bound(params).value) != pytest.approx(float(bound(dict(params, ac=0.)).value), abs=1e-8)

    evaluation = Evaluator(
        campaign.bind, sample_ids=("032",), fingerprint="frozen-h2",
        maxiter=100, gradient_tolerance=1e-6, gradient_only=True,
        require_convergence=True, streaming=True,
    ).evaluate(hybrid)
    assert evaluation.valid
    outcome = campaign.compose(evaluation, hybrid)
    assert outcome.valid and 0. < outcome.reward <= 100.
    assert outcome.samples["032"]["pt2_correlation_hartree"] == pytest.approx(
        -.047808942012340636*outcome.parameters["ac"], abs=5e-8)
