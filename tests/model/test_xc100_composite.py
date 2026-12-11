"""Outer density reward stays separate from the certified inner WY fit."""
from gradscf.model.autoxc import Evaluation


def test_campaign_composes_both_density_norms_without_replacing_raw_wy(tmp_path):
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
    campaign=Campaign(tmp_path,objective='wy_l1_l2',maxiter=500,
        gradient_tolerance=1e-6,gradient_only=True,require_convergence=True)
    campaign.normalization=(.002,.003,.00002)
    campaign.rows=[{'system_id':'one','nelec':2}]
    sample={'variational_gap':.004,'density_l1':.003,'density_error':.00002**.5,
            'reward':.04,'valid':True}
    result=campaign.compose(Evaluation(.04,True,samples={'one':sample}))
    assert abs(result.reward)<1e-14
    assert result.samples['one']['reward']==.04
    assert result.samples['one']['composite_reward']==result.reward


def test_campaign_freezes_gradient_and_outer_objective_configuration(tmp_path):
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
    campaign=Campaign(tmp_path,objective='wy_l1_l2',maxiter=500,
        gradient_tolerance=1e-6,gradient_only=True,require_convergence=True)
    assert campaign.fit_options['gradient_only'] and campaign.fit_options['require_convergence']
    assert campaign.policy['objective']=='wy_l1_l2'
    assert campaign.policy['outer_weights']==[.5,.25,.25]


def test_joint_reward_preserves_wu_yang_and_ranks_energy_accuracy(tmp_path):
    import pytest

    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign

    campaign = Campaign(tmp_path, candidate_mode='open_xc')
    campaign.normalization = (.002, .003, .00002)
    campaign.energy_normalization = .05
    campaign.rows = [{'system_id': 'one', 'nelec': 2, 'reference_xc_energy_hartree': -1.}]
    raw = {'delta': .002, 'reward': 1., 'valid': True}

    result = campaign.compose(Evaluation(1., True, samples={
        'one': {**raw, 'xc_energy_hartree': -1.04}}))
    worse = campaign.compose(Evaluation(1., True, samples={
        'one': {**raw, 'xc_energy_hartree': -.9}}))
    baseline = campaign.compose(Evaluation(0., True, samples={
        'one': {**raw, 'delta': 0., 'reward': 0., 'xc_energy_hartree': -.9}}))

    assert result.reward == pytest.approx(.55)
    assert worse.reward == pytest.approx(.25)
    assert baseline.reward == pytest.approx(0.)
    assert result.samples['one']['reward'] == 1.
    assert result.samples['one']['xc_energy_error_hartree'] == pytest.approx(-.04)
    assert result.fit['inner_objective'] == 'wu_yang'


def test_frozen_energy_only_pt2_fit_is_shared_by_all_molecules():
    import pytest

    from gradscf.model.autoxc import Candidate, OrbitalTerm, Parameter
    from gradscf.model.autoxc.workflows.xc100.inverse_reward import inverse_reward

    candidate = Candidate('0', (Parameter('a', 0., 0., 1.),),
                          orbital_terms=(OrbitalTerm('pt2_energy', 'a'),))
    samples = {key: dict(value=1., xc_energy_hartree=-1., density_l1=0.,
                         density_error=0., pt2_correlation_hartree=0.,
                         energy_only_directions={'a': -.1})
               for key in ('x', 'y')}
    references = [dict(system_id=key, nelec=2, inverse_wu_yang_hartree=1.,
                       reference_xc_energy_hartree=energy)
                  for key,energy in (('x', -1.03), ('y', -1.05))]
    result = inverse_reward(Evaluation(0., True, {'a': 0.}, samples), references, candidate)
    assert result.valid and 70. < result.reward < 100.
    assert any(result.parameters['a'] == pytest.approx(x) for x in (.3, .5))
    for sample in result.samples.values():
        assert sample['pt2_correlation_hartree'] == pytest.approx(-.1*result.parameters['a'])
    assert samples['x']['xc_energy_hartree'] == -1.


def test_stationarity_score_uses_energy_first_weights():
    from gradscf.model.autoxc.workflows.xc100.inverse_reward import score_with_stationarity

    errors, points = score_with_stationarity(
        wu_yang_gap=.002, xc_energy_error=-.002, rotation_norm2=.0002,
        density_l1=.01, density_l2=.01, electrons=2)
    assert errors == dict(wu_yang=.001, energy=.001, brillouin=.0001,
                          density_l1=.01, density_l2=.01)
    assert points == dict(wu_yang=15., energy=30., brillouin=2.5, density=2.5)

    _, maximum = score_with_stationarity(
        wu_yang_gap=-1e-12, xc_energy_error=0., rotation_norm2=0.,
        density_l1=0., density_l2=0., electrons=1)
    assert maximum == dict(wu_yang=30., energy=60., brillouin=5., density=5.)


def test_stationarity_score_rejects_invalid_residuals():
    import pytest
    from gradscf.model.autoxc.workflows.xc100.inverse_reward import score_with_stationarity

    with pytest.raises(ValueError, match='residual'):
        score_with_stationarity(wu_yang_gap=0., xc_energy_error=0., rotation_norm2=-.001,
                                density_l1=0., density_l2=0., electrons=1)


def test_q_path_energy_scales_raw_density_gradient_and_laplacian():
    import jax.numpy as jnp
    import numpy as np

    from gradscf.model.autoxc import Candidate, Parameter
    from gradscf.model.autoxc.workflows.xc100.molecule import q_path_energy_density

    candidate = Candidate('-a*n**(1/3)+2*sigma+3*lap',
                          parameters=(Parameter('a', 1., 0., 2.),))
    rho = jnp.array([.2, 1.])
    gradient = jnp.array([[.4, .6, .8], [0., 0., 0.]])
    laplacian = jnp.array([-.3, .3])
    values = q_path_energy_density(candidate, {'a': 1.}, rho, gradient, laplacian, 1e-12)
    expected = rho*(-.75*rho**(1/3) + 2*jnp.sum(gradient**2, axis=-1)/3 + 1.5*laplacian)
    np.testing.assert_allclose(values, expected, atol=1e-12, rtol=1e-12)


def test_q_path_recomputes_candidate_kernel_on_scaled_density():
    import jax.numpy as jnp
    import numpy as np

    from gradscf.model.autoxc import Candidate
    from gradscf.model.autoxc.density import pair_quadrature
    from gradscf.model.autoxc.workflows.xc100.molecule import q_path_energy_density

    rho = jnp.array([.2, .8])
    coords = jnp.array([[0., 0., 0.], [1., 0., 0.]])
    weights = jnp.array([.3, .7])
    candidate = Candidate('pair_integral(n, source_n + n*r2)')
    pair = pair_quadrature(coords, weights, 1, rho.dtype)
    values = q_path_energy_density(candidate, {}, rho, None, None, 1e-12, pair=pair)
    expected = rho * ((weights @ (rho**2)) + rho.prod()*weights[::-1])/3
    np.testing.assert_allclose(values, expected, atol=1e-12)


def test_q_path_scales_tau_and_recomputes_alpha():
    import jax.numpy as jnp
    import numpy as np

    from gradscf.model.autoxc import Candidate
    from gradscf.model.autoxc.workflows.xc100.molecule import q_path_energy_density

    rho = jnp.array([.2, .8])
    grad = jnp.array([[.1, .2, 0.], [.3, .4, .2]])
    tau = jnp.array([.1, .4])
    uniform = .3*(3*np.pi**2)**(2/3)*rho**(5/3)
    excess = tau-jnp.sum(grad**2, axis=1)/(8*rho)
    # alpha(t)=t^(-2/3)*alpha(1) for D_t=tD, with negligible density floor.
    expected = rho*(tau/2 + 3*excess/uniform)
    actual = q_path_energy_density(Candidate('tau + alpha'), {}, rho, grad, None,
                                   1e-24, tau=tau)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def test_joint_worker_publishes_fixed_scales_and_joint_selection(tmp_path, monkeypatch):
    import json
    import pytest

    from gradscf.model.autoxc.workflows.xc100 import campaign as workflow

    monkeypatch.setattr(workflow, 'IDS', ('one', 'two'))
    campaign = workflow.Campaign(tmp_path, candidate_mode='open_xc')
    monkeypatch.setattr(campaign, 'validate_prepared', lambda: 0.)
    campaign.rows = [
        {'system_id': identifier, 'nelec': electrons, 'fingerprint': identifier,
         'G_hartree': gap, 'density_l1': .01, 'density_error': .01,
         'pbe_output_xc_energy_hartree': pbe, 'reference_xc_energy_hartree': reference}
        for identifier, electrons, gap, pbe, reference in
        [('one', 2, .004, -1.1, -1.), ('two', 4, .016, -2.8, -3.)]
    ]
    campaign.finish_preparation(receipt=None)

    ready = json.loads((tmp_path/'ready.json').read_text())
    assert 'selection' not in ready
    assert ready['policy']['selection'] == 'joint_reward'
    worker = ready['configuration']['worker']
    assert worker['outer_normalization'][0] == pytest.approx(.003)
    assert worker['xc_energy_normalization_hartree_per_electron'] == pytest.approx(.05)
