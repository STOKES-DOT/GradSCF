"""The strict-iKS experiment exposes open inputs without importing energy labels."""
import pytest


def test_open_campaign_has_no_four_parameter_or_uniform_shape_policy(tmp_path):
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
    campaign=Campaign(tmp_path,candidate_mode='open',objective='wu_yang',maxiter=500,
        gradient_tolerance=1e-6,gradient_only=True,require_convergence=True)
    assert campaign.policy['max_parameters'] is None
    assert campaign.policy['primitive_fields'] == ['grad', 'lap', 'n', 'sigma', 'tau']
    assert 'virtual_0' not in campaign.policy['features']
    assert campaign.policy['design_space'] == 'pointwise'
    assert campaign.policy['nonlocal_fields'] == ['alpha', 'tau']
    assert campaign.policy['feature_operators'] == []
    assert campaign.policy['uniform_limit_tolerance'] is None
    assert campaign.policy['reference_energy_labels'] is False


def test_open_campaign_cannot_silently_select_a_density_weighted_reward(tmp_path):
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
    with pytest.raises(ValueError):Campaign(tmp_path,candidate_mode='open',objective='wy_l1_l2')


def test_open_xc_requires_a_complete_local_potential_and_uses_energy_labels(tmp_path):
    from gradscf.model.autoxc import Candidate
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign

    campaign = Campaign(tmp_path, candidate_mode='open_xc')
    assert campaign.policy['kind'] == 'potential'
    assert campaign.policy['potential_is_complete']
    assert campaign.policy['reference_energy_labels']
    assert campaign.policy['objective'] == 'wy_energy'
    assert campaign.policy['inner_objective'] == 'wu_yang'
    assert campaign.bind(Candidate('-n**(1/3)+lap'), ()) == {}
    for candidate in (Candidate('pbe_x+pbe_c', kind='energy'), Candidate('virtual_0*n')):
        with pytest.raises(ValueError, match='local potential'):
            campaign.bind(candidate, ())


@pytest.mark.parametrize('mode', ['open', 'standalone_potential', 'open_xc'])
def test_pointwise_campaign_rejects_two_point_features_before_binding(tmp_path, mode):
    from gradscf.model.autoxc import Candidate
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign

    campaign = Campaign(tmp_path, candidate_mode=mode)
    for expr in ('pair_average(n, exp(-r2))', 'pair_integral(n, source_n)',
                 'pair_moment(n, 1, 2)'):
        candidate = Candidate('shape', definitions=(('shape', expr),))
        with pytest.raises(ValueError, match='pointwise'):
            campaign.bind(candidate, ())
        result = campaign.evaluate(candidate)
        assert not result.valid and 'pointwise' in result.error
    local = Candidate('n + shape', definitions=(('shape', 'tanh(u*z)'),))
    assert campaign.bind(local, ()) == {}
    orbital = Candidate('n*tanh(alpha) + tau')
    assert campaign.bind(orbital, ()) == {}


def test_single_agent_rejects_nonlocal_proposal_before_transport_and_continues(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gradscf.model.autoxc import Candidate, Evaluation, run
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
    from gradscf.model.autoxc.workflows.xc100.distributed import RemoteEvaluator

    campaign = Campaign(tmp_path, candidate_mode='open_xc')
    remote = RemoteEvaluator('node', '/test', {}, receipt_directory=tmp_path/'receipts')
    remote.ready = {'policy': campaign.policy, 'configuration': {'fingerprint': 'test'}}
    submitted = []
    def evaluate(candidate):
        submitted.append(candidate.formula)
        return Evaluation(1., True, {})
    monkeypatch.setattr(remote, 'evaluate', evaluate)
    proposals = iter([Candidate('pair_average(n, exp(-r2))'), Candidate('n+tanh(z)')])
    designer = SimpleNamespace(propose=lambda _: next(proposals).to_dict())
    result = run(designer, remote, directory=tmp_path/'run', rounds=2, fail_fast=True)
    assert result['records'][0]['status'] == 'invalid_proposal'
    assert 'pointwise' in result['records'][0]['error']
    assert submitted == ['n+tanh(z)']


def test_open_input_provider_reuses_the_case_density_fields():
    from types import SimpleNamespace
    import jax.numpy as jnp
    import numpy as np
    from gradscf.model.autoxc.workflows.xc100.molecule import XC100Case
    from gradscf.model.autoxc.workflows.xc100.ingredients import features_for_candidate
    case=SimpleNamespace(floor=1e-12,fields=XC100Case.fields,arrays={
        'rho':jnp.array([.1,.2,.3]),'grad_rho':jnp.ones((3,3))*.02,
        'laplacian_rho':jnp.array([.01,.02,.03]),'grid_weights':jnp.ones(3)})
    case.inputs=XC100Case.inputs.__get__(case)
    fields=features_for_candidate(case,{'n','u','q'})
    assert set(fields)=={'n','u','q'}
    assert all(np.isfinite(v).all() for v in fields.values())


def test_orbital_inputs_use_and_cache_the_fixed_target_density():
    from types import SimpleNamespace

    import jax.numpy as jnp
    import numpy as np
    from gradscf.model.autoxc.workflows.xc100.ingredients import features_for_candidate
    from gradscf.model.autoxc.workflows.xc100.molecule import XC100Case

    derivative = jnp.array([[[1., 1.]], [[.2, .7]], [[.3, .1]], [[.4, .2]]])
    calls = []

    def grid_map(function, *, deriv):
        calls.append(deriv)
        return function(derivative[0], derivative)

    case = SimpleNamespace(floor=1e-12, fields=XC100Case.fields,
        target=SimpleNamespace(density=jnp.array([[2.]])),
        transform=jnp.array([[1.], [0.]]), grid=SimpleNamespace(map=grid_map),
        arrays={'rho': jnp.array([.4]), 'grad_rho': jnp.zeros((1, 3)),
                'laplacian_rho': jnp.zeros(1), 'grid_weights': jnp.ones(1)})
    case.inputs = XC100Case.inputs.__get__(case)
    features_for_candidate(case, {'u'})
    assert calls == []
    tau = features_for_candidate(case, {'tau'})['tau']
    alpha = features_for_candidate(case, {'alpha'})['alpha']
    assert calls == [1]
    np.testing.assert_allclose(tau, [.29])
    np.testing.assert_allclose(alpha, tau/(.3*(3*np.pi**2)**(2/3)*.4**(5/3)))


def test_standalone_potential_uses_density_fields_and_zero_operator_offset(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import jax.numpy as jnp
    import numpy as np
    from gradscf.model.autoxc import Candidate, bindings
    from gradscf.model.autoxc.workflows.xc100.campaign import Campaign
    from gradscf.model.autoxc.workflows.xc100.molecule import XC100Case

    campaign = Campaign(tmp_path, candidate_mode='standalone_potential')
    assert campaign.policy['kind'] == 'potential'
    assert campaign.policy['potential_is_complete']
    assert campaign.policy['features'] == sorted(XC100Case.fields)
    assert 'orbital_reference' not in campaign.policy
    for candidate in (Candidate('n', kind='energy'), Candidate('n*virtual_0')):
        with pytest.raises(ValueError, match='local potential and declared physical inputs'):
            campaign.bind(candidate, ())

    case = SimpleNamespace(
        system_id='010', max_parameters=None, floor=1e-12, fields=XC100Case.fields,
        arrays=dict(rho=jnp.array([.1]), grad_rho=jnp.array([[.2, .0, .0]]),
                    laplacian_rho=jnp.array([.3]), grid_weights=jnp.ones(1)),
        problem=object(), grid=object(), reporter=object(), transform=jnp.eye(2),
        vxc=jnp.eye(2)*5, timings={},
    )
    case.inputs = XC100Case.inputs.__get__(case)
    case.bind = XC100Case.bind.__get__(case)
    campaign.cases['010'] = case
    monkeypatch.setattr(campaign, 'status', lambda *args, **kwargs: None)

    def bind(problem, grid, candidate, inputs, *, baseline, **kwargs):
        np.testing.assert_array_equal(baseline, jnp.zeros((2, 2)))
        np.testing.assert_allclose(candidate.evaluate({}, inputs), [-.1+.3])
        return SimpleNamespace(cached_affine=True)

    monkeypatch.setattr(bindings, 'bind_local_potential', bind)
    assert campaign.bind(Candidate('-n+lap'))['010'].cached_affine
