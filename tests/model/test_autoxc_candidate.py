"""Analytic candidates are data, not executable agent code."""
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def candidate():
    from gradscf.model.autoxc import Candidate, Parameter
    return Candidate('a*n**2', parameters=(Parameter('a', .2, -.5, .5),), kind='energy')


def test_candidate_round_trip_and_parameter_ad():
    from gradscf.model.autoxc import Candidate
    c = candidate()
    restored = Candidate.from_json(c.to_dict())
    assert restored.digest == c.digest
    assert c.formula == 'a*n**2'
    fn = jax.jit(lambda a: jnp.sum(c.evaluate({'a': a}, {'n': jnp.array([1., 2.])})))
    np.testing.assert_allclose(jax.grad(fn)(.2), 5.)


@pytest.mark.parametrize('expression', ['__import__("os")', 'n.__class__', '[n for n in n]',
                                         'open("file")', 'lambda: n', 'n[0]', '2**100000'])
def test_executable_or_unbounded_syntax_is_rejected(expression):
    from gradscf.model.autoxc import Candidate
    with pytest.raises(ValueError):
        Candidate(expression)


def test_candidate_parameters_are_validated_and_frozen():
    from gradscf.model.autoxc import Parameter
    with pytest.raises(ValueError):
        Parameter('n', 0., -1., 1.)
    with pytest.raises(ValueError):
        Parameter('a', 2., -.5, .5)
    with pytest.raises(ValueError):
        Parameter('a', 0., jnp.nan, 1.)


def test_large_constants_and_powers_cannot_execute_python_big_integer_arithmetic():
    from gradscf.model.autoxc import Candidate
    with pytest.raises(ValueError):
        Candidate('9'*400)
    result = Candidate('(((2**8)**8)**8)**8').evaluate({}, {})
    assert np.isinf(result)


def test_scalar_energy_uses_existing_custom_xc_contract():
    c = candidate()
    model = c.functional(lambda inputs: {'n': jnp.array([1., 2.]), 'weights': jnp.ones(2)})
    np.testing.assert_allclose(model.apply({'a': .2}, {'n': jnp.array([1., 2.]), 'weights': jnp.ones(2)}), 1.)
    from gradscf.model.autoxc import Candidate
    with pytest.raises(ValueError, match='potential'):
        Candidate('n', kind='potential').functional(lambda x: x)


def test_import_does_not_start_or_require_codex():
    from gradscf.model import autoxc
    assert callable(autoxc.run)
    assert 'openai_codex' not in sys.modules


def test_orbital_terms_round_trip_and_find_energy_only_coefficients():
    from gradscf.model.autoxc import Candidate, Parameter
    from gradscf.model.autoxc.candidate import OrbitalTerm

    terms = (OrbitalTerm('hf_exchange', 'ax', 'erf', 'long', .3),
             OrbitalTerm('pt2_energy', 'ac', 'erf', 'cross', .3),
             OrbitalTerm('pt2_energy', 'blended'),
             OrbitalTerm('pt2_energy', 'oep'),
             OrbitalTerm('pt2_oep', 'oep', 'yukawa', 'cross', .3))
    trial = Candidate('local', tuple(Parameter(name, .2, 0., 1.)
                                      for name in ('ax', 'ac', 'blended', 'oep')),
                      definitions=(('local', 'blended*n'),), orbital_terms=terms)
    assert trial.features == {'n'}
    assert trial.energy_only_parameters == ('ac',)
    assert Candidate.from_json(trial.to_dict()) == trial
    assert trial.digest != Candidate('local', trial.parameters,
                                     definitions=trial.definitions).digest
    old = Candidate('-n')
    assert 'orbital_terms' not in old.to_dict()
    assert Candidate.from_json({**old.to_dict(), 'orbital_terms': []}).digest == old.digest


@pytest.mark.parametrize('term', [
    {'kind': 'executable'},
    {'kernel': 'erf', 'range': 'long'},
    {'kernel': 'erf', 'range': 'cross', 'scale': .3},
    {'kernel': 'erf', 'range': 'short', 'scale': True},
    {'kernel': 'yukawa', 'range': 'long', 'scale': float('nan')},
    {'kernel': 'coulomb', 'range': 'full', 'scale': .3},
])
def test_orbital_term_schema_rejects_unspecified_or_unsupported_kernels(term):
    from gradscf.model.autoxc.candidate import OrbitalTerm

    with pytest.raises(ValueError):
        OrbitalTerm(**{'kind': 'hf_exchange', 'coefficient': 'x', **term})


def test_orbital_term_requires_declared_parameter_and_potential_kind():
    from gradscf.model.autoxc import Candidate, Parameter
    from gradscf.model.autoxc.candidate import OrbitalTerm

    terms = (OrbitalTerm('pt2_energy', 'c'),)
    with pytest.raises(ValueError, match='declared parameter'):
        Candidate('0', orbital_terms=terms)
    with pytest.raises(ValueError, match='potential'):
        Candidate('0', (Parameter('c', 0., 0., 1.),), kind='energy', orbital_terms=terms)
