"""Per-molecule scoring against independent XC100 inverse references."""
from dataclasses import replace

import numpy as np


WEIGHTS = dict(wu_yang=40., energy=30., density_l1=15., density_l2=15.)
SCALES = dict(wu_yang=.001, energy=.001, density_l1=.01, density_l2=.01)

STATIONARITY_WEIGHTS = dict(wu_yang=30., energy=60., brillouin=5., density=5.)
STATIONARITY_SCALES = {**SCALES, 'brillouin': 1e-4}
STATIONARITY_GAP_FLOOR = .05


def score_with_stationarity(*, wu_yang_gap, xc_energy_error, rotation_norm2,
                            density_l1, density_l2, electrons):
    """Score four frozen-reference targets on a 100 point scale.

    rotation_norm2 is Chen et al.'s sum of squared first-order orbital
    rotations. The variational gap, XC error and rotation sum are normalized
    per electron. The density category averages the L1 and L2 scores.
    """
    if not np.isfinite(electrons) or electrons <= 0:
        raise ValueError('The score requires a positive electron count')
    if not np.isfinite(wu_yang_gap) or wu_yang_gap < -1e-8:
        raise ValueError('Invalid frozen variational gap')
    errors = dict(wu_yang=max(0., wu_yang_gap)/electrons,
                  energy=abs(xc_energy_error)/electrons,
                  brillouin=rotation_norm2/electrons,
                  density_l1=density_l1, density_l2=density_l2)
    if any(not np.isfinite(value) or value < 0 for value in errors.values()):
        raise ValueError('Invalid frozen-reference residual')
    fractions = {key: 1/(1+value/STATIONARITY_SCALES[key]) for key, value in errors.items()}
    fractions['density'] = (fractions['density_l1']+fractions['density_l2'])/2
    points = {key: weight*fractions[key] for key, weight in STATIONARITY_WEIGHTS.items()}
    return errors, points


def _fit_energy_coefficient(candidate, samples, references, parameters):
    names = candidate.energy_only_parameters if candidate is not None else ()
    if not names:
        return None
    name, = names
    parameter = next(p for p in candidate.parameters if p.name == name)
    initial = parameters[name]
    residual = np.asarray([s['xc_energy_hartree'] - references[key]['reference_xc_energy_hartree']
                           for key,s in samples.items()])
    slopes = np.asarray([s['energy_only_directions'][name] for s in samples.values()])
    scale = SCALES['energy']*np.asarray([references[key]['nelec'] for key in samples])
    active = slopes != 0
    if not active.any():
        return dict(parameter=name, value=initial, method='zero_energy_direction')
    # Between residual zeros the sum of reciprocal affine positive terms is
    # convex, so a global maximum on this interval is at an endpoint.
    crossings = initial - residual[active]/slopes[active]
    points = np.clip(np.r_[initial, parameter.lower, parameter.upper, crossings],
                     parameter.lower, parameter.upper)
    errors = np.abs(residual[None, :] + (points-initial)[:, None]*slopes)
    scores = np.mean(WEIGHTS['energy']/(1+errors/scale), axis=1)
    value = float(points[np.argmax(scores)])
    parameters[name] = value
    for sample,slope in zip(samples.values(), slopes):
        change = (value-initial)*float(slope)
        sample['xc_energy_hartree'] += change
        sample['pt2_correlation_hartree'] += change
    return dict(parameter=name, value=value, method='bounded_energy_score_breakpoints')


def inverse_reward(result, rows, candidate=None):
    """Score the fitted AO operator, density and XC energy on the frozen batch."""
    if not result.valid:
        return result
    references = {row['system_id']: row for row in rows}
    parameters = dict(result.parameters)
    samples = {key: dict(sample) for key,sample in result.samples.items()}
    fit = {**result.fit, 'outer_objective': 'inverse100', 'inner_objective': 'wu_yang'}
    energy_fit = _fit_energy_coefficient(candidate, samples, references, parameters)
    if energy_fit is not None:
        fit['energy_only_fit'] = energy_fit
    for key,sample in samples.items():
        target = references[key]
        electrons = target['nelec']
        delta_w = (target['inverse_wu_yang_hartree']-sample['value'])/electrons
        errors = dict(
            wu_yang=max(0., delta_w),
            energy=abs(sample['xc_energy_hartree']-target['reference_xc_energy_hartree'])/electrons,
            density_l1=sample['density_l1'], density_l2=sample['density_error'],
        )
        if delta_w < -1e-8 or any(not np.isfinite(e) or e < 0 for e in errors.values()):
            return replace(result, reward=None, valid=False, fit=fit,
                           error=f'Invalid inverse-reference residual for XC100 {key}')
        points = {key: WEIGHTS[key]/(1+e/SCALES[key]) for key,e in errors.items()}
        sample.update(composite_reward=sum(points.values()), inverse_errors=errors,
                      inverse_points=points, inverse_wu_yang_hartree=target['inverse_wu_yang_hartree'])
    reward = float(np.mean([sample['composite_reward'] for sample in samples.values()]))
    return replace(result, reward=reward, parameters=parameters, samples=samples, fit=fit)
