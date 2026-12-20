"""Host-side orbital identity and complete-block checks for continuation."""
import numpy as np
import pytest

from gradscf.gw._orbital_match import match_orbitals


def _match(old, new, overlap, *, nocc=1, mask=None, minimum=.9):
    return match_orbitals(old, new, overlap, nocc,
                          np.ones_like(old, dtype=bool) if mask is None else mask,
                          min_overlap=minimum, gap_tol=1.e-6)


def test_signed_permutation_preserves_labels_in_both_spin_sectors():
    old = np.array([[-.8, -.3, .5, .5, .5], [.1, .3, .4, .65, .7]])
    permutation = np.array([[1, 0, 3, 4, 2], [2, 3, 4, 1, 0]])
    overlap = np.stack([np.eye(5)[:, ix] for ix in permutation])
    overlap[:, :, ::2] *= -1
    overlap[1, :, 0] *= .96
    new = np.take_along_axis(old, permutation, axis=1)+.03
    p, blocks, score = _match(old, new, overlap, nocc=(2, 0))
    np.testing.assert_array_equal(p, permutation)
    assert blocks == [] and score == pytest.approx(.96)


def test_mixed_beta_pair_is_separate_from_alpha_and_from_occupied_orbitals():
    e = np.array([[-.8, -.2, .3], [-.8, .3, .3]])
    m = np.stack([np.eye(3), np.eye(3)])
    m[1, 1:, 1:] = np.array([[1., -1.], [1., 1.]])/np.sqrt(2.)
    p, blocks, score = _match(e, e, m, nocc=(2, 1))
    np.testing.assert_array_equal(p[0], np.arange(3))
    assert len(blocks) == 1 and blocks[0][0] == 1 and score == pytest.approx(1.)
    np.testing.assert_array_equal(blocks[0][1], [1, 2])


@pytest.mark.parametrize("reverse", [False, True])
def test_split_or_merge_with_unsorted_energies_matches_only_the_mixed_block(reverse):
    old = np.array([-.4, .21, .6, .21])
    new = np.array([-.4, .23, .61, .19])
    m = np.eye(4)
    m[np.ix_([1, 3], [1, 3])] = np.array([[.6, -.8], [.8, .6]])*.98
    a, b, matrix = (new, old, m.T) if reverse else (old, new, m)
    p, blocks, score = _match(a, b, matrix)
    np.testing.assert_array_equal(p, [0, 3, 2, 1])
    assert len(blocks) == 1 and blocks[0][0] == 0
    np.testing.assert_array_equal(blocks[0][1], [1, 3])
    assert score == pytest.approx(.98)


def test_connected_multiplets_and_minimum_singular_value():
    old = np.array([-.8, .1, .1, .3])
    new = np.array([-.8, .15, .25, .25])
    m = np.eye(4)
    m[1:, 1:] = np.eye(3)-2*np.ones((3, 3))/3
    _, blocks, _ = _match(old, new, m)
    assert len(blocks) == 1
    np.testing.assert_array_equal(blocks[0][1], [1, 2, 3])
    m[1:, 1] *= .6
    with pytest.raises(ArithmeticError, match="overlap"):
        _match(old, new, m)


def test_ambiguous_resolved_rotation_and_occupied_virtual_exchange_are_rejected():
    e = np.array([-.7, .1, .8])
    m = np.eye(3)
    m[1:, 1:] = np.array([[1., -1.], [1., 1.]])/np.sqrt(2.)
    with pytest.raises(ArithmeticError, match="Ambiguous"):
        _match(e, e, m, minimum=.6)
    with pytest.raises(ArithmeticError, match="overlap"):
        _match(e, e, np.eye(3)[:, [1, 0, 2]])


def test_fixed_window_rejects_label_changes_and_incomplete_clusters():
    e = np.array([-.7, .1, .8])
    mask = np.array([True, True, False])
    with pytest.raises(ArithmeticError, match="window"):
        _match(e, e, np.eye(3)[:, [0, 2, 1]], mask=mask)
    with pytest.raises(ArithmeticError, match="block"):
        _match(e, [-.7, .3, .3], np.eye(3), mask=mask)
    _, blocks, score = _match(e, e, np.diag([1., .95, .1]), mask=mask)
    assert blocks == [] and score == pytest.approx(.95)


@pytest.mark.parametrize("override", [
    dict(previous_energy=[np.nan, .2]), dict(current_energy=[.1]), dict(nocc=3),
    dict(overlap=np.eye(2, dtype=complex)), dict(overlap=np.eye(3)), dict(nocc=True),
    dict(overlap=2*np.eye(2)),
    dict(computed=[0, 1]), dict(min_overlap=0.), dict(gap_tol=np.inf),
])
def test_bad_matching_inputs(override):
    kw = dict(previous_energy=[-.5, .2], current_energy=[-.6, .3], overlap=np.eye(2),
              nocc=1, computed=[True, True], min_overlap=.95, gap_tol=1.e-6)
    with pytest.raises(ValueError):
        match_orbitals(**{**kw, **override})
