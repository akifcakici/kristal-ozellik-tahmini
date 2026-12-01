"""Synthetic invariant checks for paired scientific comparisons."""
import numpy as np

from . import scoring


def test_identical_predictions_have_no_superiority_or_small_pvalues():
    y = np.array([0., 1., 2., 3., 4., 5.])
    prediction = {k: y+.1 for k in (*scoring.COMPARATORS, 'selected')}
    r = scoring.score(y, prediction, np.array(['a', 'a', 'b', 'b', 'c', 'c']),
                      'band_gap', draws=64, permutations=32)
    assert not r['descriptive_support_over_all']
    assert len(r['comparisons']) == 11
    for c in r['comparisons'].values():
        assert c['primary_gain'] == 0.
        assert c['ci95'] == [0., 0.]
        assert c['holm_adjusted_p'] == 1.


def test_tied_binary_predictions_preserve_paired_null():
    y = np.array([0., 1., 0., 1., 0., 1.])
    prediction = {k: np.full(6, .5) for k in (*scoring.COMPARATORS, 'selected')}
    r = scoring.score(y, prediction, np.array(['a', 'a', 'b', 'b', 'c', 'c']),
                      'is_gap_direct', draws=64, permutations=32)
    assert r['metrics']['selected']['ROC_AUC'] == .5
    assert r['metrics']['selected']['Brier'] == .25
    assert not r['descriptive_support_over_all']
    assert all(c['holm_adjusted_p'] == 1. for c in r['comparisons'].values())
