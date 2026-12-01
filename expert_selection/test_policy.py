"""Synthetic unit fixtures below are not experimental results or research data."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from . import policy, scoring
from .experiment import outer_splits


def fixture():
    rng = np.random.default_rng(5)
    n = 90
    y = rng.uniform(.1, 2., n)
    return {'ids': np.array([f'unit-fixture-{i}' for i in range(n)]),
            'groups': np.array([f'composition-{i//3}' for i in range(n)]),
            'domain': np.array(['a', 'b', 'c']*(n//3)), 'cohort': np.full(n, 'unit_fixture'),
            'y': y, 'p': np.maximum(y[:, None]+rng.normal(0, .2, (n, 6)), 0),
            'conf': rng.uniform(0, 1, (n, 4, 5)), 'support': rng.uniform(0, 1, (n, 4, 2)),
            'f': rng.uniform(0, 1, (n, 5)), 'regimes': rng.integers(0, 6, n)}


def test_inference_rejects_labels_source_and_identity():
    b = fixture()
    q = policy.train(b, 'band_gap')
    x = policy.inputs(b)
    for forbidden in ('y', 'domain', 'ids', 'groups'):
        with pytest.raises(ValueError, match='label-free'):
            q.predict({**x, forbidden: b[forbidden]})
    a, weights = q.predict(x)
    altered = {**b, 'y': b['y']+1000, 'domain': np.full(len(b['y']), 'other')}
    z, _ = q.predict(policy.inputs(altered))
    for k in a:
        np.testing.assert_array_equal(a[k], z[k])
    for w in weights.values():
        np.testing.assert_allclose(w.sum(axis=1), 1.)
        assert np.all(w >= 0)


def test_grouped_splits_have_no_identity_or_composition_overlap():
    b = fixture()
    count = np.zeros(len(b['y']), int)
    for name, fit, held in outer_splits(b):
        assert not set(b['groups'][fit]) & set(b['groups'][held])
        assert not set(b['ids'][fit]) & set(b['ids'][held])
        if name.startswith('group_'):
            count[held] += 1
    np.testing.assert_array_equal(count, 1)


def test_inner_selection_can_choose_fallback_and_records_boundary():
    b = fixture()
    # All experts are identical: no dynamic method can claim an improvement.
    b['p'] = np.tile(b['p'][:, :1], (1, 6))
    selected, receipt = policy.choose(b, 'band_gap')
    assert selected in policy.BASELINES
    assert not receipt['dynamic_enabled']
    assert not receipt['selection_uses_outer_labels']
    assert all(f['composition_overlap'] == 0 for f in receipt['inner_folds'])


def test_tied_auc_and_cluster_weighted_auc_match_reference():
    y = np.array([0, 1, 0, 1, 1, 0.])
    p = np.array([.2, .2, .5, .9, .9, .5])
    inv = np.array([0, 0, 1, 1, 2, 2])
    counts = np.array([[1, 1, 1], [2, 0, 1], [0, 1, 2]])
    actual = scoring.bootstrap_auc(scoring.auc_setup(y, p, inv, 3), counts)
    expected = [roc_auc_score(y, p, sample_weight=c[inv]) for c in counts]
    np.testing.assert_allclose(actual, expected)
    assert scoring.simple_auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_identical_predictions_never_support_superiority():
    y = np.array([0., 1., 2., 3., 4., 5.])
    p = y+.1
    predictions = {k: p.copy() for k in (*scoring.COMPARATORS, 'selected')}
    r = scoring.paired(y, predictions, np.array(['a', 'a', 'b', 'b', 'c', 'c']),
                       'band_gap', draws=64, permutations=32)
    assert not r['descriptive_support_against_all_comparators']
    for c in r['comparisons'].values():
        assert c['primary_gain'] == 0
        assert c['ci95'] == [0., 0.]
        assert c['holm_adjusted_p'] == 1.


def test_classification_selection_uses_auc_and_bounded_probabilities():
    b = fixture()
    b['y'] = (b['y'] > 1).astype(float)
    b['p'] = np.clip(b['p']/2, 0, 1)
    q = policy.train(b, 'is_gap_direct')
    prediction, _ = q.predict(policy.inputs(b))
    assert q.best == max(range(6), key=lambda i: (roc_auc_score(b['y'], b['p'][:, i]), -i))
    assert all(np.all((p >= 0) & (p <= 1)) for p in prediction.values())
