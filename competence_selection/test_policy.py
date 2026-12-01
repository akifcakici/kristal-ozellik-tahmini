"""Synthetic fixtures test safeguards, never supply research results."""
import numpy as np
import pytest

from expert_selection.test_policy import fixture
from expert_selection import policy as shared
from . import policy


def test_repeated_composition_does_not_inflate_evidence():
    gain = np.ones((96, 6))
    _, _, groups, ess = policy.cluster_evidence(gain, np.full(96, 1/96), np.full(96, 'same'))
    assert groups == 1
    assert ess == pytest.approx(1.)


def test_unsupported_query_abstains_and_weights_stay_simplex():
    b = fixture()
    q = policy.train(b, 'band_gap')
    query = shared.inputs(shared.take(b, np.arange(4)))
    query['f'] = np.full((4, 5), 10000.)
    pred, diag = q.predict(query)
    for name, d in diag.items():
        assert not d['supported'].any()
        assert not d['active'].any()
        base = next(k for k in policy.BASELINES if name.startswith(k+'_local_'))
        np.testing.assert_array_equal(pred[name], pred[base])
        np.testing.assert_allclose(d['weights'].sum(axis=1), 1.)


def test_same_composition_neighbors_force_fallback():
    b = fixture()
    q = policy.train(b, 'band_gap')
    q.groups[:] = 'same'
    pred, diag = q.predict(shared.inputs(shared.take(b, np.arange(4))))
    assert all(not d['active'].any() for d in diag.values())
    assert all(np.all(d['local_composition_count'] == 1) for d in diag.values())


def test_inference_does_not_accept_labels_or_source():
    b = fixture(); q = policy.train(b, 'band_gap')
    for forbidden in ('y', 'domain', 'groups', 'ids'):
        with pytest.raises(ValueError, match='label-free'):
            q.predict({**shared.inputs(b), forbidden: b[forbidden]})


def test_single_source_cannot_enable_source_guarded_dynamic_selection():
    b = fixture(); b['domain'] = np.full(len(b['y']), 'only_source')
    selected, receipt = policy.choose(b, 'band_gap')
    assert selected in policy.BASELINES
    assert not receipt['dynamic_enabled']
    assert not receipt['sufficient_source_evidence']
    assert not receipt['outer_labels_used']


def test_source_split_excludes_held_compositions_from_other_sources():
    b = fixture()
    for _, fit, held in policy.source_splits(b):
        assert not set(b['groups'][fit]) & set(b['groups'][held])


def test_probability_validation_at_prediction_boundary():
    b = fixture(); b['y'] = (b['y'] > 1.).astype(float); b['p'] = np.clip(b['p']/2, 0, 1)
    q = policy.train(b, 'is_gap_direct')
    query = shared.inputs(b); query['p'] = np.full_like(b['p'], 1.1)
    with pytest.raises(ValueError, match='probabilities'):
        q.predict(query)
