from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from . import system, statistics, confirmation
from directness_ranking.model import Calibration
from expert_selection import policy


def test_graph_adapter_matches_frozen_full_order_reference(monkeypatch):
    monkeypatch.setattr(system, 'assert_packet', lambda p: None)
    encoder = CountVectorizer(dtype=np.float32).fit(['alpha beta gamma'])
    texts = ['alpha', 'beta', 'alpha beta', 'alpha gamma', 'alpha beta']
    incidence = encoder.transform(texts); idf = np.array([1., 2., 3.], np.float32)
    index = SimpleNamespace(graph_encoder=encoder, graph_idf=idf, graph=normalize(incidence.multiply(idf).tocsr()),
        id_set={'train'}, targets={'is_gap_direct': np.array([0., 1., np.nan, 1., 0.])})
    packets = [{'material_id': 'new', 'masked_description': 'alpha beta'}]
    observed = system.graph_predictions(index, packets)
    q = normalize(encoder.transform(['alpha beta']).multiply(idf).tocsr())
    score = (index.graph@q.T).toarray().ravel()
    order = np.lexsort((np.arange(len(score)), -score))
    donors = order[np.isfinite(index.targets['is_gap_direct'][order]) & (score[order] > 0)][:8]
    expected = np.average(index.targets['is_gap_direct'][donors], weights=np.exp((score[donors]-score[donors[0]])/.1))
    np.testing.assert_array_equal(observed, [expected])
    with pytest.raises(ValueError, match='TRAIN'): system.graph_predictions(index, [{'material_id': 'train'}])
    with pytest.raises(ValueError, match='No shared graph'): system.graph_predictions(index, [{'material_id': 'new', 'masked_description': 'unknown'}])


def test_three_property_interface_and_direct_branch():
    n = 8; p = np.tile(np.linspace(.1, .9, n)[:, None], (1, 6))
    x = {'p': p, 'f': np.ones((n, 5)), 'conf': np.ones((n, 4, 5)), 'support': np.ones((n, 4, 2)), 'regimes': np.zeros(n)}
    volume = SimpleNamespace(predict=lambda x: ({'tree_soft': x['p'][:, 0]*100}, {}))
    band = SimpleNamespace(predict=lambda x: x['p'][:, 0]*2)
    model = system.CrystalSystem(volume, 'tree_soft', band, Calibration(2., -1.), .5)
    forecasts = model.predict({k: x for k in ('volume', 'band_gap', 'is_gap_direct')})
    np.testing.assert_array_equal(forecasts['volume'], p[:, 0]*100)
    np.testing.assert_array_equal(forecasts['band_gap'], p[:, 0]*2)
    np.testing.assert_allclose(forecasts['is_gap_direct_probability'], expit(2*p[:, 3]-1))
    with pytest.raises(ValueError, match='Inference accepts'):
        model.predict({k: {**x, 'y': np.zeros(n)} for k in ('volume', 'band_gap', 'is_gap_direct')})
    with pytest.raises(ValueError): model.predict_direct([np.nan])


def test_cluster_auc_comparison_is_invariant_to_monotone_score_scales():
    rng = np.random.default_rng(12); y = np.tile([0., 1.], 90); groups = np.array([str(i//2) for i in range(len(y))])
    base = np.clip(.2+.2*y+rng.normal(0, .2, len(y)), .01, .99)
    candidate = np.clip(.2+.5*y+rng.normal(0, .15, len(y)), .01, .99)
    names = ('llmprop', 'system'); thresholds = dict.fromkeys(names, .5)
    a = statistics.compare(y, dict(zip(names, (base, candidate))), groups, thresholds, draws=128)
    b = statistics.compare(y, dict(zip(names, (base**3, expit(candidate)))), groups, thresholds, draws=128)
    assert a['auc_gain_vs_llmprop'] == b['auc_gain_vs_llmprop']
    assert a['ci95'] == b['ci95']
    assert a['three_property_adjusted_one_sided_lower_bound'] == b['three_property_adjusted_one_sided_lower_bound']


def test_identical_rankings_never_claim_superiority():
    y = np.tile([0., 1.], 60); p = .2+.5*y; groups = np.array([str(i) for i in range(len(y))])
    r = statistics.compare(y, {'llmprop': p, 'system': p**2}, groups, {'llmprop': .5, 'system': .5}, draws=64)
    assert r['ci95'] == [0., 0.] and not r['superiority_supported']


@pytest.mark.parametrize('marker', ['labels_opened.json', 'sealed_targets', 'evaluation.json'])
def test_prediction_cannot_restart_after_target_access(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(confirmation, 'OUT', tmp_path); (tmp_path/marker).write_text('{}', encoding='utf-8')
    source = Mock(); monkeypatch.setattr(confirmation, 'registered', source)
    with pytest.raises(ValueError, match='Targets already opened'): confirmation.predict()
    source.assert_not_called()


def test_no_lock_no_target_access(monkeypatch):
    monkeypatch.setattr(confirmation, 'predictions', Mock(side_effect=FileNotFoundError('No lock')))
    fetch = Mock(); monkeypatch.setattr(confirmation, 'get_targets', fetch)
    with pytest.raises(FileNotFoundError): confirmation.score()
    fetch.assert_not_called()


def test_marker_precedes_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(confirmation, 'OUT', tmp_path)
    confirmation.save(tmp_path/'prediction_lock.json', {})
    monkeypatch.setattr(confirmation, 'predictions', lambda: ({}, [], {}))
    def fetch(rows, marker):
        assert marker.exists()
        assert confirmation.read(marker)['prediction_lock_sha256'] == confirmation.sha(tmp_path/'prediction_lock.json')
        raise RuntimeError('unit test stops before HTTP')
    monkeypatch.setattr(confirmation, 'get_targets', fetch)
    with pytest.raises(RuntimeError, match='before HTTP'): confirmation.score()


def test_corrupt_checkpoint_is_not_refetched(tmp_path, monkeypatch):
    monkeypatch.setattr(confirmation, 'OUT', tmp_path)
    marker = tmp_path/'labels_opened.json'; confirmation.save(marker, {})
    confirmation.save(tmp_path/'sealed_targets/a.json', {'context': 'bad', 'target_key': 'bad', 'targets': {}})
    fetch = Mock(); monkeypatch.setattr(confirmation.alignment.completed.band, 'official_request', fetch)
    with pytest.raises(ValueError, match='checkpoint changed'):
        confirmation.get_targets([{'mid': 'unit:a', 'entry': 'TEST/a', 'geometry_key': 'unit'}], marker)
    fetch.assert_not_called()
