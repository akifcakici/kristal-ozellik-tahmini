"""Synthetic safety/statistics checks; no real inference or archive requests."""
from unittest.mock import Mock
import json

import numpy as np
import pytest

import gain_confirmation_evaluate as study
from gain_confirmation_statistics import evaluate
from expert_selection.test_policy import fixture
from expert_selection import policy
from gain_calibration_research import CalibratedGain
from v9_pure_equal_router.common import key, sha, commit_npz


@pytest.mark.parametrize('marker', ['final_labels_opened.json', 'sealed_targets', 'evaluation.json'])
def test_predict_stops_after_target_access(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    (tmp_path/marker).write_text('{}', encoding='utf-8')
    model_call = Mock(side_effect=AssertionError('No inference allowed'))
    monkeypatch.setattr(study.inference, 'make_packet', model_call)
    with pytest.raises(ValueError, match='Target access'):
        study.predict()
    model_call.assert_not_called()


def test_no_prediction_lock_no_target_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'inputs_verified', lambda: ({}, {}))
    monkeypatch.setattr(study, 'prediction_state', lambda: {})
    fetch = Mock(side_effect=AssertionError('No target fetch allowed'))
    monkeypatch.setattr(study, 'open_targets', fetch)
    with pytest.raises(FileNotFoundError): study.score()
    fetch.assert_not_called()


def test_corrupt_prediction_lock_blocks_target_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'inputs_verified', lambda: ({}, {}))
    monkeypatch.setattr(study, 'prediction_state', lambda: {})
    p = tmp_path/'synthetic-fixture.npz'; p.write_bytes(b'unit fixture')
    (tmp_path/'final_prediction_lock.json').write_text(json.dumps({'artifacts': {str(p): 'bad-checksum'}}), encoding='utf-8')
    fetch = Mock(side_effect=AssertionError('No target fetch allowed'))
    monkeypatch.setattr(study, 'open_targets', fetch)
    with pytest.raises(ValueError, match='artifact changed'): study.score()
    fetch.assert_not_called()


@pytest.mark.parametrize('enabled', [False, True])
def test_weight_trace_reconstructs_the_frozen_formula(enabled):
    b = fixture(); x = policy.inputs(b)
    learner = Mock(); learner.predict.return_value = np.random.default_rng(7).normal(size=(len(b['y']), 12))
    mixing = np.arange(1., 12.); mixing /= mixing.sum()
    model = CalibratedGain(np.eye(6)[2], learner, .2, mixing, np.eye(6)[1], enabled)
    w = study.candidate_weights(model, x)
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-12)
    np.testing.assert_allclose((w*x['p']).sum(axis=1), model.predict(x), atol=1e-12)
    assert np.all(w >= 0)


def test_identical_forecasts_never_claim_superiority():
    y = np.arange(20.)
    p = {k: y+.2 for k in (*study.CONTROLS, 'candidate', 'linear_dynamic_control', 'constant_gate_control')}
    r = evaluate(y, p, np.array([str(i//2) for i in range(20)]), study.CONTROLS, draws=64, randomizations=64)
    assert not r['primary_success']
    for q in r['primary_comparisons'].values():
        assert q['mae_reduction'] == 0
        assert q['ci95'] == [0., 0.]
        assert q['holm_adjusted_p'] == 1.


def test_positive_gain_orientation_and_full_primary_family():
    y = np.arange(100.)
    p = {k: y+1 for k in (*study.CONTROLS, 'linear_dynamic_control', 'constant_gate_control')}
    p['candidate'] = y.copy()
    r = evaluate(y, p, np.array([str(i) for i in range(100)]), study.CONTROLS, draws=128, randomizations=1024)
    assert r['primary_success']
    assert len(r['primary_comparisons']) == 11
    assert all(q['mae_reduction'] == 1. and q['ci95'] == [1., 1.] for q in r['primary_comparisons'].values())


def test_label_marker_is_written_before_any_target_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    rows = [{'mid': 'unit:a', 'source_group': 'a', 'stratum': 'seen'},
            {'mid': 'unit:b', 'source_group': 'b', 'stratum': 'unseen'}]
    monkeypatch.setattr(study, 'inputs_verified', lambda: ({}, {'cohorts': {'final': rows}}))
    monkeypatch.setattr(study, 'prediction_state', lambda: {})
    (tmp_path/'prediction_protocol.json').write_text('{}', encoding='utf-8')
    lock = {'context': key({}), 'artifacts': {}, 'labels_opened': False, 'methods': list(study.METHODS), 'rows': 2}
    (tmp_path/'final_prediction_lock.json').write_text(json.dumps(lock), encoding='utf-8')
    commit_npz(tmp_path/'final_predictions.npz', key({}), ids=np.array(['unit:a', 'unit:b']),
               groups=np.array(['a', 'b']), strata=np.array(['seen', 'unseen']), predictions=np.zeros((2, len(study.METHODS))))
    def fake_fetch(_, marker):
        assert marker.exists()
        access = json.loads(marker.read_text(encoding='utf-8'))
        assert access['prediction_lock_sha256'] == sha(tmp_path/'final_prediction_lock.json')
        assert access['refit_allowed'] is False
        raise RuntimeError('unit-fixture-stop')
    monkeypatch.setattr(study, 'open_targets', fake_fetch)
    with pytest.raises(RuntimeError, match='unit-fixture-stop'): study.score()


def test_changed_target_checkpoint_is_not_refetched(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    marker = tmp_path/'final_labels_opened.json'; marker.write_text('{}', encoding='utf-8')
    sealed = tmp_path/'sealed_targets'; sealed.mkdir()
    (sealed/'unit_1.json').write_text(json.dumps({'context': 'wrong-context', 'band_gap': .5, 'content_sha256': key(.5)}), encoding='utf-8')
    network = Mock(side_effect=AssertionError('No request allowed'))
    monkeypatch.setattr(study, 'official_request', network)
    rows = [{'mid': 'aflow:unit_1', 'entry': 'unit/fixture', 'geometry_key': 'fixture'}]
    with pytest.raises(ValueError, match='checkpoint context'): study.open_targets(rows, marker)
    network.assert_not_called()
