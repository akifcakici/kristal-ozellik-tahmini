"""Synthetic isolation checks: never contact or open real prospective targets."""
from unittest.mock import Mock
import json

import pytest
import prospective_expert_study as study


@pytest.mark.parametrize('marker', ['final_labels_opened.json', 'sealed_targets', 'evaluation.json'])
def test_registration_and_prediction_stop_after_target_access(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(study, 'BLIND', tmp_path)
    (tmp_path/marker).write_text('{}', encoding='utf-8')
    for function in (study.register, study.predict):
        with pytest.raises(ValueError, match='target access'):
            function()


def test_missing_prediction_lock_cannot_open_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'verify_registration', lambda: {})
    fetch = Mock(side_effect=AssertionError('Must not request targets'))
    monkeypatch.setattr(study.original, 'score', fetch)
    with pytest.raises(FileNotFoundError):
        study.score()
    fetch.assert_not_called()


def test_corrupt_prediction_artifact_cannot_open_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'verify_registration', lambda: {})
    fetch = Mock(side_effect=AssertionError('Must not request targets'))
    monkeypatch.setattr(study.original, 'score', fetch)
    artifact = tmp_path/'predictions.npz'
    artifact.write_bytes(b'synthetic unit fixture only')
    (tmp_path/'final_prediction_lock.json').write_text(json.dumps({'artifacts': {str(artifact): 'invalid-sha'},
                                                                   'labels_opened': False}), encoding='utf-8')
    with pytest.raises(ValueError, match='artifact changed'):
        study.score()
    fetch.assert_not_called()
