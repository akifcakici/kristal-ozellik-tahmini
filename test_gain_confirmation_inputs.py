"""Synthetic safety tests for fresh input preparation; no archive/model calls."""
from contextlib import contextmanager
from unittest.mock import Mock
import numpy as np
import pytest

import gain_confirmation_inputs as study


def test_fresh_plan_excludes_every_consumed_path_and_exposed_identity(monkeypatch):
    paths = [f'synthetic/{i}' for i in range(1305)]
    prior = {'ordered_paths': paths, 'excluded_paths': ['older/path'], 'legacy_ids': ['older-id'],
             'development_ids': [], 'development_compositions': [], 'inventory_sha256': 'fixture',
             'rest_decisions_sha256': 'fixture'}
    db = Mock(); db.execute.return_value = [(p, '{"mid":"exposed-'+str(i)+'"}') for i, p in enumerate(paths[:3])]
    @contextmanager
    def fake_readonly(_): yield db
    monkeypatch.setattr(study, 'readonly', fake_readonly)
    monkeypatch.setattr(study, 'read', lambda _: prior)
    monkeypatch.setattr(study, 'verify', lambda _: None)
    monkeypatch.setattr(study, 'sha', lambda _: 'fixture')
    b = {'ids': np.array(['development-id']), 'groups': np.array(['development-composition'])}
    plan = study.candidate_plan(b)
    assert not set(paths[:3]) & set(plan['ordered_paths'])
    assert set(plan['ordered_paths']) == set(paths[3:])
    assert {'exposed-0', 'exposed-1', 'exposed-2'} <= set(plan['legacy_ids'])
    assert plan['development_ids'] == ['development-id']
    assert plan['development_compositions'] == ['development-composition']
    assert study.candidate_plan(b) == plan


def test_existing_registration_does_not_refit(monkeypatch, tmp_path):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    (tmp_path/'registration_status.json').write_text('{}', encoding='utf-8')
    verify = Mock(); load = Mock(side_effect=AssertionError('Must not refit'))
    monkeypatch.setattr(study, 'verify_registration', verify)
    monkeypatch.setattr(study.gain, 'load_development', load)
    study.prepare()
    verify.assert_called_once(); load.assert_not_called()


def test_screen_rejects_prior_target_opening(monkeypatch, tmp_path):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'verify_registration', lambda: {'test_quota': study.QUOTA})
    (tmp_path/'final_labels_opened.json').write_text('{}', encoding='utf-8')
    run = Mock(side_effect=AssertionError('Must not screen after target opening'))
    monkeypatch.setattr(study.screener, 'screen', run)
    with pytest.raises(ValueError, match='Target access'):
        study.screen(300)
    run.assert_not_called()
