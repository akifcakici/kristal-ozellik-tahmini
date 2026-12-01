"""Safety and endpoint-definition checks; no live model inference or HTTP."""
from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
import pytest

import complete_crystal_validation as study
from v9_pure_equal_router.common import save, sha, key, commit_npz


@pytest.mark.parametrize('gap,typ,label,reason', [
    (0., 'metal', None, 'nonpositive_gap'),
    (0., 'insulator-indirect', None, 'nonpositive_gap'),
    (1., 'insulator_direct', 1, 'eligible'),
    (1., ' INSULATOR-INDIRECT ', 0, 'eligible'),
    (1., None, None, 'missing_gap_type'),
    (1., 'unknown', None, 'other_gap_type'),
])
def test_explicit_directness_labels_and_metals(gap, typ, label, reason):
    assert study.directness_label(gap, typ) == (label, reason)


def test_invalid_type_is_not_silently_an_indirect_label():
    with pytest.raises(ValueError): study.directness_label(1., ['direct'])


def test_development_overlap_is_target_specific_and_uses_identity_and_composition():
    rows = [{'mid': 'new:a', 'source_group': 'a'}, {'mid': 'new:b', 'source_group': 'b'},
            {'mid': 'new:c', 'source_group': 'c'}]
    development = {'volume': {'ids': np.array(['old:a', 'new:b']), 'groups': np.array(['a', 'else'])},
                   'is_gap_direct': {'ids': np.array(['old:z']), 'groups': np.array(['z'])}}
    r = study.overlap_audit(rows, development)
    assert r['volume']['development_eligible'] == [False, False, True]
    assert r['is_gap_direct']['development_eligible'] == [True, True, True]


@pytest.mark.parametrize('marker', ['labels_opened.json', 'sealed_targets', 'evaluation.json'])
def test_target_access_blocks_prediction_registration(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    (tmp_path/marker).write_text('{}', encoding='utf-8')
    source = Mock(side_effect=AssertionError('No new predictions allowed'))
    monkeypatch.setattr(study, 'source_verified', source)
    with pytest.raises(ValueError, match='target access'): study.predict()
    source.assert_not_called()


def test_score_without_prediction_lock_cannot_open_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'protocol', lambda: {})
    fetch = Mock(); monkeypatch.setattr(study, 'open_targets', fetch)
    with pytest.raises(FileNotFoundError): study.score()
    fetch.assert_not_called()


def test_corrupt_locked_predictions_cannot_open_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    monkeypatch.setattr(study, 'protocol', lambda: {})
    path = tmp_path/'predictions.npz'; path.write_bytes(b'changed')
    save(tmp_path/'prediction_lock.json', {'context': key({}), 'new_targets_opened': False,
         'methods': list(study.METHODS), 'artifacts': {str(path): 'wrong'}})
    fetch = Mock(); monkeypatch.setattr(study, 'open_targets', fetch)
    with pytest.raises(ValueError, match='artifact changed'): study.score()
    fetch.assert_not_called()


def test_marker_precedes_any_target_request(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    save(tmp_path/'prediction_lock.json', {'unit': 'fixture'})
    save(tmp_path/'protocol.json', {'unit': 'fixture'})
    monkeypatch.setattr(study, 'locked_predictions', lambda: ({}, [], {}))
    def fetch(rows, marker):
        assert marker.exists()
        access = study.read(marker)
        assert access['prediction_lock_sha256'] == sha(tmp_path/'prediction_lock.json')
        assert access['refit_allowed'] is False
        raise RuntimeError('unit test stops before HTTP')
    monkeypatch.setattr(study, 'open_targets', fetch)
    with pytest.raises(RuntimeError, match='before HTTP'): study.score()


def test_bad_target_checkpoint_is_not_refetched_or_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path/'new')
    monkeypatch.setattr(study, 'SOURCE', tmp_path/'source')
    save(study.SOURCE/'sealed_targets/a.json', {'band_gap': 1.})
    marker = tmp_path/'marker.json'; save(marker, {})
    save(study.OUT/'sealed_targets/a.json', {'context': 'wrong', 'target_key': 'wrong', 'targets': {}})
    fetch = Mock(); monkeypatch.setattr(study.band, 'official_request', fetch)
    with pytest.raises(ValueError, match='checkpoint changed'):
        study.target_checkpoint({'mid': 'unit:a', 'entry': 'TEST/a', 'geometry_key': 'unit'}, marker, None)
    fetch.assert_not_called()


def endpoint_fixture(target):
    y = np.tile([0., 1.], 30) if target == 'is_gap_direct' else np.arange(60.)
    forecast = .2+.6*y if target == 'is_gap_direct' else y+.5
    p = {'groups': np.array([str(i) for i in range(len(y))]), 'ids': np.array([f'unit:{i}' for i in range(len(y))]),
         target+'_predictions': np.column_stack([forecast for _ in study.METHODS])}
    state = {'overlap_audit': {target: {'excluded_development_ids': []}}, 'minimum_each_directness_class': 20,
             'bootstrap_draws': 64, 'permutations': 64, 'seed': 123, 'classification_threshold': .5}
    return y, p, state


@pytest.mark.parametrize('target', study.TARGETS)
def test_equal_forecasts_never_claim_an_improvement(target):
    y, p, state = endpoint_fixture(target)
    r = study.endpoint(target, y, np.ones(len(y), bool), p, state)
    assert r['status'] == 'scored'
    for c in r['evaluation']['comparisons'].values():
        assert c['primary_gain'] == 0
        assert c['ci95'] == [0., 0.]
        assert c['holm_adjusted_p'] == 1.
    if target == 'is_gap_direct':
        assert r['evaluation']['metrics']['selected']['Accuracy'] == 1.
        assert r['evaluation']['metrics']['selected']['ConfusionMatrix_true_rows_predicted_columns_0_indirect_1_direct'] == [[30, 0], [0, 30]]


def test_single_class_returns_no_superiority_claim():
    y, p, state = endpoint_fixture('is_gap_direct'); y[:] = 0
    r = study.endpoint('is_gap_direct', y, np.ones(len(y), bool), p, state)
    assert r['status'] == 'insufficient_population'
    assert r['evaluation'] is None


def test_damaged_prediction_alignment_stops_before_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path/'new')
    monkeypatch.setattr(study, 'SOURCE', tmp_path/'source')
    state = {}; monkeypatch.setattr(study, 'protocol', lambda: state)
    save(study.SOURCE/'cohorts_blind.json', {'cohorts': {'final': [{'mid': 'unit:a', 'source_group': 'a'}]}})
    path = study.OUT/'predictions.npz'
    commit_npz(path, key(state), ids=np.array(['unit:wrong']), groups=np.array(['a']))
    save(study.OUT/'prediction_lock.json', {'context': key(state), 'methods': list(study.METHODS),
         'new_targets_opened': False, 'artifacts': {str(path): sha(path)}})
    with pytest.raises(ValueError, match='alignment failed'): study.locked_predictions()


def test_three_target_family_keeps_insufficient_endpoint_in_denominator():
    band = {'result': {'rows': 1200, 'metrics': {'llmprop': {'MAE': 1.}, 'candidate': {'MAE': .5}},
            'primary_comparisons': {'llmprop': {'mae_reduction': .5, 'ci95': [.3, .7],
              'familywise_one_sided_lower_bound': .2, 'paired_cluster_swap_p_one_sided': .02}}}}
    goals = study.combine_goals(band, {t: {'rows': 0, 'evaluation': None} for t in study.TARGETS})
    assert goals['band_gap']['holm_across_three_targets_p'] == pytest.approx(.06)
    assert not any(g['superiority_supported'] for g in goals.values())


@pytest.mark.parametrize('type_available', [False, True])
def test_official_targets_are_verified_and_checkpoint_resume_needs_no_http(tmp_path, monkeypatch, type_available):
    monkeypatch.setattr(study, 'OUT', tmp_path/'new')
    monkeypatch.setattr(study, 'SOURCE', tmp_path/'source')
    save(study.SOURCE/'sealed_targets/a.json', {'band_gap': 1.2})
    marker = tmp_path/'marker.json'; save(marker, {'unit': 'fixture'})
    geometry = {'unit_geometry': 'same locked geometry'}
    archive = study.band.registration.archive
    monkeypatch.setattr(archive, 'input_entry', lambda entry, fetch: 'unit:a')
    monkeypatch.setattr(archive, 'input_geometry', lambda entry, mid, pool, fetch: geometry)
    monkeypatch.setattr(archive.geometry, 'structure', lambda g: SimpleNamespace(volume=10.))
    keywords = ['Egap', 'volume_cell'] + (['Egap_type'] if type_available else [])
    fields = {'Egap': 1.2, 'volume_cell': 10., 'Egap_type': 'insulator_direct', 'keywords': keywords}
    fetch = Mock(side_effect=lambda relative, field: (fields[field], 'unit official origin'))
    monkeypatch.setattr(study.band, 'official_request', fetch)
    row = {'mid': 'unit:a', 'entry': 'TEST/a', 'geometry_key': key(geometry)}
    target, path = study.target_checkpoint(row, marker, None)
    assert target['volume'] == 10.
    assert target['is_gap_direct'] == (1 if type_available else None)
    assert target['directness_reason'] == ('eligible' if type_available else 'missing_gap_type')
    assert path.exists()
    fetch.reset_mock(); fetch.side_effect = AssertionError('No request on resume')
    assert study.target_checkpoint(row, marker, None)[0] == target
    fetch.assert_not_called()


def test_geometry_volume_mismatch_does_not_create_a_target_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path/'new')
    monkeypatch.setattr(study, 'SOURCE', tmp_path/'source')
    save(study.SOURCE/'sealed_targets/a.json', {'band_gap': 1.2})
    marker = tmp_path/'marker.json'; save(marker, {})
    geometry = {'unit': 'geometry'}; archive = study.band.registration.archive
    monkeypatch.setattr(archive, 'input_entry', lambda *args: 'unit:a')
    monkeypatch.setattr(archive, 'input_geometry', lambda *args: geometry)
    monkeypatch.setattr(archive.geometry, 'structure', lambda g: SimpleNamespace(volume=100.))
    fields = {'keywords': ['Egap', 'volume_cell', 'Egap_type'], 'Egap': 1.2, 'volume_cell': 10.}
    monkeypatch.setattr(study.band, 'official_request', lambda relative, field: (fields[field], 'unit origin'))
    with pytest.raises(ValueError, match='inconsistent geometry'):
        study.target_checkpoint({'mid': 'unit:a', 'entry': 'TEST/a', 'geometry_key': key(geometry)}, marker, None)
    assert not (study.OUT/'sealed_targets/a.json').exists()
