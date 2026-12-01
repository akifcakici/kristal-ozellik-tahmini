"""Development split, selection and portable model checks; no real inference."""
from types import SimpleNamespace
import joblib
import numpy as np
import pytest

import directness_task_alignment as study
from expert_selection import policy


def fixture(n=72):
    rng = np.random.default_rng(91)
    y = (np.arange(n) % 2).astype(float)
    return {'ids': np.array([f'unit:{i}' for i in range(n)]), 'groups': np.array([f'g{i//2}' for i in range(n)]),
            'domain': np.array(['aflow' if i < n//2 else 'mp' for i in range(n)]),
            'positive_gap': np.ones(n, bool), 'y': y,
            'p': np.clip(.2+.5*y[:, None]+rng.normal(0, .08, (n, 6)), .01, .99),
            'f': rng.normal(size=(n, 5)), 'conf': rng.uniform(size=(n, 4, 5)),
            'support': rng.uniform(size=(n, 4, 2)), 'regimes': np.arange(n) % 6}


def test_held_composition_is_removed_from_every_training_source():
    b = fixture(12)
    b['groups'][8] = b['groups'][0]
    b['positive_gap'][5] = False
    fit = study.fit_indices(b, np.arange(12), np.array([0]), 'positive_gap')
    assert not {0, 1, 5, 8} & set(fit)
    assert 5 in study.fit_indices(b, np.arange(12), np.array([0]), 'all_rows')


def test_unknown_training_condition_is_rejected():
    with pytest.raises(ValueError): study.fit_indices(fixture(), np.arange(72), np.array([0]), 'unknown')


def test_inner_selection_does_not_use_outer_held_compositions(monkeypatch):
    b = fixture(); held = np.arange(12)
    pool = study.fit_indices(b, np.arange(72), held, 'positive_gap')
    assessment = np.arange(12, 36)
    observed = []
    def train(fit):
        observed.append(set(fit['groups']))
        assert not set(fit['groups']) & set(b['groups'][held])
        def predict(x):
            assert set(x) == policy.INFERENCE_KEYS
            return {k: x['p'][:, 0] for k in (*study.BASELINES, *policy.DYNAMIC)}
        return SimpleNamespace(predict=predict)
    monkeypatch.setattr(study, 'train', train)
    choice = study.choose(b, pool, assessment, 'positive_gap')
    assert len(observed) == 3
    assert not choice['dynamic_enabled']  # identical scores must use a baseline
    assert all(f['composition_overlap'] == 0 for f in choice['inner_folds'])


def test_training_threshold_has_the_expected_operating_direction():
    y = np.array([0., 0., 1., 1.]); p = np.array([.1, .2, .3, .4])
    threshold = study.threshold_from_training(y, p)
    np.testing.assert_array_equal(p >= threshold, y.astype(bool))


def test_portable_model_parts_roundtrip_and_inference_rejects_labels(tmp_path):
    b = fixture(); model = study.train(b); x = policy.inputs(b)
    prediction = model.predict(x)
    path = tmp_path/'parts.joblib'
    joblib.dump({'risk': model.risk, 'stack': model.stack}, path)
    restored = study.Models(**joblib.load(path))
    for k, v in restored.predict(x).items(): np.testing.assert_allclose(v, prediction[k])
    with pytest.raises(ValueError, match='Inference accepts'): restored.predict({**x, 'y': b['y']})


def test_completed_fold_rejects_changed_context(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    path = tmp_path/'folds/positive_gap/0/prediction_lock.json'
    study.save(path, {'context': 'old', 'artifacts': {}})
    with pytest.raises(ValueError, match='context changed'):
        study.run_fold({}, np.array([]), 'positive_gap', np.array([]), np.array([]), 'changed', 0)


def test_real_meta_model_fold_is_complete_and_resumes_without_retraining(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'OUT', tmp_path)
    b = fixture(); assessment = np.arange(36)
    fit_local, held_local = next(study.GroupKFold(5).split(assessment, groups=b['groups'][assessment]))
    z, selection = study.run_fold(b, assessment, 'positive_gap', fit_local, held_local, 'unit-context', 0)
    assert z['predictions'].shape == (len(held_local), len(study.METHODS))
    assert np.isfinite(z['predictions']).all()
    assert not set(b['groups'][z['fit_indices']]) & set(b['groups'][z['held_indices']])
    assert 0 <= selection['threshold'] <= 1
    def forbidden(*args, **kwargs): raise AssertionError('No refit on resume')
    monkeypatch.setattr(study, 'train', forbidden)
    resumed, repeated = study.run_fold(b, assessment, 'positive_gap', fit_local, held_local, 'unit-context', 0)
    np.testing.assert_array_equal(resumed['predictions'], z['predictions'])
    assert repeated == selection
