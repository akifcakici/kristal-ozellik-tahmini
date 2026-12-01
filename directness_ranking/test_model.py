import joblib
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from expert_selection import policy
from . import model, experiment


def fixture(n=72):
    rng = np.random.default_rng(29); y = (np.arange(n) % 2).astype(float)
    return {'ids': np.array([f'unit:{i}' for i in range(n)]),
            'groups': np.array([f'g{i//2}' for i in range(n)]), 'y': y,
            'domain': np.array(['aflow' if i < n//2 else 'mp' for i in range(n)]),
            'positive_gap': np.ones(n, bool), 'p': np.clip(.2+.5*y[:, None]+rng.normal(0, .1, (n, 6)), .01, .99),
            'f': rng.normal(size=(n, 5)), 'conf': rng.uniform(size=(n, 4, 5)),
            'support': rng.uniform(size=(n, 4, 2)), 'regimes': np.arange(n) % 6}


def test_ranking_gradient_matches_independent_finite_differences():
    rng = np.random.default_rng(71)
    design = rng.normal(size=(16, 4)); predictions = rng.uniform(size=(16, 6))
    pairs = (np.arange(0, 16, 2), np.arange(1, 16, 2), np.full(8, 1/8))
    anchor = rng.normal(0, .1, size=(4, 6)); parameters = rng.normal(0, .1, size=24)
    loss, gradient = model.objective(parameters, design, predictions, pairs, anchor, .1)
    numerical = approx_fprime(parameters, lambda p: model.objective(p, design, predictions, pairs, anchor, .1)[0], 1e-7)
    assert np.isfinite(loss)
    np.testing.assert_allclose(gradient, numerical, atol=2e-7, rtol=2e-5)


def test_training_pairs_are_source_balanced_and_composition_disjoint():
    b = fixture(); positive, negative, weights = model.training_pairs(b, budget=128)
    assert np.all(b['y'][positive] == 1) and np.all(b['y'][negative] == 0)
    assert np.all(b['groups'][positive] != b['groups'][negative])
    np.testing.assert_array_equal(b['domain'][positive], b['domain'][negative])
    assert weights.sum() == pytest.approx(1.)
    for source in ('aflow', 'mp'): assert weights[b['domain'][positive] == source].sum() == pytest.approx(.5)


def test_one_class_source_cannot_silently_disappear():
    b = fixture(); b['y'][b['domain'] == 'mp'] = 0
    with pytest.raises(ValueError, match='both classes'): model.training_pairs(b)


def test_rank_gates_are_convex_and_portable(tmp_path):
    b = fixture(); x = policy.inputs(b)
    static = model.fit(b); dynamic = model.fit(b, dynamic=True, static=static)
    for gate in (static, dynamic):
        w = gate.weights(x)
        assert np.all(w >= 0)
        np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-12)
        np.testing.assert_allclose(gate.predict(x), np.sum(w*x['p'], axis=1))
        assert gate.receipt['maximum_gradient'] < 1e-4 or gate.receipt['converged']
    path = tmp_path/'gate.joblib'; joblib.dump(dynamic, path)
    np.testing.assert_allclose(joblib.load(path).predict(x), dynamic.predict(x))
    with pytest.raises(ValueError, match='Inference accepts'): dynamic.predict({**x, 'y': b['y']})


def test_monotone_calibration_preserves_rank_and_never_flips_labels():
    score = np.linspace(.1, .9, 40); y = np.r_[np.zeros(20), np.ones(20)]
    calibration = model.fit_calibration(y, score)
    probabilities = calibration.predict(score)
    assert calibration.slope > 0 and np.all(np.diff(probabilities) > 0)
    assert np.all((probabilities > 0) & (probabilities < 1))
    reversed_case = model.fit_calibration(y[::-1], score)
    assert reversed_case.slope == pytest.approx(0., abs=1e-8)


def test_inner_rank_selection_respects_outer_holdout(monkeypatch):
    b = fixture(); held = np.arange(12)
    pool = experiment.alignment.fit_indices(b, np.arange(72), held, 'positive_gap')
    observed = []
    def train(fit):
        assert not set(fit['groups']) & set(b['groups'][held])
        observed.append(len(fit['y'])); return {}
    monkeypatch.setattr(experiment, 'train', train)
    monkeypatch.setattr(experiment, 'predict', lambda pack, x: {k: x['p'][:, 0] for k in experiment.RAW_METHODS})
    selection, calibrators = experiment.choose(b, pool, np.arange(12, 36))
    assert len(observed) == 3 and not selection['dynamic_enabled']
    assert set(calibrators) == set(experiment.RAW_METHODS)


def test_full_rank_fold_matches_prior_folds_and_resumes_without_training(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'OUT', tmp_path/'ranking')
    monkeypatch.setattr(experiment.alignment, 'OUT', tmp_path/'alignment')
    b = fixture(); assessment = np.arange(36)
    fit, held = next(experiment.GroupKFold(5).split(assessment, groups=b['groups'][assessment]))
    prior = experiment.alignment.OUT/'folds/positive_gap/0/predictions.npz'
    experiment.commit_npz(prior, 'prior-unit-context', held_local=held)
    z, selection = experiment.fold(b, assessment, fit, held, 0, 'unit-context')
    assert z['predictions'].shape == (len(held), len(experiment.METHODS))
    assert np.isfinite(z['predictions']).all()
    assert not set(b['groups'][z['fit_indices']]) & set(b['groups'][z['held_indices']])
    def forbidden(*args, **kwargs): raise AssertionError('No new training on resume')
    monkeypatch.setattr(experiment, 'train', forbidden)
    repeated, repeated_selection = experiment.fold(b, assessment, fit, held, 0, 'unit-context')
    np.testing.assert_array_equal(z['predictions'], repeated['predictions'])
    assert selection == repeated_selection


def test_mismatched_prior_fold_is_rejected_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'OUT', tmp_path/'ranking')
    monkeypatch.setattr(experiment.alignment, 'OUT', tmp_path/'alignment')
    prior = experiment.alignment.OUT/'folds/positive_gap/0/predictions.npz'
    experiment.commit_npz(prior, 'prior-unit-context', held_local=np.array([0]))
    with pytest.raises(ValueError, match='matched prior folds'):
        experiment.fold({}, np.array([]), np.array([]), np.array([1]), 0, 'unit-context')
