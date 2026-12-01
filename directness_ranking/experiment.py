"""Nested, matched development comparison of pairwise rank gates and calibration."""
from pathlib import Path
from unittest.mock import patch
import argparse

import joblib
import numpy as np
from filelock import FileLock
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import directness_task_alignment as alignment
from expert_selection import policy, scoring
from v9_pure_equal_router.common import ROOT, read, save, sha, key, verify, checked_npz, commit_npz
from . import model

OUT = ROOT/'results/real_research/directness_ranking_development'
SOURCES = ('pooled', 'target')
BASELINES = (*policy.EXPERTS, 'equal_mean', *[s+'_'+m for s in SOURCES for m in ('rank_static', 'logistic', 'constant')])
DYNAMIC = tuple(s+'_rank_dynamic' for s in SOURCES)
RAW_METHODS = (*BASELINES, *DYNAMIC)
METHODS = (*RAW_METHODS, 'selected', 'baseline_calibrated')
COMPARATORS = (*BASELINES, 'baseline_calibrated', 'previous_frozen', 'task_aligned')


def load():
    b, assessment, previous, pins = alignment.load_inputs()
    receipt = read(alignment.OUT/'score_commit.json'); verify(receipt['artifacts'])
    old = checked_npz(alignment.OUT/'oof_predictions.npz', key(read(alignment.OUT/'protocol.json')))
    if old['ids'].tolist() != b['ids'][assessment].tolist(): raise ValueError('Previous AFLOW development order differs.')
    files = [*Path(__file__).parent.glob('*.py'), ROOT/'run_directness_ranking.ps1',
             alignment.OUT/'score_commit.json', alignment.OUT/'protocol.json']
    pins.update(receipt['artifacts']); pins.update({str(p.resolve()): sha(p) for p in files})
    return b, assessment, previous, old['positive_gap'][:, alignment.METHODS.index('selected')], pins


def train(block):
    pack = {}
    for source in SOURCES:
        fit = block if source == 'pooled' else policy.take(block, np.flatnonzero(block['domain'] == 'aflow'))
        static = model.fit(fit)
        dynamic = model.fit(fit, dynamic=True, static=static)
        stack = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=1000, random_state=model.SEED))
        stack.fit(alignment.logits(fit['p']), fit['y'], logisticregression__sample_weight=policy.training_weights(fit)*len(fit['y']))
        pack[source+'_rank_static'] = static; pack[source+'_rank_dynamic'] = dynamic
        pack[source+'_logistic'] = stack
        target_inputs = policy.inputs(policy.take(fit, np.flatnonzero(fit['domain'] == 'aflow')))
        pack[source+'_constant'] = dynamic.weights(target_inputs).mean(axis=0)
    return pack


def predict(pack, inputs):
    policy.validate_inputs(inputs)
    forecasts = {**dict(zip(policy.EXPERTS, inputs['p'].T)), 'equal_mean': inputs['p'].mean(axis=1)}
    for name, fitted in pack.items():
        if name.endswith('_logistic'): forecasts[name] = fitted.predict_proba(alignment.logits(inputs['p']))[:, 1]
        elif name.endswith('_constant'): forecasts[name] = inputs['p']@fitted
        else: forecasts[name] = fitted.predict(inputs)
    if set(forecasts) != set(RAW_METHODS) or any(not np.isfinite(v).all() for v in forecasts.values()):
        raise ValueError('Invalid rank-gate forecasts.')
    return forecasts


def choose(block, pool, assessment):
    inner = {k: np.full(len(assessment), np.nan) for k in RAW_METHODS}
    for _, local in GroupKFold(3).split(assessment, groups=block['groups'][assessment]):
        held = assessment[local]
        fit = alignment.fit_indices(block, pool, held, 'positive_gap')
        pack = train(policy.take(block, fit))
        forecasts = predict(pack, policy.inputs(policy.take(block, held)))
        for name in inner: inner[name][local] = forecasts[name]
    if any(not np.isfinite(p).all() for p in inner.values()): raise ValueError('Incomplete inner rank predictions.')
    y = block['y'][assessment]; utilities = {k: float(roc_auc_score(y, p)) for k, p in inner.items()}
    baseline = max(BASELINES, key=lambda k: utilities[k]); nominated = max(DYNAMIC, key=lambda k: utilities[k])
    selected = nominated if utilities[nominated] > utilities[baseline]+1e-4 else baseline
    calibrators = {k: model.fit_calibration(y, p) for k, p in inner.items()}
    threshold = alignment.threshold_from_training(y, calibrators[selected].predict(inner[selected]))
    return {'selected': selected, 'baseline': baseline, 'nominated_dynamic': nominated,
            'dynamic_enabled': selected in DYNAMIC, 'inner_auc': utilities, 'threshold': threshold}, calibrators


def fold(block, assessment, fit_local, held_local, index, context):
    out = OUT/'folds'/str(index); lock = out/'prediction_lock.json'
    if lock.exists():
        r = read(lock)
        if r['context'] != context: raise ValueError('Frozen rank fold changed.')
        verify(r['artifacts']); z = checked_npz(out/'predictions.npz', context)
        if z['held_local'].tolist() != held_local.tolist(): raise ValueError('Rank fold membership changed.')
        return z, read(out/'selection.json')
    prior = alignment.OUT/'folds/positive_gap'/str(index)/'predictions.npz'
    if checked_npz(prior, read(str(prior)+'.json')['context'])['held_local'].tolist() != held_local.tolist():
        raise ValueError('Rank experiment is not using the matched prior folds.')
    held = assessment[held_local]
    pool = alignment.fit_indices(block, np.arange(len(block['y'])), held, 'positive_gap')
    selection, calibrators = choose(block, pool, assessment[fit_local])
    pack = train(policy.take(block, pool))
    raw = predict(pack, policy.inputs(policy.take(block, held)))
    raw['selected'] = calibrators[selection['selected']].predict(raw[selection['selected']])
    raw['baseline_calibrated'] = calibrators[selection['baseline']].predict(raw[selection['baseline']])
    path = out/'predictions.npz'
    commit_npz(path, context, held_local=held_local, held_indices=held, fit_indices=pool,
               predictions=np.column_stack([raw[k] for k in METHODS]),
               decisions=raw['selected'] >= selection['threshold'])
    save(out/'selection.json', selection)
    joblib.dump({'models': pack, 'calibrators': calibrators, 'selection': selection}, out/'models.joblib', compress=3)
    files = [path, Path(str(path)+'.json'), out/'selection.json', out/'models.joblib']
    save(lock, {'context': context, 'artifacts': {str(p): sha(p) for p in files}})
    return checked_npz(path, context), selection


def report(evaluation):
    r = evaluation['comparison']
    lines = ['# Direct/indirect: sıralama hedefli uzman ağırlıklandırması', '',
             'Aynı 608 AFLOW geliştirme kaydı ve aynı bileşim katları. Eğitim yalnız pozitif band aralıklı kayıtları kapsar.',
             'Sabit ve dinamik ağırlıklar aynı çiftli sıralama kaybıyla öğrenilir; kaynak karışımı ve yalnız AFLOW eğitim ayrı adaylardır.',
             'Seçim, ortak skor ölçeği kalibrasyonu ve sınıf eşiği yalnız iç AFLOW katlarında belirlenir.', '',
             '| Yöntem | ROC-AUC | Brier |', '|---|---:|---:|']
    for name, m in r['metrics'].items(): lines.append(f"| {name} | {m['ROC_AUC']:.6f} | {m['Brier']:.6f} |")
    lines += ['', '| Kontrol | AUC kazanımı | %95 GA | Holm p |', '|---|---:|---|---:|']
    for name, q in r['comparisons'].items():
        lo, hi = q['ci95']
        lines.append(f"| {name} | {q['primary_gain']:.6f} | [{lo:.6f}, {hi:.6f}] | {q['holm_adjusted_p']:.6f} |")
    lines += ['', f"Dinamik seçim etkin dış kat: {evaluation['dynamic_enabled_folds']}/5.",
              f"Dengeli doğruluk: {evaluation['threshold_metrics']['BalancedAccuracy']:.6f}; F1: {evaluation['threshold_metrics']['F1']:.6f}.",
              'Brier kalibrasyonu da ölçer; ham sıralama skorları ve kalibre edilmiş sistem çıktısı ayrı satırlardır.',
              'Bulgular geliştirme değerlendirmesidir; hacim ve band aralığı dış sonuçları değiştirilmez.', '']
    p = OUT/'report.md'; p.write_text('\n'.join(lines), encoding='utf-8'); return p


def develop():
    b, assessment, previous, aligned, pins = load(); OUT.mkdir(parents=True, exist_ok=True)
    state = {'data_role': 'Development on previously exposed AFLOW labels.', 'pins': pins,
             'methods': list(METHODS), 'comparators': list(COMPARATORS), 'sources': list(SOURCES),
             'pair_budget_per_source': model.PAIR_BUDGET, 'ranking_temperature': model.TEMPERATURE,
             'static_regularization': model.STATIC_REGULARIZATION, 'dynamic_regularization': model.DYNAMIC_REGULARIZATION,
             'optimizer_max_iterations': model.MAX_ITERATIONS, 'seed': model.SEED,
             'bootstrap_draws': 10000, 'permutations': 10000, 'outer_folds': 5, 'inner_folds': 3,
             'selection_margin': .0001, 'calibration': 'Monotone Platt fit on inner AFLOW OOF scores.',
             'environment': alignment.completed.band.version_snapshot()}
    protocol = OUT/'protocol.json'
    if protocol.exists():
        if read(protocol) != state: raise ValueError('Rank experiment registration changed.')
    else: save(protocol, state)
    context = key(state); commit = OUT/'score_commit.json'
    if commit.exists(): verify(read(commit)['artifacts']); print('[complete]', OUT/'report.md', flush=True); return
    predictions = np.full((len(assessment), len(METHODS)), np.nan)
    decisions = np.zeros(len(assessment), bool); selections = []; locks = []
    for i, (fit_local, held_local) in enumerate(GroupKFold(5).split(assessment, groups=b['groups'][assessment])):
        print('[train] ranking fold', i, 'held', len(held_local), flush=True)
        z, selection = fold(b, assessment, fit_local, held_local, i, context)
        predictions[held_local] = z['predictions']; decisions[held_local] = z['decisions']; selections.append(selection)
        locks.append(OUT/'folds'/str(i)/'prediction_lock.json')
    if not np.isfinite(predictions).all(): raise ValueError('Incomplete rank evaluation.')
    candidate = OUT/'candidate.joblib'; receipt = OUT/'candidate.json'
    if receipt.exists(): verify(read(receipt)['artifacts'])
    else:
        pool = np.flatnonzero(b['positive_gap']); selection, calibrators = choose(b, pool, assessment)
        joblib.dump({'models': train(policy.take(b, pool)), 'calibrators': calibrators, 'selection': selection,
                     'expert_order': list(policy.EXPERTS), 'protocol_sha256': sha(protocol)}, candidate, compress=3)
        save(receipt, {'selection': selection, 'artifacts': {str(candidate): sha(candidate)}})
    path = OUT/'oof_predictions.npz'
    commit_npz(path, context, ids=b['ids'][assessment], groups=b['groups'][assessment], labels=b['y'][assessment],
               predictions=predictions, decisions=decisions)
    forecasts = dict(zip(METHODS, predictions.T)); forecasts.update(previous_frozen=previous, task_aligned=aligned)
    print('[score] Ranking, static, calibration and prior controls.', flush=True)
    with patch.object(scoring, 'COMPARATORS', COMPARATORS):
        comparison = scoring.paired(b['y'][assessment], forecasts, b['groups'][assessment], 'is_gap_direct',
                                     draws=state['bootstrap_draws'], permutations=state['permutations'], seed=model.SEED)
    comparison['uncertainty_scope'] = 'Development, fixed OOF forecasts; Holm/Bonferroni within the listed comparisons.'
    evaluation = {'status': 'completed_development', 'protocol_sha256': sha(protocol), 'comparison': comparison,
                  'dynamic_enabled_folds': sum(s['dynamic_enabled'] for s in selections), 'selections': selections,
                  'threshold_metrics': {'BalancedAccuracy': float(balanced_accuracy_score(b['y'][assessment], decisions)),
                                        'F1': float(f1_score(b['y'][assessment], decisions, zero_division=0))}}
    verify(pins); save(OUT/'evaluation.json', evaluation); report_path = report(evaluation)
    files = [protocol, OUT/'evaluation.json', report_path, path, Path(str(path)+'.json'), candidate, receipt, *locks]
    files += [Path(p) for lock in locks for p in read(lock)['artifacts']]
    save(commit, {'artifacts': {str(p): sha(p) for p in files}})
    print('[complete]', report_path, flush=True)


def check():
    b, assessment, _, _, _ = load()
    print('[ready]', len(assessment), 'matched AFLOW development rows; no LLM/embedding/HTTP calls.', flush=True)
    print('[population]', int(b['positive_gap'].sum()), 'positive-gap training/development rows.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=('check', 'develop', 'status'))
    phase = p.parse_args().phase
    if phase == 'check': check(); return
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        if phase == 'develop': develop()
        else:
            verify(read(OUT/'protocol.json')['pins']); verify(read(OUT/'score_commit.json')['artifacts'])
            print('[verified]', OUT/'report.md')


if __name__ == '__main__': main()
