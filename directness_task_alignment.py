"""Matched, nested AFLOW development comparison of directness training populations.

Uses cached predictions only. No new LLM, embedding or archive requests.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch
import argparse

import joblib
import numpy as np
from filelock import FileLock
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import complete_crystal_validation as completed
from expert_selection import data, policy, scoring
from v9_pure_equal_router.common import ROOT, read, save, sha, key, verify, checked_npz, commit_npz

OUT = ROOT/'results/real_research/directness_task_alignment_development'
BASELINES = (*policy.EXPERTS, 'best_single', 'learned_static', 'equal_mean', 'logistic_stack')
METHODS = (*BASELINES, *policy.DYNAMIC, 'selected')
CONDITIONS = ('all_rows', 'positive_gap')
COMPARATORS = (*scoring.COMPARATORS, 'logistic_stack', 'previous_frozen', 'all_rows_selected')
SEED = 251126


def load_inputs():
    source = completed.OUT
    commit = read(source/'score_commit.json')
    verify(commit['artifacts']); verify(commit['target_checkpoints'])
    verify(read(source/'protocol.json')['pins'])
    old, pins = data.load()
    original = old['is_gap_direct']
    gaps = dict(zip(old['band_gap']['ids'], old['band_gap']['y']))
    if any(mid not in gaps for mid in original['ids']): raise ValueError('Training band-gap eligibility is missing.')
    original = {**original, 'positive_gap': np.array([gaps.get(mid, 0) > 0 for mid in original['ids']])}
    path = completed.SOURCE/'inference/final.npz'
    packet = checked_npz(path, read(str(path)+'.json')['context'])
    pp = checked_npz(source/'predictions.npz', read(source/'prediction_lock.json')['context'])
    targets = checked_npz(source/'target_panels.npz', read(str(source/'target_panels.npz')+'.json')['context'])
    if packet['ids'].tolist() != pp['ids'].tolist() or targets['ids'].tolist() != pp['ids'].tolist():
        raise ValueError('Completed directness packets are not aligned.')
    keep = targets['is_gap_direct_eligible']
    x = completed.model_inputs(packet, 'is_gap_direct')
    fresh = {**{k: v[keep] for k, v in x.items()}, 'ids': pp['ids'][keep], 'groups': pp['groups'][keep],
             'y': targets['is_gap_direct'][keep], 'domain': np.full(int(keep.sum()), 'aflow'),
             'cohort': np.full(int(keep.sum()), 'aflow_completed'), 'positive_gap': np.ones(int(keep.sum()), bool)}
    if set(fresh['groups']) & set(original['groups']) or set(fresh['ids']) & set(original['ids']):
        raise ValueError('Unexpected old/new directness development overlap.')
    block = {k: np.concatenate((original[k], fresh[k])) for k in original}
    if not np.isin(block['y'], [0, 1]).all() or len(np.unique(block['ids'])) != len(block['ids']):
        raise ValueError('Invalid or duplicate classification rows.')
    study_indices = np.arange(len(original['y']), len(block['y']))
    files = [Path(__file__).resolve(), ROOT/'run_directness_task_alignment.ps1', Path(policy.__file__).resolve(),
             Path(scoring.__file__).resolve(), Path(data.__file__).resolve(), source/'score_commit.json',
             source/'evaluation.json', source/'prediction_lock.json', source/'predictions.npz', source/'target_panels.npz',
             path, Path(str(path)+'.json'), source/'protocol.json']
    pins.update({str(p): sha(p) for p in files})
    pins.update(read(source/'protocol.json')['pins'])
    pins.update(commit['target_checkpoints'])
    return block, study_indices, pp['is_gap_direct_predictions'][keep, list(completed.METHODS).index('selected')], pins


def fit_indices(block, pool, held, condition):
    """Every training source loses the held compositions, not just AFLOW."""
    mask = ~np.isin(block['groups'][pool], block['groups'][held])
    if condition == 'positive_gap': mask &= block['positive_gap'][pool]
    elif condition != 'all_rows': raise ValueError('Unknown training condition.')
    fit = pool[mask]
    if set(block['groups'][fit]) & set(block['groups'][held]): raise ValueError('Composition leakage.')
    return fit


def logits(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p)-np.log1p(-p)


@dataclass
class Models:
    risk: object
    stack: object

    def predict(self, x):
        policy.validate_inputs(x)
        forecasts, _ = self.risk.predict(x)
        return {**dict(zip(policy.EXPERTS, x['p'].T)), **forecasts,
                'equal_mean': x['p'].mean(axis=1), 'logistic_stack': self.stack.predict_proba(logits(x['p']))[:, 1]}


def train(block):
    if len(np.unique(block['y'])) != 2: raise ValueError('Training requires both directness classes.')
    risk = policy.train(block, 'is_gap_direct')
    target = block['domain'] == 'aflow'
    if np.unique(block['y'][target]).size != 2: raise ValueError('AFLOW training requires both classes.')
    # A train-selected expert should reflect the target source rather than its size in the pool.
    risk.best = max(range(6), key=lambda j: (roc_auc_score(block['y'][target], block['p'][target, j]), -j))
    stack = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=1000, random_state=SEED))
    stack.fit(logits(block['p']), block['y'], logisticregression__sample_weight=policy.training_weights(block)*len(block['y']))
    return Models(risk, stack)


def threshold_from_training(y, probability):
    false_positive, true_positive, thresholds = roc_curve(y, probability)
    valid = np.flatnonzero(np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1))
    if not len(valid): return .5
    j = max(valid, key=lambda i: (true_positive[i]-false_positive[i], -abs(thresholds[i]-.5)))
    return float(thresholds[j])


def choose(block, pool, assessment, condition):
    # Inner held rows are AFLOW only; all sources respect their composition boundary.
    scores = {k: np.full(len(assessment), np.nan) for k in (*BASELINES, *policy.DYNAMIC)}
    receipts = []
    for fit_local, held_local in GroupKFold(3).split(assessment, groups=block['groups'][assessment]):
        held = assessment[held_local]; fit = fit_indices(block, pool, held, condition)
        if not set(assessment[fit_local]) <= set(fit): raise ValueError('Inner training population changed.')
        model = train(policy.take(block, fit))
        forecasts = model.predict(policy.inputs(policy.take(block, held)))
        for name in scores: scores[name][held_local] = forecasts[name]
        receipts.append({'fit_rows': len(fit), 'held_rows': len(held), 'composition_overlap': 0})
    if any(not np.isfinite(p).all() for p in scores.values()): raise ValueError('Incomplete inner forecasts.')
    y = block['y'][assessment]
    utilities = {k: float(roc_auc_score(y, p)) for k, p in scores.items()}
    baseline = max(BASELINES, key=lambda k: utilities[k])
    nominated = max(policy.DYNAMIC, key=lambda k: utilities[k])
    selected = nominated if utilities[nominated] > utilities[baseline]+1e-4 else baseline
    return {'selected': selected, 'dynamic_enabled': selected in policy.DYNAMIC, 'nominated_dynamic': nominated,
            'inner_auc': utilities, 'threshold': threshold_from_training(y, scores[selected]), 'inner_folds': receipts}


def run_fold(block, assessment, condition, fit_local, held_local, context, fold):
    destination = OUT/'folds'/condition/str(fold); lock_path = destination/'prediction_lock.json'
    if lock_path.exists():
        lock = read(lock_path); verify(lock['artifacts'])
        if lock['context'] != context: raise ValueError('Fold context changed.')
        z = checked_npz(destination/'predictions.npz', context)
        if z['held_local'].tolist() != held_local.tolist(): raise ValueError('Held fold membership changed.')
        return z, read(destination/'selection.json')
    held = assessment[held_local]
    pool = fit_indices(block, np.arange(len(block['y'])), held, condition)
    selection = choose(block, pool, assessment[fit_local], condition)
    model = train(policy.take(block, pool))
    forecasts = model.predict(policy.inputs(policy.take(block, held)))
    forecasts['selected'] = forecasts[selection['selected']]
    path = destination/'predictions.npz'
    commit_npz(path, context, held_local=held_local, fit_indices=pool, held_indices=held,
               predictions=np.column_stack([forecasts[k] for k in METHODS]),
               decisions=forecasts['selected'] >= selection['threshold'])
    save(destination/'selection.json', selection)
    joblib.dump({'risk': model.risk, 'stack': model.stack}, destination/'model.joblib', compress=3)
    files = [path, Path(str(path)+'.json'), destination/'selection.json', destination/'model.joblib']
    save(lock_path, {'context': context, 'artifacts': {str(p): sha(p) for p in files}})
    return checked_npz(path, context), selection


def report(evaluation):
    r = evaluation['positive_gap_comparison']
    lines = ['# Direct/indirect: görevle uyumlu geliştirme karşılaştırması', '',
             'Aynı AFLOW bileşim katları ve aynı seçim algoritması; eğitimde sıfır band aralıklı kayıtların tutulması veya çıkarılması karşılaştırılır.',
             'Bu kohort geliştirme verisidir. Önceki dış değerlendirme değiştirilmez.', '',
             '| Yöntem | ROC-AUC | Brier |', '|---|---:|---:|']
    for name, m in r['metrics'].items(): lines.append(f"| {name} | {m['ROC_AUC']:.6f} | {m['Brier']:.6f} |")
    lines += ['', '| Karşılaştırma | AUC kazancı | %95 GA | Holm p |', '|---|---:|---|---:|']
    for name, q in r['comparisons'].items():
        lo, hi = q['ci95']
        lines.append(f"| {name} | {q['primary_gain']:.6f} | [{lo:.6f}, {hi:.6f}] | {q['holm_adjusted_p']:.6f} |")
    lines += ['', f"Dinamik seçim etkin dış kat: {evaluation['dynamic_enabled_folds']}/5.",
              f"İç katlardan seçilen eşiklerle dengeli doğruluk: {evaluation['threshold_metrics']['BalancedAccuracy']:.6f}; F1: {evaluation['threshold_metrics']['F1']:.6f}.",
              'AUC kazancı sıralama, eşik ölçütleri sınıf kararı içindir. Eşikler dış değerlendirme etiketlerinden seçilmez.',
              'Gelecek değerlendirme adayı candidate.joblib dosyasında sabittir; bu geliştirme sonucu yeni dış doğrulama yerine geçmez.', '']
    path = OUT/'report.md'; path.write_text('\n'.join(lines), encoding='utf-8'); return path


def develop():
    block, assessment, previous, pins = load_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    state = {'data_role': 'Development; includes the 608 previously evaluated AFLOW directness rows.',
             'source_alignment': 'Same nested AFLOW composition folds; only nonpositive-gap training eligibility changes between conditions.',
             'inner_objective': 'AFLOW ROC-AUC, with strong expert/static/logistic baselines and training-only threshold.',
             'conditions': list(CONDITIONS), 'methods': list(METHODS), 'comparators': list(COMPARATORS),
             'assessment_rows': len(assessment), 'outer_folds': 5, 'inner_folds': 3,
             'bootstrap_draws': 10000, 'permutations': 10000, 'seed': SEED,
             'environment': completed.band.version_snapshot(), 'pins': pins}
    path = OUT/'protocol.json'
    if path.exists():
        if read(path) != state: raise ValueError('Development registration changed; previous run retained.')
    else: save(path, state)
    context = key(state); commit_path = OUT/'score_commit.json'
    if commit_path.exists():
        verify(read(commit_path)['artifacts']); print('[complete]', OUT/'report.md', flush=True); return
    result = {c: np.full((len(assessment), len(METHODS)), np.nan) for c in CONDITIONS}
    decisions = np.zeros(len(assessment), bool); selections = []; locks = []
    for fold, (fit, held) in enumerate(GroupKFold(5).split(assessment, groups=block['groups'][assessment])):
        for condition in CONDITIONS:
            print('[train]', condition, 'fold', fold, 'held', len(held), flush=True)
            z, selection = run_fold(block, assessment, condition, fit, held, context, fold)
            result[condition][held] = z['predictions']
            locks.append(OUT/'folds'/condition/str(fold)/'prediction_lock.json')
            if condition == 'positive_gap': decisions[held] = z['decisions']; selections.append(selection)
    if any(not np.isfinite(p).all() for p in result.values()): raise ValueError('Incomplete development predictions.')
    # Future candidate recipe is chosen by inner AFLOW folds, never by outer outcomes.
    candidate = OUT/'candidate.joblib'; receipt = OUT/'candidate.json'
    if receipt.exists(): verify(read(receipt)['artifacts'])
    else:
        pool = np.flatnonzero(block['positive_gap'])
        selection = choose(block, pool, assessment, 'positive_gap')
        model = train(policy.take(block, pool))
        joblib.dump({'models': {'risk': model.risk, 'stack': model.stack}, 'selection': selection, 'protocol_sha256': sha(path),
                     'expert_order': list(policy.EXPERTS), 'validation_status': 'development candidate'}, candidate, compress=3)
        save(receipt, {'artifacts': {str(candidate): sha(candidate)}, 'selection': selection, 'fit_rows': len(pool)})
    predictions = OUT/'oof_predictions.npz'
    commit_npz(predictions, context, ids=block['ids'][assessment], groups=block['groups'][assessment],
               all_rows=result['all_rows'], positive_gap=result['positive_gap'], decisions=decisions, labels=block['y'][assessment])
    y = block['y'][assessment]
    forecasts = dict(zip(METHODS, result['positive_gap'].T))
    forecasts.update(previous_frozen=previous, all_rows_selected=result['all_rows'][:, METHODS.index('selected')])
    print('[score] Matched composition-disjoint development predictions.', flush=True)
    with patch.object(scoring, 'COMPARATORS', COMPARATORS):
        comparison = scoring.paired(y, forecasts, block['groups'][assessment], 'is_gap_direct',
                                     draws=state['bootstrap_draws'], permutations=state['permutations'], seed=SEED)
    comparison['uncertainty_scope'] = 'Development; conditional on frozen OOF forecasts; correction within the twelve listed contrasts.'
    evaluation = {'status': 'completed_development', 'protocol_sha256': sha(path), 'positive_gap_comparison': comparison,
                  'dynamic_enabled_folds': sum(s['dynamic_enabled'] for s in selections), 'fold_selections': selections,
                  'threshold_metrics': {'BalancedAccuracy': float(balanced_accuracy_score(y, decisions)),
                                        'F1': float(f1_score(y, decisions, zero_division=0))}}
    verify(pins); save(OUT/'evaluation.json', evaluation); report_path = report(evaluation)
    files = [OUT/'evaluation.json', report_path, path, predictions, Path(str(predictions)+'.json'), candidate, receipt, *locks]
    files += [Path(p) for lock in locks for p in read(lock)['artifacts']]
    save(commit_path, {'artifacts': {str(p): sha(p) for p in files}})
    print('[complete]', report_path, flush=True)


def check():
    b, assessment, _, _ = load_inputs()
    print('[data]', len(assessment), 'AFLOW development rows; no new inference or downloads.', flush=True)
    for source in np.unique(b['domain']):
        m = b['domain'] == source
        print('[population]', source, 'all', int(m.sum()), 'positive-gap', int((m & b['positive_gap']).sum()), flush=True)
    held = [h for _, h in GroupKFold(5).split(assessment, groups=b['groups'][assessment])]
    if sorted(np.concatenate(held).tolist()) != list(range(len(assessment))): raise ValueError('Incomplete outer partition.')
    print('[ready] Five matched outer folds, three inner AFLOW folds, two training conditions.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=('check', 'develop', 'status'))
    phase = p.parse_args().phase
    if phase == 'check': check(); return
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        if phase == 'develop': develop()
        else:
            state = read(OUT/'protocol.json'); verify(state['pins'])
            commit = read(OUT/'score_commit.json'); verify(commit['artifacts']); print('[verified]', OUT/'report.md')


if __name__ == '__main__': main()
