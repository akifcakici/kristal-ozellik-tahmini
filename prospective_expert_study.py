"""Freeze, predict and score the sealed band-gap cohort, in strict order.

The previously registered common expert-packet generator is reused unchanged.
No target request occurs until BOTH original and new prediction locks exist.
"""
from pathlib import Path
from collections import Counter
import argparse
import json

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from competence_selection import policy as local, scoring
from competence_selection.experiment import OUT as DEVELOPMENT, METHODS
from expert_selection import data, policy as shared
import evaluate_router_prospective as original
from v9_pure_equal_router.common import ROOT, read, save, sha, key, verify, checked_npz, commit_npz

OUT = ROOT/'results/real_research/prospective_expert_comparison'
BLIND = original.OUT
PREVIOUS_MODELS = ROOT/'results/real_research/expert_selection_models'


def require_sealed():
    if any((BLIND/p).exists() for p in ('final_labels_opened.json', 'evaluation.json', 'sealed_targets')):
        raise ValueError('Cannot register/predict a new candidate after prospective target access.')


def register():
    require_sealed()
    if (OUT/'model_lock.json').exists():
        verify_registration()
        print('[registered] Frozen prospective comparison already exists.', flush=True)
        return
    dev = read(DEVELOPMENT/'protocol.json')
    verify(dev['pins']); verify(read(DEVELOPMENT/'score_commit.json')['artifacts'])
    previous = read(PREVIOUS_MODELS/'model_lock.json')
    verify(previous['artifacts']); verify(read(PREVIOUS_MODELS/'protocol.json')['pins'])
    plan = read(BLIND/'cohorts_blind.json')
    rows = plan['cohorts']['final']
    if plan['cohorts_key'] != key(plan['cohorts']) or len(rows) != 400:
        raise ValueError('Blind cohort lock mismatch.')
    status = read(BLIND/'input_screen_status.json')
    if status['completed'] is not True or status['target_access'] is not False:
        raise ValueError('Input screen is incomplete or target access was reported.')
    datasets, pins = data.load()
    b = datasets['band_gap']
    if set(b['groups']) & {r['source_group'] for r in rows} or set(b['ids']) & {r['mid'] for r in rows}:
        raise ValueError('Prospective cohort overlaps development identities/compositions.')
    print('[freeze] Source-guarded band-gap candidate; no target access.', flush=True)
    selected, selection = local.choose(b, 'band_gap')
    model = local.train(b, 'band_gap')
    artifact = PREVIOUS_MODELS/'band_gap.joblib'
    prior = joblib.load(artifact)
    # Learn a constant-weight ablation from development inputs only.
    _, diagnostics = model.predict(shared.inputs(b))
    constant = diagnostics[selected]['weights'].mean(axis=0) if selected in diagnostics else model.weights[selected]
    files = [Path(__file__).resolve(), DEVELOPMENT/'score_commit.json', PREVIOUS_MODELS/'model_lock.json',
             artifact, BLIND/'cohorts_blind.json', BLIND/'protocol.json', BLIND/'registration_status.json',
             BLIND/'input_screen_status.json', Path(original.__file__).resolve()]
    files += list(Path(local.__file__).parent.glob('*.py'))
    protocol = {'evaluation_design': 'prospective frozen-cohort evaluation; all models and outputs locked before target opening',
                'target': 'band_gap', 'primary': 'selected',
                'primary_method': selected, 'previous_dynamic_method': prior['selected'],
                'selection': selection, 'development_rows': len(b['y']),
                'comparators': list(scoring.COMPARATORS),
                'primary_question': 'Does the source-guarded selected system beat every fixed expert, strong static mixtures and the previous frozen dynamic candidate?',
                'success_rule': 'All eleven one-sided Bonferroni .05/11 cluster-bootstrap lower bounds positive and all Holm paired cluster-swap p values below .05.',
                'bootstrap_draws': 10000, 'paired_randomizations': 2048,
                'primary_population': 'All 400 inputs in the previously fixed balanced seen/unseen cohort; row-weighted MAE.',
                'strata': '200 train-formula-seen and 200 train-formula-unseen; descriptive separately.',
                'expert_arrays': 'Six raw common-mask expert predictions; no volume calibration head.',
                'secondary': ['Previous frozen dynamic candidate metrics', 'Constant development-average gate weights', 'Stratum metrics', 'Route/support coverage'],
                'secondary_superiority_claim': 'No extra confirmatory winner is selected after outcomes; secondary analyses descriptive.',
                'refit_after_target_access': False, 'cohorts_key': plan['cohorts_key'],
                'limitations': ['Half of the cohort has TRAIN-seen reduced formulas.',
                               'Novelty is relative to the screened references, not every possible external dataset.',
                               'AFLOW and training sources may differ in DFT conventions.',
                               'This study tests band gap only; it cannot confirm volume or directness results.'],
                'pins': {**dev['pins'], **pins, **{str(p.resolve()): sha(p) for p in files}}}
    registered = OUT/'protocol.json'
    if registered.exists() and read(registered) != protocol:
        raise ValueError('Partial prospective registration changed; preserved.')
    if not registered.exists():
        save(registered, protocol)
    path = OUT/'candidate.joblib'
    if path.exists():
        raise ValueError('Uncommitted candidate file already exists; inspect before recovery.')
    temporary = path.with_suffix('.tmp')
    joblib.dump({'model': model, 'selected': selected, 'constant_weights': constant,
                 'protocol_sha256': sha(registered)}, temporary, compress=3)
    temporary.replace(path)
    save(OUT/'model_lock.json', {'protocol_sha256': sha(registered),
                               'artifacts': {str(p): sha(p) for p in (registered, path)},
                               'prospective_targets_accessed': False})
    print('[registered] Primary candidate:', selected, '| previous:', prior['selected'], flush=True)


def verify_registration():
    lock = read(OUT/'model_lock.json')
    verify(lock['artifacts'])
    protocol = read(OUT/'protocol.json')
    if lock['protocol_sha256'] != sha(OUT/'protocol.json'):
        raise ValueError('Prospective model protocol changed.')
    verify(protocol['pins'])
    return protocol


def predict():
    require_sealed()
    protocol = verify_registration()
    lock_path = OUT/'final_prediction_lock.json'
    if lock_path.exists():
        verify(read(lock_path)['artifacts'])
        print('[predictions locked]', lock_path, flush=True)
        return
    with FileLock(str(BLIND/'run.lock'), timeout=0):
        plan, pins, stamp = original.context()
        original.predict(plan, pins, stamp)
    old_lock_path = BLIND/'final_prediction_lock.json'
    verify(read(old_lock_path)['artifacts'])
    packet_path = BLIND/'inference/final.npz'
    packet = checked_npz(packet_path, read(str(packet_path)+'.json')['context'])
    rows = plan['cohorts']['final']
    if packet['ids'].tolist() != [r['mid'] for r in rows]:
        raise ValueError('Common expert packet ID mismatch.')
    t = 'band_gap'
    x = {'p': packet[t+'_raw'], 'f': packet['features'], 'conf': packet[t+'_confidence'][:, 1:5, :],
         'support': packet[t+'_support'].reshape(len(rows), 4, 2), 'regimes': packet['regimes']}
    candidate = joblib.load(OUT/'candidate.joblib')
    if candidate['protocol_sha256'] != sha(OUT/'protocol.json'):
        raise ValueError('Candidate protocol mismatch.')
    pred, diagnostics = candidate['model'].predict(x)
    previous = joblib.load(PREVIOUS_MODELS/'band_gap.joblib')
    old_pred, _ = previous['model'].predict(x)
    selected = candidate['selected']
    forecasts = {**dict(zip(shared.EXPERTS, x['p'].T)),
                 **{k: pred[k] for k in local.BASELINES}, 'equal_mean': x['p'].mean(axis=1),
                 'previous_selected': old_pred[previous['selected']], 'selected': pred[selected]}
    if selected in diagnostics:
        d = diagnostics[selected]
        weights, active, supported = d['weights'], d['active'], d['supported']
    else:
        weights = np.tile(candidate['model'].weights[selected], (len(rows), 1))
        active = supported = np.zeros(len(rows), bool)
    context = key([sha(OUT/'model_lock.json'), sha(old_lock_path)])
    path = OUT/'final_predictions.npz'
    commit_npz(path, context, ids=packet['ids'], groups=np.array([r['source_group'] for r in rows]),
               strata=np.array([r['stratum'] for r in rows]), predictions=np.column_stack([forecasts[k] for k in METHODS]),
               constant_gate=x['p']@candidate['constant_weights'], weights=weights, active=active, supported=supported)
    files = [path, Path(str(path)+'.json'), OUT/'candidate.joblib', OUT/'model_lock.json', OUT/'protocol.json',
             old_lock_path, packet_path, Path(str(packet_path)+'.json')]
    verify(protocol['pins'])
    save(lock_path, {'context': context, 'artifacts': {str(p): sha(p) for p in files},
                     'labels_opened': False, 'rows': len(rows), 'methods': list(METHODS),
                     'primary_method': selected, 'dynamic_rows': int(active.sum())})
    print('[predictions locked] All raw experts, static mixtures, two selectors and constant-gate control; no targets opened.', flush=True)


def score():
    protocol = verify_registration()
    lock_path = OUT/'final_prediction_lock.json'
    lock = read(lock_path); verify(lock['artifacts'])
    if lock['labels_opened'] is not False:
        raise ValueError('Invalid blind prediction lock.')
    result_path = OUT/'evaluation.json'
    commit_path = OUT/'score_commit.json'
    if commit_path.exists():
        verify(read(commit_path)['artifacts'])
        verify(read(commit_path)['target_checkpoints'])
        print('[complete]', result_path, flush=True)
        return
    marker = OUT/'pre_label_commit.json'
    access = {'prediction_lock_sha256': sha(lock_path),
              'original_prediction_lock_sha256': sha(BLIND/'final_prediction_lock.json'), 'refit_allowed': False}
    if marker.exists() and read(marker) != access:
        raise ValueError('Label-opening authorization context changed.')
    if not marker.exists():
        require_sealed()
        save(marker, access)
    # Reuse the original official target fetcher unchanged, with its own checkpoints.
    with FileLock(str(BLIND/'run.lock'), timeout=0):
        plan, _, stamp = original.context()
        original.score(plan, stamp)
    original_result = read(BLIND/'evaluation.json')
    verify(original_result['target_checkpoints'])
    p = checked_npz(OUT/'final_predictions.npz', lock['context'])
    rows = plan['cohorts']['final']
    if p['ids'].tolist() != [r['mid'] for r in rows]:
        raise ValueError('Prospective target alignment failure.')
    labels = []
    for r in rows:
        path = BLIND/'sealed_targets'/(r['mid'].split(':', 1)[1]+'.json')
        label = read(path)
        if label['content_sha256'] != key(label['band_gap']):
            raise ValueError('Target checkpoint integrity failure.')
        labels.append(label['band_gap'])
    y = np.array(labels)
    if len(y) != 400 or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError('Invalid final target population.')
    prediction = dict(zip(METHODS, p['predictions'].T))
    print('[score] Locked primary against eleven registered comparisons.', flush=True)
    result = scoring.score(y, prediction, p['groups'], 'band_gap')
    constant = __import__('expert_selection.scoring', fromlist=['metrics']).metrics(y, p['constant_gate'], 'band_gap')
    result['constant_gate_secondary_metrics'] = constant
    strata = {}
    for stratum in sorted(set(p['strata'])):
        m = p['strata'] == stratum
        strata[stratum] = {'rows': int(m.sum()), 'MAE': {k: float(np.mean(abs(y[m]-v[m]))) for k, v in prediction.items()}}
    evaluation = {'status': 'completed_prospective', 'evaluation_design': protocol['evaluation_design'],
                  **access, 'protocol_sha256': sha(OUT/'protocol.json'), 'primary_method': lock['primary_method'],
                  'result': result, 'strata_descriptive': strata, 'dynamic_rows': int(p['active'].sum()),
                  'supported_rows': int(p['supported'].sum()),
                  'best_expert_diagnostic_is_not_policy_selection': True,
                  'target_checkpoints': original_result['target_checkpoints'],
                  'primary_success': bool(result['descriptive_support_over_all']),
                  'limits': protocol['limitations']}
    verify(protocol['pins']); verify(lock['artifacts'])
    save(result_path, evaluation)
    files = [result_path, OUT/'protocol.json', lock_path, marker, BLIND/'evaluation.json', BLIND/'final_labels_opened.json']
    save(commit_path, {'prediction_lock_sha256': sha(lock_path), 'artifacts': {str(p): sha(p) for p in files},
                       'target_checkpoints': original_result['target_checkpoints']})
    print('[complete]', result_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'predict', 'score', 'status'))
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        if phase == 'register': register()
        elif phase == 'predict': predict()
        elif phase == 'score': score()
        else:
            if (OUT/'model_lock.json').exists():
                verify_registration()
            if (OUT/'final_prediction_lock.json').exists():
                verify(read(OUT/'final_prediction_lock.json')['artifacts'])
            if (OUT/'score_commit.json').exists():
                verify(read(OUT/'score_commit.json')['artifacts'])
                verify(read(OUT/'score_commit.json')['target_checkpoints'])
            print(json.dumps({'model_locked': (OUT/'model_lock.json').exists(),
                              'predictions_locked': (OUT/'final_prediction_lock.json').exists(),
                              'labels_opened': (BLIND/'final_labels_opened.json').exists(),
                              'evaluation_complete': (OUT/'score_commit.json').exists()}))


if __name__ == '__main__':
    main()
