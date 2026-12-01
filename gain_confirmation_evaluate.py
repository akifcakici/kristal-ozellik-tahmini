"""Predict -> checksum lock -> open official targets -> score the fresh cohort.

Model recipes and primary controls are read from the prior immutable registration.
This program is itself pinned before any expert packet is generated.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import importlib.metadata
import json
import math
import re
import sys

from filelock import FileLock
import joblib
import numpy as np
import requests
from threadpoolctl import threadpool_limits

import gain_confirmation_inputs as registration
import gain_calibration_research as gain
import gain_confirmation_statistics as statistics
from expert_selection import policy as shared
from safe_router_followup import aflow_inference as inference
from v9_pure_equal_router.common import read, save, sha, key, verify, checked_npz, commit_npz

OUT = registration.OUT
CONTROLS = registration.PRIMARY_CONTROLS
METHODS = (*CONTROLS, 'candidate', 'linear_dynamic_control', 'constant_gate_control')


def require_sealed():
    if any((OUT/p).exists() for p in ('final_labels_opened.json', 'sealed_targets', 'evaluation.json')):
        raise ValueError('Target access already occurred. Refusing new registration or predictions.')


def inputs_verified():
    protocol = registration.verify_registration()
    status = read(OUT/'input_screen_status.json')
    plan = read(OUT/'cohorts_blind.json'); rows = plan['cohorts']['final']
    screening = read(OUT/'input_screen_started.json')
    verify(screening['reference_sha256'])
    quotas = protocol['test_quota']
    if status['completed'] is not True or status['target_access'] is not False:
        raise ValueError('Blind input screening did not complete.')
    if plan['screening_sha256'] != sha(OUT/'input_screen_started.json') or plan['cohorts_key'] != key(plan['cohorts']):
        raise ValueError('Input lock changed.')
    if len(rows) != sum(quotas.values()) or dict(Counter(r['stratum'] for r in rows)) != quotas:
        raise ValueError('Registered quota mismatch; no rows may be substituted.')
    if len({r['mid'] for r in rows}) != len(rows) or any(r['packet']['material_id'] != r['mid'] for r in rows):
        raise ValueError('Duplicate or misaligned input identities.')
    if len({r['packet']['masked_description'] for r in rows}) != len(rows):
        raise ValueError('Duplicate common masked input.')
    candidates = read(OUT/'candidate_plan.json')
    if {r['mid'] for r in rows} & (set(candidates['development_ids']) | set(candidates['legacy_ids'])):
        raise ValueError('Exposed input identity in the final cohort.')
    if {r['source_group'] for r in rows} & set(candidates['development_compositions']):
        raise ValueError('Development composition in the final cohort.')
    if protocol['primary_comparators'] != list(CONTROLS):
        raise ValueError('Primary comparison family changed.')
    return protocol, plan


def version_snapshot():
    result = {'python': sys.version.split()[0]}
    for name in ('numpy', 'scipy', 'scikit-learn', 'joblib', 'torch', 'transformers', 'onnxruntime', 'tokenizers'):
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = 'not installed'
    return result


def candidate_weights(model, inputs):
    x, _ = shared.features(inputs); n = len(inputs['p'])
    if not model.enabled:
        return np.tile(model.fallback_weights, (n, 1))
    gain_scores = model.learner.predict(x)
    anchor = np.asarray(model.anchor_weights)
    choices = np.array([(1-move)*anchor+move*np.eye(6)[arm] for move in gain.MOVES for arm in range(6)])
    weight = np.tile(model.mixing[:6]+model.mixing[6]*anchor, (n, 1))
    winner = gain_scores.argmax(axis=1)
    hard = np.where((gain_scores.max(axis=1) > 0)[:, None], choices[winner], anchor)
    weight += model.mixing[7]*hard
    for j, temperature in enumerate(gain.TEMPERATURES, 8):
        scores = np.column_stack((np.zeros(n), gain_scores))/max(model.scale*temperature, 1e-6)
        scores -= scores.max(axis=1, keepdims=True)
        probability = np.exp(scores); probability /= probability.sum(axis=1, keepdims=True)
        weight += model.mixing[j]*(probability@np.vstack((anchor, choices)))
    np.testing.assert_allclose(weight.sum(axis=1), 1., rtol=0, atol=1e-10)
    if np.any(weight < -1e-12): raise ValueError('Invalid candidate weights.')
    return weight


def bundle_verified():
    bundle = joblib.load(OUT/'frozen_models.joblib')
    if bundle['protocol_sha256'] != sha(OUT/'protocol.json') or bundle['expert_order'] != list(shared.EXPERTS):
        raise ValueError('Frozen model recipe/order mismatch.')
    return bundle


def prediction_state(create=False):
    inputs_verified()
    path = OUT/'prediction_protocol.json'
    if path.exists():
        state = read(path); verify(state['pins'])
        if state['environment'] != version_snapshot():
            raise ValueError('Runtime changed since prediction registration; checkpoints preserved.')
        return state
    if not create: raise ValueError('Prediction program has not been registered. Run predict first.')
    require_sealed()
    bundle = bundle_verified()
    development, _ = gain.load_development()
    constant = candidate_weights(bundle['candidate'], shared.inputs(development)).mean(axis=0)
    files = [Path(__file__).resolve(), Path(statistics.__file__).resolve(), OUT/'registration_status.json',
             OUT/'protocol.json', OUT/'cohorts_blind.json', OUT/'input_screen_started.json', OUT/'input_screen_status.json']
    files += list(Path(inference.hyde.__file__).parent.glob('*.py'))
    files.append(inference.v.ROOT/'textedge_router/official_llmprop.py')
    model_protocol = read(OUT/'protocol.json')
    state = {'pins': {**model_protocol['code_pins'], **inference.pins(),
                      **read(OUT/'registration_status.json')['artifacts'], **{str(p): sha(p) for p in files}},
             'environment': version_snapshot(), 'constant_development_gate_weights': constant.tolist(),
             'method_order': list(METHODS), 'primary_controls': list(CONTROLS),
             'bootstrap_draws': model_protocol['bootstrap_draws'], 'randomization_draws': model_protocol['randomization_draws'],
             'seed': 231126, 'primary_family_alpha': .05,
             'secondary_constant_gate_control': 'Mean candidate weights on already exposed development inputs; no new target access.',
             'target_fetch': 'Primary official archive, then official mirror on transport/unavailable-field failure; every identity and geometry reverified.',
             'refit_after_target_access': False}
    save(path, state)
    return state


def readiness():
    _, plan = inputs_verified(); require_sealed()
    expected = read(inference.v.V9/'protocol.json')['qwen_digest']
    try:
        response = requests.get(inference.hyde.URL+'/api/tags', timeout=(2, 3)); response.raise_for_status()
        models = response.json()['models']
        found = [m for m in models if m.get('name') == inference.hyde.MODEL or m.get('model') == inference.hyde.MODEL]
        if len(found) != 1 or found[0].get('digest') != expected:
            raise ValueError('Local model identity does not match the registered digest.')
    except requests.RequestException as exc:
        raise RuntimeError('Ollama is unreachable. Start Ollama (ollama serve in a separate window), then rerun check. No inference started.') from exc
    print('[ready]', len(plan['cohorts']['final']), 'locked inputs; registered local model available; targets sealed.', flush=True)


def predict():
    require_sealed()
    _, plan = inputs_verified(); state = prediction_state(create=True); context = key(state)
    lock_path = OUT/'final_prediction_lock.json'
    if lock_path.exists():
        lock = read(lock_path)
        if lock['context'] != context: raise ValueError('Prediction lock context changed.')
        verify(lock['artifacts']); print('[locked] Existing predictions verified; no inference repeated.', flush=True); return
    with patch.object(inference, 'OUT', OUT):
        inference.make_packet('final', plan, state['pins'])
        packet = inference.load_packet('final', state['pins'])
    rows = plan['cohorts']['final']; n = len(rows)
    if packet['ids'].tolist() != [r['mid'] for r in rows]: raise ValueError('Expert packet input alignment failure.')
    x = {'p': packet['band_gap_raw'], 'f': packet['features'], 'conf': packet['band_gap_confidence'][:, 1:5, :],
         'support': packet['band_gap_support'].reshape(n, 4, 2), 'regimes': packet['regimes']}
    bundle = bundle_verified(); model = bundle['candidate']
    forecasts = dict(zip(shared.EXPERTS, x['p'].T))
    for prefix, weights in (('pooled', bundle['pooled_static']), ('aflow', bundle['aflow_static'])):
        forecasts[prefix+'_row_static'] = x['p']@weights['row_static']
        forecasts[prefix+'_group_static'] = x['p']@weights['source_static']
    forecasts['equal_mean'] = x['p'].mean(axis=1)
    forecasts['candidate'] = model.predict(x)
    old, _ = bundle['linear_dynamic_control'].predict(x)
    forecasts['linear_dynamic_control'] = old['linear_soft']
    forecasts['constant_gate_control'] = x['p']@state['constant_development_gate_weights']
    weights = candidate_weights(model, x)
    np.testing.assert_allclose(np.sum(weights*x['p'], axis=1), forecasts['candidate'], rtol=0, atol=1e-9)
    matrix = np.column_stack([forecasts[k] for k in METHODS])
    if not np.isfinite(matrix).all(): raise ValueError('Nonfinite predictions; no target access permitted.')
    require_sealed(); path = OUT/'final_predictions.npz'
    commit_npz(path, context, ids=packet['ids'], groups=np.array([r['source_group'] for r in rows]),
               strata=np.array([r['stratum'] for r in rows]), predictions=matrix, weights=weights,
               fallback=x['p']@model.fallback_weights)
    files = [path, Path(str(path)+'.json'), OUT/'prediction_protocol.json', OUT/'frozen_models.joblib',
             OUT/'registration_status.json', OUT/'cohorts_blind.json', OUT/'inference/final.npz', OUT/'inference/final.npz.json']
    verify(state['pins'])
    save(lock_path, {'context': context, 'artifacts': {str(p): sha(p) for p in files},
                     'labels_opened': False, 'rows': n, 'methods': list(METHODS),
                     'candidate_enabled': bool(model.enabled),
                     'dynamic_basis_weight': float(model.mixing[7:].sum()) if model.enabled else 0.})
    print('[locked] All expert/static/dynamic/control predictions frozen. No new targets opened.', flush=True)


def official_request(relative, field):
    try:
        return registration.archive.request(relative, field), registration.archive.URL
    except registration.archive.ArchiveUnavailable:
        return registration.archive.request(relative, field, origin=registration.archive.MIRROR, retries=2), registration.archive.MIRROR


def open_targets(rows, marker):
    signature = sha(marker); values = []; checkpoints = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, row in enumerate(rows, 1):
            mid, entry = row['mid'], row['entry']; suffix = mid.split(':', 1)[1]
            if not re.fullmatch(r'[A-Za-z0-9_-]+', suffix): raise ValueError('Invalid target checkpoint filename.')
            path = OUT/'sealed_targets'/(suffix+'.json')
            context = key([signature, mid, entry, row['geometry_key']])
            if path.exists():
                z = read(path)
                if z['context'] != context or z['content_sha256'] != key(z['band_gap']):
                    raise ValueError('Target checkpoint context/content changed.')
                value = z['band_gap']
            else:
                trace = []
                def fetch(relative, field):
                    value, origin = official_request(relative, field)
                    trace.append({'field': field, 'origin': origin, 'content_sha256': key(value)})
                    return value
                if registration.archive.input_entry(entry, fetch) != mid:
                    raise ValueError('Official archive identity changed after input freeze.')
                geometry = registration.archive.input_geometry(entry, mid, pool, fetch)
                if key(geometry) != row['geometry_key']:
                    raise ValueError('Official geometry changed after input freeze; no row substitution allowed.')
                value = float(fetch(tuple(entry.split('/')), 'Egap'))
                if not math.isfinite(value) or value < 0: raise ValueError('Invalid official band gap; cohort not altered.')
                save(path, {'context': context, 'band_gap': value, 'content_sha256': key(value),
                            'official_requests': sorted(trace, key=lambda z: (z['field'], z['origin']))})
            if not math.isfinite(value) or value < 0: raise ValueError('Invalid target checkpoint value.')
            values.append(value); checkpoints[str(path)] = sha(path)
            if i == 1 or i % 20 == 0: print('[targets]', i, '/', len(rows), 'identity/geometry verified', flush=True)
    if set(checkpoints) != {str(p) for p in (OUT/'sealed_targets').glob('*.json')}:
        raise ValueError('Unexpected target files outside the frozen cohort.')
    return np.array(values), checkpoints


def report(evaluation):
    r = evaluation['result']; rows = ['# Yeni kör band aralığı doğrulaması', '',
        'Yalnız kilitlenmiş tahminlerden ve doğrulanmış resmî hedeflerden üretilmiştir.', '',
        f"N={r['rows']}; bileşim kümesi={r['composition_clusters']}. Birincil başarı koşulu: **{'sağlandı' if r['primary_success'] else 'sağlanmadı'}**.", '',
        '| Yöntem | MAE (eV) | RMSE | R² | MedAE |', '|---|---:|---:|---:|---:|']
    for name, m in r['metrics'].items():
        rows.append(f"| {name} | {m['MAE']:.6f} | {m['RMSE']:.6f} | {m['R2']:.6f} | {m['MedAE']:.6f} |")
    rows += ['', '| Birincil kontrol | MAE kazanımı [CI %95] | Düzeltilmiş alt sınır | Holm p |', '|---|---|---:|---:|']
    for name, q in r['primary_comparisons'].items():
        lo, hi = q['ci95']
        rows.append(f"| {name} | {q['mae_reduction']:.6f} [{lo:.6f}, {hi:.6f}] | {q['familywise_one_sided_lower_bound']:.6f} | {q['holm_adjusted_p']:.6f} |")
    rows += ['', 'Pozitif kazanç dondurulmuş aday lehinedir. Başarı koşulu bütün 11 kontrolü birlikte kapsar. '
             'Diğer dinamik aday ve sabit ortalama ağırlık kontrolü ikincildir; sonuçtan sonra kazanan seçilmez.', '',
             'Bu test yalnız band aralığını kapsar. Formül-görülmüş yarı tamamen yeni kimya değildir. Yapı yeniliği taranan referanslarla sınırlıdır. '
             'AFLOW ve eğitim kaynaklarının DFT protokolleri farklı olabilir. Bu kohort yeni mekanizma geliştirmede kullanılırsa yeniden kör test sayılamaz.', '']
    path = OUT/'report.md'; path.write_text('\n'.join(rows), encoding='utf-8'); return path


def score():
    protocol, plan = inputs_verified(); state = prediction_state(); lock_path = OUT/'final_prediction_lock.json'
    lock = read(lock_path); verify(lock['artifacts'])
    if lock['context'] != key(state) or lock['labels_opened'] is not False:
        raise ValueError('No valid pre-target prediction lock.')
    if lock['methods'] != list(METHODS) or lock['rows'] != len(plan['cohorts']['final']):
        raise ValueError('Frozen method order or population changed.')
    commit_path = OUT/'score_commit.json'
    if commit_path.exists():
        commit = read(commit_path); verify(commit['artifacts']); verify(commit['target_checkpoints'])
        print('[complete]', OUT/'report.md', flush=True); return
    predictions = checked_npz(OUT/'final_predictions.npz', lock['context'])
    rows = plan['cohorts']['final']
    if predictions['ids'].tolist() != [r['mid'] for r in rows] or predictions['predictions'].shape != (len(rows), len(METHODS)):
        raise ValueError('Prediction/target alignment failure.')
    if predictions['groups'].tolist() != [r['source_group'] for r in rows] or predictions['strata'].tolist() != [r['stratum'] for r in rows]:
        raise ValueError('Frozen composition/stratum alignment changed.')
    marker = OUT/'final_labels_opened.json'
    access = {'prediction_lock_sha256': sha(lock_path), 'prediction_protocol_sha256': sha(OUT/'prediction_protocol.json'),
              'refit_allowed': False, 'target': 'band_gap'}
    if marker.exists() and read(marker) != access: raise ValueError('Target access commitment changed.')
    if not marker.exists(): require_sealed(); save(marker, access)
    y, targets = open_targets(rows, marker)
    forecasts = dict(zip(METHODS, predictions['predictions'].T))
    print('[score] All registered rows; eleven frozen primary comparisons.', flush=True)
    result = statistics.evaluate(y, forecasts, predictions['groups'], CONTROLS,
                                draws=protocol['bootstrap_draws'], randomizations=protocol['randomization_draws'], seed=state['seed'])
    strata = {s: {'n': int((predictions['strata'] == s).sum()),
                  'MAE': {name: float(np.mean(abs(y[predictions['strata'] == s]-p[predictions['strata'] == s]))) for name, p in forecasts.items()}}
              for s in protocol['test_quota']}
    final = OUT/'evaluation.json'
    evaluation = {'status': 'completed_prospective', 'evaluation_design': protocol['evaluation_design'], **access,
                  'model_protocol_sha256': sha(OUT/'protocol.json'), 'result': result, 'strata_descriptive': strata,
                  'coverage': {'candidate_enabled': lock['candidate_enabled'], 'dynamic_basis_weight': lock['dynamic_basis_weight'],
                    'prediction_changes_from_fallback': int((abs(forecasts['candidate']-predictions['fallback']) > 1e-10).sum()),
                    'weight_columns_with_query_variation': int((np.ptp(predictions['weights'], axis=0) > 1e-10).sum())},
                  'target_checkpoints': targets, 'no_rows_dropped_or_replaced': True}
    verify(state['pins']); verify(lock['artifacts']); verify(targets)
    save(final, evaluation); report_path = report(evaluation)
    files = [final, report_path, marker, lock_path, OUT/'prediction_protocol.json', OUT/'protocol.json']
    save(commit_path, {'prediction_lock_sha256': sha(lock_path), 'artifacts': {str(p): sha(p) for p in files}, 'target_checkpoints': targets})
    print('[complete]', report_path, flush=True)


def status():
    _, plan = inputs_verified()
    if (OUT/'prediction_protocol.json').exists(): prediction_state()
    locked = (OUT/'final_prediction_lock.json').exists(); committed = (OUT/'score_commit.json').exists()
    if locked: verify(read(OUT/'final_prediction_lock.json')['artifacts'])
    if committed:
        c = read(OUT/'score_commit.json'); verify(c['artifacts']); verify(c['target_checkpoints'])
    print(json.dumps({'input_rows_verified': len(plan['cohorts']['final']), 'predictions_locked_verified': locked,
           'target_access_started': (OUT/'final_labels_opened.json').exists(), 'evaluation_commit_verified': committed}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('phase', choices=('check', 'predict', 'score', 'status'))
    phase = ap.parse_args().phase
    if phase == 'status': status(); return
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        {'check': readiness, 'predict': predict, 'score': score}[phase]()


if __name__ == '__main__':
    import os
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    try: main()
    except registration.archive.ArchiveUnavailable as exc:
        print('[transport paused; checkpoints retained]', exc, flush=True)
        raise SystemExit(75)
