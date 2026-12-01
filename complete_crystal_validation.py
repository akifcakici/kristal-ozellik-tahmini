"""Evaluate fixed volume/directness models using the already locked expert packet.

No training, LLM generation or embedding calls. Historical results are read-only.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import math
import re

import joblib
import numpy as np
from filelock import FileLock
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

import gain_confirmation_evaluate as band
from expert_selection import data, policy, scoring
from v9_pure_equal_router.common import ROOT, read, save, sha, key, verify, checked_npz, commit_npz

SOURCE = band.OUT
MODELS = ROOT/'results/real_research/expert_selection_models'
OUT = ROOT/'results/real_research/three_property_validation'
TARGETS = ('volume', 'is_gap_direct')
METHODS = (*scoring.COMPARATORS, 'selected')
DRAWS = 10000
PERMUTATIONS = 10000
MIN_CLASS = 20
SEED = 251126


def ensure_unopened():
    if any((OUT/p).exists() for p in ('labels_opened.json', 'sealed_targets', 'evaluation.json')):
        raise ValueError('Additional target access already started; prediction changes refused.')


@lru_cache(maxsize=1)
def source_verified():
    _, plan = band.inputs_verified()
    band.prediction_state()
    original = read(SOURCE/'score_commit.json')
    verify(original['artifacts']); verify(original['target_checkpoints'])
    prediction_lock = read(SOURCE/'final_prediction_lock.json')
    verify(prediction_lock['artifacts'])
    if original['prediction_lock_sha256'] != sha(SOURCE/'final_prediction_lock.json'):
        raise ValueError('Completed band-gap evaluation has a different prediction lock.')
    model_lock = read(MODELS/'model_lock.json')
    verify(model_lock['artifacts']); verify(read(MODELS/'protocol.json')['pins'])
    if model_lock['context'] != key(read(MODELS/'protocol.json')):
        raise ValueError('Frozen model protocol mismatch.')
    path = SOURCE/'inference/final.npz'
    if str(path) not in prediction_lock['artifacts']:
        raise ValueError('Expert packet was not in the original prediction lock.')
    packet = checked_npz(path, read(str(path)+'.json')['context'])
    rows = plan['cohorts']['final']
    if packet['ids'].tolist() != [r['mid'] for r in rows] or len(rows) != 1200:
        raise ValueError('Locked input/expert alignment changed.')
    for target in TARGETS:
        x = model_inputs(packet, target)
        policy.validate_inputs(x)
        if target == 'is_gap_direct' and np.any((x['p'] < 0) | (x['p'] > 1)):
            raise ValueError('Expert directness predictions must be probabilities.')
    return rows, packet


def model_inputs(packet, target):
    n = len(packet['ids'])
    return {'p': packet[target+'_raw'], 'f': packet['features'],
            'conf': packet[target+'_confidence'][:, 1:5, :],
            'support': packet[target+'_support'].reshape(n, 4, 2), 'regimes': packet['regimes']}


def overlap_audit(rows, development):
    result = {}
    for target in TARGETS:
        b = development[target]
        ids, groups = set(b['ids']), set(b['groups'])
        eligible = [r['mid'] not in ids and r['source_group'] not in groups for r in rows]
        result[target] = {'development_rows': len(b['ids']), 'development_eligible': eligible,
                          'excluded_development_ids': [r['mid'] for r, ok in zip(rows, eligible) if not ok]}
    return result


def protocol(create=False):
    path = OUT/'protocol.json'
    if path.exists():
        state = read(path); verify(state['pins'])
        if state['environment'] != band.version_snapshot():
            raise ValueError('Runtime changed after registration.')
        return state
    if not create:
        raise ValueError('Run predict to register the fixed evaluation.')
    ensure_unopened()
    rows, _ = source_verified()
    development, pins = data.load()
    audit = overlap_audit(rows, development)
    for target in TARGETS:
        if audit[target]['development_rows'] != read(MODELS/(target+'.json'))['fit_rows']:
            raise ValueError('Development overlap registry differs from model training rows.')
    files = [Path(__file__).resolve(), ROOT/'run_complete_crystal_validation.ps1',
             Path(scoring.__file__).resolve(), Path(data.__file__).resolve(), Path(band.__file__).resolve(),
             MODELS/'model_lock.json', MODELS/'protocol.json',
             SOURCE/'score_commit.json', SOURCE/'evaluation.json', SOURCE/'final_prediction_lock.json',
             SOURCE/'cohorts_blind.json', SOURCE/'prediction_protocol.json',
             SOURCE/'inference/final.npz', SOURCE/'inference/final.npz.json']
    for target in TARGETS:
        files += [MODELS/(target+'.joblib'), MODELS/(target+'.json')]
    state = {'evaluation_design': 'Fixed-model external evaluation; volume/directness are additional endpoints of the completed band-gap cohort.',
             'models': {t: read(MODELS/(t+'.json'))['selection']['selected'] for t in TARGETS},
             'refit_allowed': False, 'expert_order': list(policy.EXPERTS), 'methods': list(METHODS),
             'overlap_audit': audit, 'bootstrap_draws': DRAWS, 'permutations': PERMUTATIONS,
             'minimum_each_directness_class': MIN_CLASS, 'seed': SEED, 'classification_threshold': .5,
             'directness_population': 'Positive official Egap and explicit insulator-direct/insulator-indirect; missing/other types are counted separately.',
             'volume_population': 'All locked rows without volume-model development identity/composition overlap; no outcome-based removal.',
             'volume_definition': 'Official relaxed volume_cell in angstrom cubed; matched to locked input geometry.',
             'comparison_family': 'LLM-Prop across three targets: Holm correction; within-target nine controls retained.',
             'uncertainty': 'Composition-cluster resampling conditional on fixed models and predictions.',
             'environment': band.version_snapshot(),
             'pins': {**pins, **read(MODELS/'protocol.json')['pins'],
                      **read(MODELS/'model_lock.json')['artifacts'],
                      **read(SOURCE/'prediction_protocol.json')['pins'],
                      **read(SOURCE/'score_commit.json')['target_checkpoints'],
                      **{str(p): sha(p) for p in files}}}
    save(path, state)
    return state


def check():
    rows, _ = source_verified()
    development, _ = data.load()
    audit = overlap_audit(rows, development)
    print('[ready] Cached expert predictions; no training, generation or target requests.', flush=True)
    for target in TARGETS:
        print('[population]', target, sum(audit[target]['development_eligible']), '/', len(rows),
              'development-disjoint inputs', flush=True)


def forecast(model_bundle, x):
    if model_bundle['expert_order'] != list(policy.EXPERTS):
        raise ValueError('Frozen expert order mismatch.')
    selected = model_bundle['selected']
    p, weights = model_bundle['model'].predict(x)
    forecasts = {**dict(zip(policy.EXPERTS, x['p'].T)), 'best_single': p['best_single'],
                 'learned_static': p['learned_static'], 'equal_mean': x['p'].mean(axis=1), 'selected': p[selected]}
    if selected in weights:
        w = weights[selected]
    elif selected == 'best_single':
        w = np.tile(np.eye(6)[model_bundle['model'].best], (len(x['p']), 1))
    elif selected == 'learned_static':
        w = np.tile(model_bundle['model'].static, (len(x['p']), 1))
    else:
        raise ValueError('Unknown frozen model choice.')
    if not np.isfinite(w).all() or np.any(w < -1e-12): raise ValueError('Invalid expert weights.')
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-10, rtol=0)
    np.testing.assert_allclose((w*x['p']).sum(axis=1), forecasts['selected'], atol=1e-9, rtol=0)
    return np.column_stack([forecasts[k] for k in METHODS]), w


def locked_predictions():
    state = protocol(); lock = read(OUT/'prediction_lock.json')
    if lock['context'] != key(state) or lock['new_targets_opened'] is not False:
        raise ValueError('Invalid prediction commitment.')
    if lock['methods'] != list(METHODS): raise ValueError('Method order changed.')
    verify(lock['artifacts'])
    p = checked_npz(OUT/'predictions.npz', lock['context'])
    rows = read(SOURCE/'cohorts_blind.json')['cohorts']['final']
    if p['ids'].tolist() != [r['mid'] for r in rows] or p['groups'].tolist() != [r['source_group'] for r in rows]:
        raise ValueError('Prediction identity/composition alignment failed.')
    if p['strata'].tolist() != [r['stratum'] for r in rows]: raise ValueError('Strata changed.')
    for target in TARGETS:
        if p[target+'_predictions'].shape != (len(rows), len(METHODS)):
            raise ValueError('Incomplete predictions.')
        if p[target+'_development_eligible'].tolist() != state['overlap_audit'][target]['development_eligible']:
            raise ValueError('Development exclusion mask changed.')
    return state, rows, p


def predict():
    if (OUT/'prediction_lock.json').exists():
        locked_predictions(); print('[locked] Cached final predictions verified.', flush=True); return
    ensure_unopened()
    rows, packet = source_verified(); state = protocol(create=True)
    arrays = {'ids': packet['ids'], 'groups': np.array([r['source_group'] for r in rows]),
              'strata': np.array([r['stratum'] for r in rows])}
    for target in TARGETS:
        bundle = joblib.load(MODELS/(target+'.joblib'))
        if bundle['selected'] != state['models'][target] or bundle['target'] != target:
            raise ValueError('Frozen selection changed.')
        matrix, weights = forecast(bundle, model_inputs(packet, target))
        if not np.isfinite(matrix).all(): raise ValueError('Nonfinite model predictions.')
        arrays[target+'_predictions'] = matrix; arrays[target+'_weights'] = weights
        arrays[target+'_development_eligible'] = np.array(state['overlap_audit'][target]['development_eligible'], bool)
    ensure_unopened()
    path = OUT/'predictions.npz'; commit_npz(path, key(state), **arrays)
    verify(state['pins'])
    save(OUT/'prediction_lock.json', {'context': key(state), 'new_targets_opened': False,
         'rows': len(rows), 'methods': list(METHODS),
         'artifacts': {str(p): sha(p) for p in (path, Path(str(path)+'.json'), OUT/'protocol.json')}})
    print('[locked] Volume/directness final predictions saved; no new targets opened.', flush=True)


def directness_label(gap, gap_type):
    if gap <= 0: return None, 'nonpositive_gap'
    if gap_type is None: return None, 'missing_gap_type'
    if not isinstance(gap_type, str): raise ValueError('Unexpected official gap type.')
    normalized = gap_type.strip().lower().replace('_', '-')
    value = {'insulator-direct': 1, 'insulator-indirect': 0}.get(normalized)
    return (value, 'eligible') if value is not None else (None, 'other_gap_type')


def target_checkpoint(row, marker, pool):
    mid = row['mid']; suffix = mid.split(':', 1)[1]
    if not re.fullmatch(r'[A-Za-z0-9_-]+', suffix): raise ValueError('Unsafe target filename.')
    original = SOURCE/'sealed_targets'/(suffix+'.json')
    context = key([sha(marker), mid, row['entry'], row['geometry_key'], sha(original)])
    path = OUT/'sealed_targets'/(suffix+'.json')
    if path.exists():
        z = read(path)
        if z['context'] != context or z['target_key'] != key(z['targets']):
            raise ValueError('Target checkpoint changed.')
        return z['targets'], path
    trace = []
    def fetch(relative, field):
        value, origin = band.official_request(relative, field)
        trace.append({'field': field, 'origin': origin, 'content_sha256': key(value)})
        return value
    archive = band.registration.archive; entry = row['entry']; bits = tuple(entry.split('/'))
    if archive.input_entry(entry, fetch) != mid: raise ValueError('Official archive identity changed.')
    geometry = archive.input_geometry(entry, mid, pool, fetch)
    if key(geometry) != row['geometry_key']: raise ValueError('Official geometry changed.')
    fields = archive.available_fields(entry, fetch)
    if not {'Egap', 'volume_cell'} <= fields: raise ValueError('Required regression target unavailable; no row substitution.')
    gap = float(fetch(bits, 'Egap')); volume = float(fetch(bits, 'volume_cell'))
    if not math.isfinite(gap) or gap < 0 or not math.isfinite(volume) or volume <= 0:
        raise ValueError('Invalid official continuous target.')
    if not math.isclose(gap, read(original)['band_gap'], rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError('Official band gap changed since the completed study.')
    geometry_volume = float(archive.geometry.structure(geometry).volume)
    if not math.isclose(volume, geometry_volume, rel_tol=.002, abs_tol=.02):
        raise ValueError('Official volume_cell and frozen input cell use inconsistent geometry.')
    typ = fetch(bits, 'Egap_type') if 'Egap_type' in fields else None
    direct, reason = directness_label(gap, typ)
    targets = {'volume': volume, 'is_gap_direct': direct, 'directness_reason': reason, 'gap_type': typ}
    save(path, {'context': context, 'target_key': key(targets), 'targets': targets,
                'official_requests': sorted(trace, key=lambda r: (r['field'], r['origin']))})
    return targets, path


def open_targets(rows, marker):
    values, paths = [], {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, row in enumerate(rows, 1):
            target, path = target_checkpoint(row, marker, pool)
            values.append(target); paths[str(path)] = sha(path)
            if i == 1 or i % 20 == 0: print('[targets]', i, '/', len(rows), 'verified', flush=True)
    if set(paths) != {str(p) for p in (OUT/'sealed_targets').glob('*.json')}:
        raise ValueError('Unexpected target files outside the locked cohort.')
    return values, paths


def endpoint(target, y, keep, p, state):
    groups = p['groups'][keep]; y = y[keep]
    matrix = p[target+'_predictions'][keep]
    result = {'rows': len(y), 'composition_groups': len(np.unique(groups)),
              'development_overlap_excluded': len(state['overlap_audit'][target]['excluded_development_ids']),
              'included_ids_key': key(p['ids'][keep].tolist())}
    if target == 'is_gap_direct':
        result['class_counts'] = {'direct': int((y == 1).sum()), 'indirect': int((y == 0).sum())}
    if len(y) < 2 or result['composition_groups'] < 2 or (target == 'is_gap_direct' and min(result['class_counts'].values()) < state['minimum_each_directness_class']):
        return {**result, 'status': 'insufficient_population', 'evaluation': None}
    forecasts = dict(zip(METHODS, matrix.T))
    r = scoring.paired(y, forecasts, groups, target, draws=state['bootstrap_draws'],
                       permutations=state['permutations'], seed=state['seed'])
    if target == 'is_gap_direct':
        for name, probability in forecasts.items():
            decision = probability >= state['classification_threshold']
            r['metrics'][name].update({'Accuracy': float(accuracy_score(y, decision)),
                'BalancedAccuracy': float(balanced_accuracy_score(y, decision)),
                'F1': float(f1_score(y, decision, zero_division=0)),
                'ConfusionMatrix_true_rows_predicted_columns_0_indirect_1_direct': confusion_matrix(y, decision, labels=[0, 1]).tolist()})
    return {**result, 'status': 'scored', 'evaluation': r}


def combine_goals(band_result, endpoints):
    q = band_result['result']['primary_comparisons']['llmprop']
    goals = {'band_gap': {'rows': band_result['result']['rows'], 'metric': 'MAE',
              'llmprop': band_result['result']['metrics']['llmprop']['MAE'],
              'system': band_result['result']['metrics']['candidate']['MAE'],
              'gain': q['mae_reduction'], 'ci95': q['ci95'],
              'conservative_lower_bound': q['familywise_one_sided_lower_bound'],
              'raw_p': q['paired_cluster_swap_p_one_sided']}}
    for target, endpoint_result in endpoints.items():
        r = endpoint_result['evaluation']; metric = 'ROC_AUC' if target == 'is_gap_direct' else 'MAE'
        if r is None:
            goals[target] = {'rows': endpoint_result['rows'], 'metric': metric, 'llmprop': None,
                             'system': None, 'gain': None, 'ci95': None, 'conservative_lower_bound': None, 'raw_p': 1.}
        else:
            q = r['comparisons']['llmprop']
            goals[target] = {'rows': r['rows'], 'metric': metric, 'llmprop': r['metrics']['llmprop'][metric],
                'system': r['metrics']['selected'][metric], 'gain': q['primary_gain'], 'ci95': q['ci95'],
                'conservative_lower_bound': q['familywise_one_sided_lower_bound'], 'raw_p': q['paired_cluster_swap_p_one_sided']}
    previous = 0.
    for rank, name in enumerate(sorted(goals, key=lambda t: goals[t]['raw_p'])):
        g = goals[name]; previous = min(1., max(previous, (len(goals)-rank)*g['raw_p']))
        g['holm_across_three_targets_p'] = previous
        g['superiority_supported'] = bool(g['conservative_lower_bound'] is not None and g['conservative_lower_bound'] > 0 and previous < .05)
    return goals


def report(evaluation):
    goals = evaluation['goals_vs_llmprop']
    lines = ['# Üç kristal özelliği: LLM-Prop karşılaştırması', '',
             '| Hedef | N | Ölçüt | LLM-Prop | Sistem | Kazanç | %95 GA | Holm p (üç hedef) | Destek |',
             '|---|---:|---|---:|---:|---:|---|---:|---|']
    for target in ('volume', 'band_gap', 'is_gap_direct'):
        g = goals[target]
        if g['system'] is None:
            lines.append(f"| {target} | {g['rows']} | {g['metric']} | — | — | — | — | — | Yetersiz sınıf/örnek |")
            continue
        lo, hi = g['ci95']
        lines.append(f"| {target} | {g['rows']} | {g['metric']} | {g['llmprop']:.6f} | {g['system']:.6f} | {g['gain']:.6f} | [{lo:.6f}, {hi:.6f}] | {g['holm_across_three_targets_p']:.6f} | {'Evet' if g['superiority_supported'] else 'Hayır'} |")
    lines += ['', 'Hacim birimi Å³, band aralığı birimi eV. MAE düşük, ROC-AUC yüksek oldukça iyidir. Pozitif kazanç sistem lehinedir.', '',
              f"Üç hedefin tamamında LLM-Prop üstünlük koşulu: **{'sağlandı' if evaluation['all_three_goals_supported'] else 'sağlanmadı'}**."]
    for target, endpoint_result in evaluation['additional_endpoints'].items():
        lines += ['', f'## {target}', '', f"Eğitim bileşimi/kimliği nedeniyle dışlanan: {endpoint_result['development_overlap_excluded']}."]
        r = endpoint_result['evaluation']
        if r is None:
            lines += ['Sınıf/örnek sayısı güvenilir karşılaştırma için yetersiz.']; continue
        if target == 'is_gap_direct':
            counts = endpoint_result['class_counts']
            lines += [f"Direct: {counts['direct']}; indirect: {counts['indirect']}. Sınıf eşiği 0,5; metaller indirect sayılmaz.", '',
                      '| Yöntem | ROC-AUC | Brier | Accuracy | Balanced accuracy | F1 |', '|---|---:|---:|---:|---:|---:|']
            for name, m in r['metrics'].items():
                lines.append(f"| {name} | {m['ROC_AUC']:.6f} | {m['Brier']:.6f} | {m['Accuracy']:.6f} | {m['BalancedAccuracy']:.6f} | {m['F1']:.6f} |")
        else:
            lines += ['', '| Yöntem | MAE | RMSE | R² | MedAE |', '|---|---:|---:|---:|---:|']
            for name, m in r['metrics'].items():
                lines.append(f"| {name} | {m['MAE']:.6f} | {m['RMSE']:.6f} | {m['R2']:.6f} | {m['MedAE']:.6f} |")
        lines += ['', '| Kontrol | Kazanç | %95 GA | Düzeltilmiş alt sınır | Holm p (hedef içinde) |', '|---|---:|---|---:|---:|']
        for name, q in r['comparisons'].items():
            lo, hi = q['ci95']
            lines.append(f"| {name} | {q['primary_gain']:.6f} | [{lo:.6f}, {hi:.6f}] | {q['familywise_one_sided_lower_bound']:.6f} | {q['holm_adjusted_p']:.6f} |")
    lines += ['', 'Bütün tahminler hedef erişiminden önce kilitlenmiştir; modeller yeniden eğitilmemiştir. Band aralığı kayıtlı ana değerlendirmeden, hacim ve direct/indirect sabit modellerin ek değerlendirmesinden alınmıştır.',
              'Güven aralıkları sabit modellere koşullu bileşim-kümesi bootstrap sonuçlarıdır. Sonuçların kapsamı bu AFLOW kohortudur; hedeflere göre uygun örnek sayıları farklıdır.', '']
    path = OUT/'report.md'; path.write_text('\n'.join(lines), encoding='utf-8'); return path


def score():
    state, rows, p = locked_predictions()
    commit_path = OUT/'score_commit.json'
    if commit_path.exists():
        c = read(commit_path); verify(c['artifacts']); verify(c['target_checkpoints'])
        print('[complete]', OUT/'report.md', flush=True); return
    marker = OUT/'labels_opened.json'
    access = {'prediction_lock_sha256': sha(OUT/'prediction_lock.json'), 'protocol_sha256': sha(OUT/'protocol.json'),
              'targets': list(TARGETS), 'refit_allowed': False}
    if marker.exists():
        if read(marker) != access: raise ValueError('Target access commitment changed.')
    else:
        ensure_unopened(); save(marker, access)
    values, checkpoints = open_targets(rows, marker)
    volume = np.array([v['volume'] for v in values], float)
    direct = np.array([np.nan if v['is_gap_direct'] is None else v['is_gap_direct'] for v in values], float)
    volume_keep = p['volume_development_eligible']; direct_keep = p['is_gap_direct_development_eligible'] & np.isfinite(direct)
    panels = OUT/'target_panels.npz'
    commit_npz(panels, key(access), ids=p['ids'], volume=volume, is_gap_direct=direct,
               volume_eligible=volume_keep, is_gap_direct_eligible=direct_keep,
               directness_reason=np.array([v['directness_reason'] for v in values]))
    endpoints = {}
    for target, y, keep in (('volume', volume, volume_keep), ('is_gap_direct', direct, direct_keep)):
        print('[score]', target, int(keep.sum()), 'rows; composition-cluster comparisons.', flush=True)
        endpoints[target] = endpoint(target, y, keep, p, state)
    goals = combine_goals(read(SOURCE/'evaluation.json'), endpoints)
    evaluation = {'status': 'completed_fixed_model_external_evaluation', **access,
        'goals_vs_llmprop': goals, 'all_three_goals_supported': all(g['superiority_supported'] for g in goals.values()),
        'additional_endpoints': endpoints, 'locked_input_rows': len(rows), 'target_checkpoints': checkpoints,
        'directness_coverage': dict(Counter(v['directness_reason'] for v in values)),
        'no_rows_replaced': True, 'eligibility_rules': 'Development overlap masks fixed before target access; directness requires an explicit positive-gap label.'}
    verify(state['pins']); verify(read(OUT/'prediction_lock.json')['artifacts']); verify(checkpoints)
    save(OUT/'evaluation.json', evaluation); report_path = report(evaluation)
    files = [OUT/'evaluation.json', report_path, marker, OUT/'prediction_lock.json', OUT/'protocol.json', panels, Path(str(panels)+'.json')]
    save(commit_path, {'artifacts': {str(p): sha(p) for p in files}, 'target_checkpoints': checkpoints})
    print('[complete]', report_path, flush=True)


def status():
    locked = (OUT/'prediction_lock.json').exists(); committed = (OUT/'score_commit.json').exists()
    if locked: locked_predictions()
    if committed:
        c = read(OUT/'score_commit.json'); verify(c['artifacts']); verify(c['target_checkpoints'])
    print({'predictions_locked_verified': locked, 'evaluation_commit_verified': committed,
           'target_checkpoints': len(list((OUT/'sealed_targets').glob('*.json')))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'predict', 'score', 'status', 'all'))
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        if phase == 'all': check(); predict(); score()
        else: {'check': check, 'predict': predict, 'score': score, 'status': status}[phase]()


if __name__ == '__main__':
    import os
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    try: main()
    except band.registration.archive.ArchiveUnavailable as exc:
        print('[transport paused; checkpoints retained]', exc, flush=True)
        raise SystemExit(75)
