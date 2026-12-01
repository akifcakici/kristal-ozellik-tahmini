"""Freeze the three-property system and confirm directness on label-unseen AFLOW records.

Only the selected Graph arm and official directness checkpoint run on new inputs.
There are no Qwen, HyDE, embedding, training or adaptive model-selection calls.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import hashlib
import json
import math
import re
import sqlite3

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from filelock import FileLock
from pymatgen.io.cif import CifWriter
from threadpoolctl import threadpool_limits

import directness_ranking.experiment as ranking
import directness_task_alignment as alignment
import gain_confirmation_inputs as prior
import screen_router_prospective as legacy_screen
import aflow_rest_safe_router as archive
import router_transfer_benchmark as transfer
from expert_selection import data, policy
from jarvis_quota_selection import QuotaRegistry
from publication_integrity import composition_key
from safe_router_followup import aflow_inference as inference
from v9_pure_equal_router import baseline_refresh
from v9_pure_equal_router.inputs import Canonicalizer
from v9_pure_equal_router.common import ROOT, read, save, sha, key, verify, checked_npz, commit_npz
from .system import CrystalSystem, graph_predictions
from . import statistics

OUT = ROOT/'results/real_research/directness_confirmation'
COUNT = 1600
SEED = 'directness-fixed-graph-confirmation'
METHODS = ('llmprop', 'llmprop_calibrated', 'graph', 'system')


def unopened():
    if any((OUT/p).exists() for p in ('labels_opened.json', 'sealed_targets', 'evaluation.json')):
        raise ValueError('Targets already opened; new inputs/models/predictions are refused.')


def registered():
    receipt = read(OUT/'registration.json'); verify(receipt['artifacts'])
    state = read(OUT/'protocol.json'); verify(state['pins'])
    if state['environment'] != alignment.completed.band.version_snapshot(): raise ValueError('Registered runtime changed.')
    return state


def prepare():
    if (OUT/'registration.json').exists(): registered(); print('[frozen] Existing system verified.', flush=True); return
    unopened()
    previous = read(ranking.OUT/'score_commit.json'); verify(previous['artifacts'])
    verify(read(ranking.OUT/'protocol.json')['pins'])
    bundle = joblib.load(ranking.OUT/'candidate.joblib'); choice = bundle['selection']
    if choice['selected'] != 'graph': raise ValueError('Graph-only inference is valid only for the selected Graph candidate.')
    graph_calibration = bundle['calibrators']['graph']
    if graph_calibration.slope <= 0: raise ValueError('Graph calibration must preserve ranking strictly.')
    blocks, pins = data.load()
    source_plan = read(prior.OUT/'candidate_plan.json')
    ledger = prior.OUT/'input_checkpoints.sqlite3'; archive.require_standalone_archive(ledger)
    with legacy_screen.reference(ledger) as db:
        inspected = [(p, json.loads(s)) for p, s in db.execute('select entry,data from decisions order by rowid')]
    if [p for p, _ in inspected] != source_plan['ordered_paths'][:len(inspected)]: raise ValueError('Prior input ledger order changed.')
    # Quota-excluded records had only input metadata inspected, never predictions/targets.
    input_only = {p for p, r in inspected if r.get('reason') == 'stratum_full'}
    candidates = set(source_plan['ordered_paths'][len(inspected):]) | input_only
    ordered = sorted(candidates, key=lambda p: (key([SEED, p]), p))
    if len(ordered) < COUNT: raise ValueError('Insufficient label-unseen catalog candidates.')
    source_rows = read(prior.OUT/'cohorts_blind.json')['cohorts']['final']
    exposed_ids = set(source_plan['legacy_ids']) | set(source_plan['development_ids']) | {r['mid'] for r in source_rows}
    exposed_groups = set(source_plan['development_compositions']) | {r['source_group'] for r in source_rows}
    for b in blocks.values(): exposed_ids.update(b['ids']); exposed_groups.update(b['groups'])
    for _, row in inspected:
        if row.get('reason') != 'stratum_full' and row.get('mid'): exposed_ids.add(row['mid'])
    plan = {'ordered_paths': ordered, 'forbidden_ids': sorted(exposed_ids), 'forbidden_groups': sorted(exposed_groups),
            'prior_input_only_quota_exclusions': len(input_only), 'original_input_ledger_sha256': sha(ledger)}
    source = alignment.completed.OUT
    models = alignment.completed.MODELS
    verify(read(models/'model_lock.json')['artifacts'])
    verify(read(prior.OUT/'registration_status.json')['artifacts'])
    volume = joblib.load(models/'volume.joblib'); band = joblib.load(prior.OUT/'frozen_models.joblib')
    system = CrystalSystem(volume['model'], volume['selected'], band['candidate'], graph_calibration, choice['threshold'])
    target_packet = checked_npz(source/'target_panels.npz', read(str(source/'target_panels.npz')+'.json')['context'])
    old_predictions = checked_npz(source/'predictions.npz', read(source/'prediction_lock.json')['context'])
    keep = target_packet['is_gap_direct_eligible']; baseline = old_predictions['is_gap_direct_predictions'][keep, 0]
    baseline_calibration = bundle['calibrators']['llmprop']
    baseline_threshold = alignment.threshold_from_training(target_packet['is_gap_direct'][keep], baseline_calibration.predict(baseline))
    files = [*Path(__file__).parent.glob('*.py'), ROOT/'run_directness_confirmation.ps1',
             ranking.OUT/'candidate.joblib', ranking.OUT/'candidate.json', ranking.OUT/'score_commit.json',
             prior.OUT/'candidate_plan.json', prior.OUT/'cohorts_blind.json', ledger,
             models/'volume.joblib', models/'volume.json', models/'model_lock.json',
             prior.OUT/'frozen_models.joblib', source/'score_commit.json', source/'evaluation.json']
    pins.update(read(ranking.OUT/'protocol.json')['pins']); pins.update(previous['artifacts']); pins.update(inference.pins())
    pins.update({str(p.resolve()): sha(p) for p in files})
    state = {'sample_size_inputs': COUNT, 'sampling': 'Fixed input-only order; unstratified seen/unseen composition strata reported separately.',
             'label_history': 'New targets; candidates include previously input-only quota exclusions with no prior model predictions or target requests.',
             'directness_model': 'Frozen Graph expert plus monotone probability calibration; static fallback selected in development.',
             'volume_model': volume['selected'], 'band_gap_model': 'Frozen calibrated gain model',
             'primary': 'Directness ROC-AUC system minus official LLM-Prop; positive composition-bootstrap lower quantile at .05/3.',
             'bootstrap_draws': 10000, 'bootstrap_seed': 271126, 'minimum_each_class': 50,
             'eligibility': 'Positive official Egap and explicit insulator-direct or insulator-indirect; no replacement or outcome-dependent stopping.',
             'refit_allowed': False, 'methods': list(METHODS), 'pins': pins,
             'environment': alignment.completed.band.version_snapshot()}
    OUT.mkdir(parents=True, exist_ok=True); save(OUT/'protocol.json', state); save(OUT/'candidate_plan.json', plan)
    joblib.dump({'system': system, 'llmprop_calibration': baseline_calibration, 'llmprop_threshold': baseline_threshold,
                 'expert_order': list(policy.EXPERTS), 'protocol_sha256': sha(OUT/'protocol.json')}, OUT/'system.joblib', compress=3)
    files = [OUT/'protocol.json', OUT/'candidate_plan.json', OUT/'system.joblib']
    save(OUT/'registration.json', {'artifacts': {str(p): sha(p) for p in files}})
    print('[frozen] Three property heads; fixed', COUNT, 'input directness confirmation; no HyDE required.', flush=True)


def cohort():
    c = read(OUT/'cohorts_blind.json')
    if c['cohorts_key'] != key(c['cohorts']) or c['screening_sha256'] != sha(OUT/'input_screen_started.json'):
        raise ValueError('Input cohort commitment changed.')
    rows = c['cohorts']['final']; plan = read(OUT/'candidate_plan.json')
    if len(rows) != COUNT or len({r['mid'] for r in rows}) != COUNT: raise ValueError('Input count or identities changed.')
    forbidden_ids, forbidden_groups = set(plan['forbidden_ids']), set(plan['forbidden_groups'])
    if any(r['mid'] in forbidden_ids or r['source_group'] in forbidden_groups for r in rows):
        raise ValueError('Development overlap in the new cohort.')
    if len({r['masked_sha256'] for r in rows}) != COUNT or any(r['packet']['material_id'] != r['mid'] for r in rows):
        raise ValueError('Duplicate or misaligned masked inputs.')
    return rows


def screen(budget=0):
    registered()
    if (OUT/'cohorts_blind.json').exists(): cohort(); print('[inputs locked]', COUNT, flush=True); return
    unopened(); plan = read(OUT/'candidate_plan.json')
    refs = [*archive.geometry.REFERENCES, archive.PRIOR/'structure_audit.sqlite3',
            transfer.AFROOT/'structure_audit.sqlite3', prior.OUT/'structure_audit.sqlite3']
    for p in refs: archive.require_standalone_archive(p)
    mark = {'reference_sha256': {str(p): sha(p) for p in refs}, 'registration_sha256': sha(OUT/'registration.json'), 'target_access': False}
    marker = OUT/'input_screen_started.json'
    if marker.exists() and read(marker) != mark: raise ValueError('Screening references changed.')
    if not marker.exists(): save(marker, mark)
    old_masks, _, known = archive.geometry.old_inputs()
    old_masks.update(bytes.fromhex(r['masked_sha256']) for r in read(prior.OUT/'cohorts_blind.json')['cohorts']['final'])
    forbidden = set(plan['forbidden_groups']); exposed = set(plan['forbidden_ids']) | set(known)
    canonical = Canonicalizer(); ordered = plan['ordered_paths']
    with legacy_screen.reference(transfer.AUDIT) as db:
        train_groups = {r[0] for r in db.execute("select distinct comp from structures where owner='v6_train'")}
    with ExitStack() as stack:
        db = stack.enter_context(closing(sqlite3.connect(OUT/'input_checkpoints.sqlite3')))
        reg = stack.enter_context(closing(QuotaRegistry(OUT/'structure_audit.sqlite3')))
        references = [stack.enter_context(legacy_screen.reference(p)) for p in refs]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=5))
        stack.enter_context(patch.object(archive.geometry, 'OUT', OUT))
        db.execute('create table if not exists decisions (entry text primary key,data text not null)')
        saved = list(db.execute('select entry,data from decisions order by rowid'))
        if [p for p, _ in saved] != ordered[:len(saved)]: raise ValueError('Screened catalog order changed.')
        accepted = []
        for _, raw in saved:
            r = json.loads(raw)
            if r.get('mid'): exposed.add(r['mid'])
            if r.get('accepted'): accepted.append(r); old_masks.add(bytes.fromhex(r['masked_sha256']))
        loaded = set(); n = len(saved)
        def inspect(entry):
            mid = archive.input_entry(entry, archive.blind_request); fail = {'accepted': False, 'mid': mid}
            if mid in exposed: return {**fail, 'reason': 'exposed_identity'}
            formula = archive.blind_request(tuple(entry.split('/')), 'compound'); group = composition_key(formula)
            if group in forbidden: return {**fail, 'reason': 'development_composition'}
            fields = archive.available_fields(entry, archive.blind_request)
            if not {'Egap', 'Egap_type', *archive.GEOMETRY_FIELDS} <= fields:
                return {**fail, 'reason': 'required_fields_unavailable'}
            raw = archive.input_geometry(entry, mid, pool, archive.blind_request)
            if raw['compound'] != formula: raise ValueError('Input formula changed.')
            try:
                structure = archive.geometry.structure(raw); cif = str(CifWriter(structure))
                if group not in loaded:
                    for i, source in enumerate(references):
                        records = source.execute('select owner,mid,comp,desc_hash,cif_hash,cif,parsed,error from structures where comp=?', (group,))
                        reg.db.executemany('insert or ignore into structures values (?,?,?,?,?,?,?,?)', ((f'ref{i}:'+r[0], *r[1:]) for r in records))
                    reg.db.commit(); loaded.add(group)
                # An interrupted attempt may have committed a structure before its ledger row.
                reg.db.execute('delete from structures where owner=? and mid=?', ('prospective', mid)); reg.db.commit()
                probe = SimpleNamespace(material_id=mid, formula=formula, description=mid, cif_structure=cif)
                ok, reason, witness = reg.accept(probe)
                if not ok: return {**fail, 'reason': reason}
                description = archive.geometry.describe(structure); packet = canonical.packet(mid, description)
                query = SimpleNamespace(material_id=mid, formula=formula, description=description, cif_structure=cif)
                ok, reason, witness = reg.accept(query)
                if not ok: return {**fail, 'reason': reason}
            except archive.ArchiveUnavailable: raise
            except (ValueError, RuntimeError) as exc: return {**fail, 'reason': str(exc)}
            token = hashlib.sha256(packet['masked_description'].encode()).digest()
            if token in old_masks: return {**fail, 'reason': 'exact_masked_description'}
            reg.add_row(query, 'prospective'); old_masks.add(token)
            return {'accepted': True, 'mid': mid, 'entry': entry, 'packet': packet, 'source_group': group,
                    'stratum': 'train_formula_seen' if group in train_groups else 'train_formula_unseen',
                    'geometry_key': key(raw), 'masked_sha256': token.hex()}
        for entry in ordered[n:n+budget] if budget > 0 else ordered[n:]:
            if len(accepted) == COUNT: break
            try: r = inspect(entry)
            except archive.RecordUnavailable as exc: r = {'accepted': False, 'reason': 'confirmed_input_unavailable', 'field': exc.field}
            except archive.ArchiveUnavailable:
                save(OUT/'input_screen_status.json', {'checked': n, 'accepted': len(accepted), 'completed': False}); raise
            if r.get('mid'): exposed.add(r['mid'])
            if r['accepted']: accepted.append(r)
            reg.db.commit(); db.execute('insert into decisions values (?,?)', (entry, json.dumps(r, ensure_ascii=False))); db.commit(); n += 1
            if n % 50 == 0 or (r['accepted'] and len(accepted) % 20 == 0):
                print('[screen]', n, 'checked;', len(accepted), '/', COUNT, 'accepted', flush=True)
        done = len(accepted) == COUNT
        if done:
            verify(mark['reference_sha256']); c = {'cohorts': {'final': accepted}, 'screening_sha256': sha(marker)}
            c['cohorts_key'] = key(c['cohorts']); save(OUT/'cohorts_blind.json', c)
        save(OUT/'input_screen_status.json', {'checked': n, 'accepted': len(accepted), 'completed': done,
             'inventory_exhausted': n == len(ordered) and not done, 'target_access': False})
        if n == len(ordered) and not done: raise ValueError('Fixed input sample could not be completed; no outcome-based substitution.')


def predictions():
    state = registered(); rows = cohort(); lock = read(OUT/'prediction_lock.json'); verify(lock['artifacts'])
    if lock['context'] != key([sha(OUT/'registration.json'), sha(OUT/'cohorts_blind.json')]) or lock['targets_opened'] is not False:
        raise ValueError('Invalid pre-target prediction commitment.')
    p = checked_npz(OUT/'predictions.npz', lock['context'])
    if p['ids'].tolist() != [r['mid'] for r in rows] or p['groups'].tolist() != [r['source_group'] for r in rows]:
        raise ValueError('Prediction identity/composition alignment failed.')
    if p['strata'].tolist() != [r['stratum'] for r in rows]: raise ValueError('Prediction strata changed.')
    if p['probabilities'].shape != (COUNT, len(METHODS)) or not np.isfinite(p['probabilities']).all(): raise ValueError('Incomplete probability matrix.')
    return state, rows, p


def predict():
    if (OUT/'prediction_lock.json').exists(): predictions(); print('[predictions locked]', flush=True); return
    unopened(); registered(); rows = cohort(); packets = [r['packet'] for r in rows]
    context = key([sha(OUT/'registration.json'), sha(OUT/'cohorts_blind.json')]); bundle = joblib.load(OUT/'system.joblib')
    index = joblib.load(inference.MODEL, mmap_mode='r'); values = []
    for start in range(0, COUNT, 32):
        path = OUT/'inference/graph'/f'{start:06d}.json'; batch = packets[start:start+32]
        if path.exists():
            old = read(path)
            if old['context'] != context or old['ids'] != [r['material_id'] for r in batch] or old['value_key'] != key(old['values']):
                raise ValueError('Graph checkpoint changed.')
            result = old['values']
        else:
            result = graph_predictions(index, batch).tolist()
            save(path, {'context': context, 'ids': [r['material_id'] for r in batch], 'values': result, 'value_key': key(result)})
        values.extend(result)
    del index
    metadata = inference.checkpoints()['is_gap_direct']; inference_pins = {}
    with patch.object(baseline_refresh, 'OUT', OUT/'inference'):
        baseline = baseline_refresh.refresh('final', 'is_gap_direct', packets, metadata, metadata['checkpoint_sha256'], inference_pins)
    base = expit(np.array([baseline[r['mid']] for r in rows])); graph = np.array(values)
    probability, _ = bundle['system'].predict_direct(graph)
    matrix = np.column_stack((base, bundle['llmprop_calibration'].predict(base), graph, probability))
    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)): raise ValueError('Invalid directness probabilities.')
    unopened(); path = OUT/'predictions.npz'
    commit_npz(path, context, ids=np.array([r['mid'] for r in rows]), groups=np.array([r['source_group'] for r in rows]),
               strata=np.array([r['stratum'] for r in rows]), probabilities=matrix)
    files = [path, Path(str(path)+'.json'), OUT/'cohorts_blind.json', OUT/'input_screen_started.json',
             OUT/'input_screen_status.json', OUT/'input_checkpoints.sqlite3', OUT/'structure_audit.sqlite3']
    files += list((OUT/'inference/graph').glob('*.json'))
    state = registered()
    save(OUT/'prediction_lock.json', {'context': context, 'targets_opened': False,
         'artifacts': {**inference_pins, **{str(p): sha(p) for p in files}}})
    print('[locked] Graph, official LLM-Prop and system predictions; no targets opened.', flush=True)


def get_targets(rows, marker):
    values = []; checkpoints = {}; signature = sha(marker)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, r in enumerate(rows, 1):
            suffix = r['mid'].split(':', 1)[1]
            if not re.fullmatch(r'[A-Za-z0-9_-]+', suffix): raise ValueError('Unsafe target path.')
            path = OUT/'sealed_targets'/(suffix+'.json'); context = key([signature, r['mid'], r['entry'], r['geometry_key']])
            if path.exists():
                z = read(path)
                if z['context'] != context or z['target_key'] != key(z['targets']): raise ValueError('Target checkpoint changed.')
                target = z['targets']
            else:
                trace = []
                def fetch(relative, field):
                    value, origin = alignment.completed.band.official_request(relative, field)
                    trace.append({'field': field, 'origin': origin, 'content_sha256': key(value)}); return value
                if archive.input_entry(r['entry'], fetch) != r['mid']: raise ValueError('Official identity changed.')
                if key(archive.input_geometry(r['entry'], r['mid'], pool, fetch)) != r['geometry_key']: raise ValueError('Official geometry changed.')
                bits = tuple(r['entry'].split('/')); gap = float(fetch(bits, 'Egap')); typ = fetch(bits, 'Egap_type')
                if not math.isfinite(gap) or gap < 0: raise ValueError('Invalid official band gap.')
                direct, reason = alignment.completed.directness_label(gap, typ)
                target = {'is_gap_direct': direct, 'reason': reason, 'gap_type': typ}
                save(path, {'context': context, 'target_key': key(target), 'targets': target, 'official_requests': trace})
            values.append(target); checkpoints[str(path)] = sha(path)
            if i == 1 or i % 20 == 0: print('[targets]', i, '/', COUNT, 'verified', flush=True)
    if set(checkpoints) != {str(p) for p in (OUT/'sealed_targets').glob('*.json')}: raise ValueError('Unexpected target files.')
    return values, checkpoints


def write_report(evaluation):
    r = evaluation['directness']; goals = evaluation['previous_property_goals']
    lines = ['# Üç özellik: sabit sistem ve direct/indirect dış doğrulaması', '',
             '| Hedef | N | Ölçüt | LLM-Prop | Sistem | Durum |', '|---|---:|---|---:|---:|---|']
    for t in ('volume', 'band_gap'):
        g = goals[t]; lines.append(f"| {t} | {g['rows']} | {g['metric']} | {g['llmprop']:.6f} | {g['system']:.6f} | {'Destekleniyor' if g['superiority_supported'] else 'Desteklenmedi'} |")
    if r is not None:
        lines.append(f"| is_gap_direct | {r['rows']} | ROC-AUC | {r['metrics']['llmprop']['ROC_AUC']:.6f} | {r['metrics']['system']['ROC_AUC']:.6f} | {'Destekleniyor' if r['superiority_supported'] else 'Desteklenmedi'} |")
        lo, hi = r['ci95']
        lines += ['', f"Direct/indirect AUC kazanımı: {r['auc_gain_vs_llmprop']:.6f}; %95 GA [{lo:.6f}, {hi:.6f}]; üç hedef için düzeltilmiş tek yönlü alt sınır {r['three_property_adjusted_one_sided_lower_bound']:.6f}.", '',
                  '| Yöntem | ROC-AUC | Brier | Accuracy | Balanced accuracy | F1 |', '|---|---:|---:|---:|---:|---:|']
        for name, m in r['metrics'].items(): lines.append(f"| {name} | {m['ROC_AUC']:.6f} | {m['Brier']:.6f} | {m['Accuracy']:.6f} | {m['BalancedAccuracy']:.6f} | {m['F1']:.6f} |")
    else: lines += ['', 'Direct/indirect sınıf sayıları kayıtlı alt sınırı karşılamadı; üstünlük sonucu çıkarılmadı.']
    lines += ['', f"Üç hedefin LLM-Prop koşulu: **{'sağlandı' if evaluation['all_three_supported'] else 'henüz sağlanmadı'}**.",
              'Hacim ve band aralığı önceki kilitli değerlendirmelerden, direct/indirect yeni etiket körü kohorttan alınmıştır. Örnek sayıları farklıdır.',
              'Direct/indirect başlığı geliştirmede seçilen sabit Graph uzmanı ve kalibrasyonu kullanır; bu başlıkta dinamik katkı iddia edilmez.',
              'Doğrudanlık yalnız pozitif band aralığı ve açık tür etiketi bulunan kayıtları kapsar. Hacim Å³, band aralığı eV birimindedir.', '']
    path = OUT/'report.md'; path.write_text('\n'.join(lines), encoding='utf-8'); return path


def score():
    state, rows, p = predictions(); commit_path = OUT/'score_commit.json'
    if commit_path.exists():
        c = read(commit_path); verify(c['artifacts']); verify(c['target_checkpoints']); print('[complete]', OUT/'report.md', flush=True); return
    marker = OUT/'labels_opened.json'; access = {'prediction_lock_sha256': sha(OUT/'prediction_lock.json'), 'refit_allowed': False}
    if marker.exists() and read(marker) != access: raise ValueError('Label gate changed.')
    if not marker.exists(): unopened(); save(marker, access)
    targets, checkpoints = get_targets(rows, marker)
    y = np.array([np.nan if t['is_gap_direct'] is None else t['is_gap_direct'] for t in targets]); keep = np.isfinite(y)
    bundle = joblib.load(OUT/'system.joblib'); thresholds = dict(zip(METHODS, (.5, bundle['llmprop_threshold'], .5, bundle['system'].direct_threshold)))
    forecasts = dict(zip(METHODS, p['probabilities'][keep].T)); result = None
    if min(int((y == 0).sum()), int((y == 1).sum())) >= state['minimum_each_class']:
        result = statistics.compare(y[keep], forecasts, p['groups'][keep], thresholds,
                                    draws=state['bootstrap_draws'], seed=state['bootstrap_seed'])
        if abs(result['metrics']['system']['ROC_AUC']-result['metrics']['graph']['ROC_AUC']) > 1e-12:
            raise ValueError('Monotone Graph calibration unexpectedly changed ranking.')
    goals = read(alignment.completed.OUT/'evaluation.json')['goals_vs_llmprop']
    evaluation = {'status': 'completed_prospective_directness', **access, 'directness': result,
        'previous_property_goals': {k: goals[k] for k in ('volume', 'band_gap')},
        'all_three_supported': bool(result and result['superiority_supported'] and all(goals[k]['superiority_supported'] for k in ('volume', 'band_gap'))),
        'coverage': dict(Counter(t['reason'] for t in targets)), 'input_rows': COUNT,
        'strata_counts': dict(Counter(p['strata'].tolist())), 'target_checkpoints': checkpoints,
        'no_rows_replaced': True, 'protocol_sha256': sha(OUT/'protocol.json')}
    evaluation['strata_descriptive'] = {}
    for stratum in np.unique(p['strata']):
        m = keep & (p['strata'] == stratum)
        evaluation['strata_descriptive'][str(stratum)] = {'eligible': int(m.sum()), 'direct': int((y[m] == 1).sum()),
            'indirect': int((y[m] == 0).sum()), 'ROC_AUC': {name: float(roc_auc_score(y[m], probability[m]))
                if np.unique(y[m]).size == 2 else None for name, probability in zip(METHODS, p['probabilities'].T)}}
    verify(state['pins']); verify(read(OUT/'prediction_lock.json')['artifacts']); verify(checkpoints)
    save(OUT/'evaluation.json', evaluation); path = write_report(evaluation)
    files = [OUT/'evaluation.json', path, marker, OUT/'prediction_lock.json', OUT/'protocol.json', OUT/'registration.json']
    save(commit_path, {'artifacts': {str(p): sha(p) for p in files}, 'target_checkpoints': checkpoints})
    print('[complete]', path, flush=True)


def status():
    if (OUT/'registration.json').exists(): registered()
    if (OUT/'prediction_lock.json').exists(): predictions()
    if (OUT/'score_commit.json').exists():
        c = read(OUT/'score_commit.json'); verify(c['artifacts']); verify(c['target_checkpoints'])
    print({'registered': (OUT/'registration.json').exists(), 'inputs_locked': (OUT/'cohorts_blind.json').exists(),
           'predictions_locked': (OUT/'prediction_lock.json').exists(), 'completed': (OUT/'score_commit.json').exists()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'screen', 'predict', 'score', 'all', 'status'))
    parser.add_argument('--max-new-entries', type=int, default=0); args = parser.parse_args()
    if args.max_new_entries < 0 or (args.phase != 'screen' and args.max_new_entries): raise ValueError('Budget applies only to screen.')
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        if args.phase == 'all': prepare(); screen(); predict(); score()
        elif args.phase == 'screen': screen(args.max_new_entries)
        else: {'prepare': prepare, 'predict': predict, 'score': score, 'status': status}[args.phase]()


if __name__ == '__main__':
    try: main()
    except archive.ArchiveUnavailable as exc:
        print('[transport paused; same checkpoints retained]', exc, flush=True); raise SystemExit(75)
