"""Source-guarded local competence: immutable cache-only development experiment."""
from collections import Counter
from pathlib import Path
import importlib.metadata
import sys

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from expert_selection import data, policy as shared, scoring as score_helpers
from expert_selection.experiment import OUT as PREVIOUS, METHODS as PREVIOUS_METHODS, outer_splits
from . import policy, scoring
from v9_pure_equal_router.common import ROOT, read, save, sha, verify, key, commit_npz, checked_npz

OUT = ROOT/'results/real_research/source_guarded_competence'
METHODS = (*shared.EXPERTS, *policy.BASELINES, 'equal_mean', 'previous_selected', 'selected')


def protocol(pins):
    old = read(PREVIOUS/'protocol.json')
    verify(old['pins'])
    verify(read(PREVIOUS/'score_commit.json')['artifacts'])
    paths = [*Path(__file__).parent.glob('*.py'), Path(shared.__file__), Path(score_helpers.__file__),
             Path(data.__file__), PREVIOUS/'score_commit.json']
    locks = sorted(PREVIOUS.glob('folds/*/*/prediction_lock.json'))
    for p in locks:
        verify(read(p)['artifacts'])
    paths += locks
    return {'evaluation_design': 'retrospective development; source-guarded local competence after prior development outcomes',
            'research_question': 'Can local evidence, abstention and source-disjoint inner validation prevent harmful expert choices?',
            'input_contract': sorted(shared.INFERENCE_KEYS), 'expert_order': list(shared.EXPERTS),
            'expert_arrays': 'Same cached raw common-mask predictions as the previous experiment; no calibrated heads.',
            'outer_splits': 'Same five composition folds and complete-source holdouts as the previous locked experiment.',
            'inner_splits': 'Three grouped folds plus each available source held out; all matching compositions excluded from fitting.',
            'source_acceptance': {'minimum_valid_sources': 2, 'regression_relative_drop_tolerance': policy.SOURCE_RELATIVE_TOLERANCE,
                                  'AUC_drop_tolerance': policy.SOURCE_AUC_TOLERANCE,
                                  'reference': 'Best of all three train-fitted baselines on each INNER held source.'},
            'candidate_neighbors': list(policy.NEIGHBORS), 'candidate_moves': list(policy.MOVES),
            'heuristic_local_lower_bound_multiplier': policy.LOWER_BOUND_MULTIPLIER,
            'local_evidence': {'minimum_compositions': policy.MIN_COMPOSITIONS,
                               'minimum_effective_compositions': policy.MIN_EFFECTIVE_COMPOSITIONS,
                               'distance_quantile': policy.SUPPORT_QUANTILE,
                               'distance_calibration': 'TRAIN nearest different-composition neighbor; no target-dependent cutoff.'},
            'selection': 'Require grouped inner primary improvement and every supported source guard; otherwise best grouped-inner baseline.',
            'primary_metrics': {'volume': 'MAE', 'band_gap': 'MAE', 'is_gap_direct': 'ROC_AUC'},
            'bootstrap_draws': 10000, 'randomization_draws': 2048, 'comparisons_per_panel': len(scoring.COMPARATORS),
            'multiplicity': 'Holm tests and Bonferroni one-sided .05/11 bounds per panel; all retrospective descriptive.',
            'seed': shared.SEED, 'prospective_targets_accessed': False,
            'limitations': ['Local lower bounds are heuristics, not certified confidence coverage.',
                            'Source guard is an empirical training check, not a guarantee for new distributions.',
                            'Design was informed by exposed historical outcomes; only a future sealed test can confirm superiority.',
                            'Fixed historical expert models are not refitted inside folds; inference uses only masked-text-derived data.'],
            'environment': {'python': sys.version.split()[0], **{n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'scikit-learn', 'joblib')}},
            'pins': {**old['pins'], **pins, **{str(p.resolve()): sha(p) for p in paths}}}


def fold(b, target, name, fit, held, context):
    destination = OUT/'folds'/target/name
    lock_path = destination/'prediction_lock.json'
    if lock_path.exists():
        lock = read(lock_path)
        if lock['context'] != context:
            raise ValueError('Frozen fold context changed.')
        verify(lock['artifacts'])
        z = checked_npz(destination/'predictions.npz', context)
        if z['held_indices'].tolist() != held.tolist() or z['fit_indices'].tolist() != fit.tolist():
            raise ValueError('Frozen indices changed.')
        return z, lock['selection']
    if set(b['groups'][fit]) & set(b['groups'][held]) or set(b['ids'][fit]) & set(b['ids'][held]):
        raise ValueError('Outer identity/composition leakage.')
    print('[competence]', target, name, 'fit', len(fit), 'held', len(held), flush=True)
    fitb, heldb = shared.take(b, fit), shared.take(b, held)
    selected, selection = policy.choose(fitb, target)
    model = policy.train(fitb, target)
    forecasts, diagnostics = model.predict(shared.inputs(heldb))
    previous_directory = PREVIOUS/'folds'/target/name
    previous_lock = read(previous_directory/'prediction_lock.json')
    verify(previous_lock['artifacts'])
    old = checked_npz(previous_directory/'predictions.npz', previous_lock['context'])
    if old['held_indices'].tolist() != held.tolist() or old['ids'].tolist() != heldb['ids'].tolist():
        raise ValueError('Previous predictions do not align.')
    prediction = {**dict(zip(shared.EXPERTS, heldb['p'].T)),
                  **{k: forecasts[k] for k in policy.BASELINES}, 'equal_mean': heldb['p'].mean(axis=1),
                  'previous_selected': old['predictions'][:, PREVIOUS_METHODS.index('selected')],
                  'selected': forecasts[selected]}
    if selected in diagnostics:
        d = diagnostics[selected]
        weights, active, supported = d['weights'], d['active'], d['supported']
        ess = d['local_effective_compositions']
    else:
        weights = np.tile(model.weights[selected], (len(held), 1))
        active = np.zeros(len(held), bool)
        # A baseline-only policy does not claim that density screening ran.
        supported = np.zeros(len(held), bool)
        ess = np.zeros(len(held))
    destination.mkdir(parents=True, exist_ok=True)
    model_file = destination/'selector.joblib'
    joblib.dump({'selected': selected, 'model': model}, model_file, compress=3)
    path = destination/'predictions.npz'
    commit_npz(path, context, ids=heldb['ids'], groups=heldb['groups'], held_indices=held, fit_indices=fit,
               predictions=np.column_stack([prediction[k] for k in METHODS]),
               candidate_predictions=np.column_stack([forecasts[k] for k in policy.CANDIDATES]),
               weights=weights, active=active, supported=supported, effective_compositions=ess)
    save(lock_path, {'context': context, 'selection': selection, 'fit_rows': len(fit), 'held_rows': len(held),
                     'fit_sources': dict(Counter(fitb['domain'].tolist())), 'composition_overlap': 0,
                     'held_labels_used': False, 'artifacts': {str(p): sha(p) for p in (path, Path(str(path)+'.json'), model_file)}})
    print('[chosen]', target, name, selected, 'active', int(active.sum()), flush=True)
    return checked_npz(path, context), selection


def score_panel(b, parts, target):
    idx = np.concatenate([a['held_indices'] for a, _ in parts])
    pred = np.concatenate([a['predictions'] for a, _ in parts])
    y = b['y'][idx]
    r = scoring.score(y, dict(zip(METHODS, pred.T)), b['groups'][idx], target)
    active = np.concatenate([a['active'] for a, _ in parts])
    weights = np.concatenate([a['weights'] for a, _ in parts])
    supported = np.concatenate([a['supported'] for a, _ in parts])
    r.update(selection_counts=dict(Counter(s['selected'] for _, s in parts)),
             dynamic_enabled_folds=sum(s['dynamic_enabled'] for _, s in parts),
             actual_dynamic_rows=int(active.sum()), supported_rows_for_enabled_policy=int(supported.sum()),
             mean_expert_weights=dict(zip(shared.EXPERTS, weights.mean(axis=0).tolist())))
    delta = shared.loss(y, pred[:, METHODS.index('previous_selected')], target)-shared.loss(y, pred[:, -1], target)
    r['loss_vs_previous'] = {'improved': int((delta > 1e-10).sum()), 'worsened': int((delta < -1e-10).sum()),
                             'tied': int((abs(delta) <= 1e-10).sum()), 'mean_loss_reduction': float(delta.mean())}
    return r


def report(evaluation):
    lines = ['# Kaynak kontrollü yerel uzman yetkinliği', '',
             'Gerçek önbellek tahminleriyle retrospektif geliştirme deneyi. Kör etiketler açılmamıştır.', '',
             '| Hedef / panel | N | Ölçüt | En iyi tekil uzman* | Satır sabiti | Önceki seçici | Kaynak kontrollü sistem | Dinamik satır |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for target, panels in evaluation['targets'].items():
        for name, r in panels.items():
            m = r['primary_metric']; v = r['metrics']; best = r['best_expert_diagnostic_only']
            lines.append(f"| {target} / {name} | {r['rows']} | {m} | {v[best][m]:.6f} | {v['row_static'][m]:.6f} | "
                         f"{v['previous_selected'][m]:.6f} | {v['selected'][m]:.6f} | {r['actual_dynamic_rows']} |")
    lines += ['', '*En iyi tekil uzman, puanlama etiketlerinden yalnız tanı amacıyla bulunur. Seçim için kullanılan uzman ve sabitler '
              'ilgili eğitim kümesinden öğrenilmiştir.', '',
              'Dinamik satır sıfırsa sistem sabit yönteme dönmüştür; bu bir dinamik seçim kazanımı sayılmaz. '
              'Kaynak toleransı regresyonda %1, AUC için 0,005 puandır; bunlar deneyden önce kaydedilmiş geliştirme kabul kurallarıdır. '
              'Yerel alt sınır ve kaynak kontrolü yeni dağılımlarda hata garantisi değildir.', '',
              'Bileşim-bootstrap aralıkları ve eşleştirilmiş testler panel içinde 11 karşılaştırma için düzeltilmiştir. '
              'Hedefler ve örtüşen paneller arasında ortak doğrulayıcı üstünlük iddiası yoktur. '
              'Uzman/temsil seçiminin tarihsel etkisi devam eder; bu çalışma bağımsız dış test değildir.', '']
    path = OUT/'report.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def verify_all():
    for path in OUT.glob('*/all_predictions_frozen.json'):
        p = read(path); verify(p['artifacts'])
        for lock in p['artifacts']:
            verify(read(lock)['artifacts'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        print('[read-only] Loading verified real expert caches.', flush=True)
        datasets, pins = data.load()
        config = protocol(pins)
        registered = OUT/'protocol.json'
        if registered.exists() and read(registered) != config:
            raise ValueError('Study context changed. Existing results preserved.')
        if not registered.exists():
            save(registered, config)
        context = key(config)
        commit = OUT/'score_commit.json'
        if commit.exists():
            if read(commit)['context'] != context:
                raise ValueError('Commit context changed.')
            verify(read(commit)['artifacts']); verify_all()
            print('[complete]', OUT/'evaluation.json', flush=True)
            return
        result = {}
        for target, b in datasets.items():
            folds = {name: fold(b, target, name, fit, held, context) for name, fit, held in outer_splits(b)}
            lock_path = OUT/target/'all_predictions_frozen.json'
            locks = [OUT/'folds'/target/name/'prediction_lock.json' for name in folds]
            state = {'context': context, 'artifacts': {str(p): sha(p) for p in locks}}
            if lock_path.exists() and read(lock_path) != state:
                raise ValueError('Target prediction lock changed.')
            if not lock_path.exists():
                save(lock_path, state)
            verify_all()
            grouped = [v for name, v in folds.items() if name.startswith('group_')]
            if sorted(np.concatenate([a['held_indices'] for a, _ in grouped]).tolist()) != list(range(len(b['y']))):
                raise ValueError('Incomplete grouped outer coverage.')
            panels = {'pooled_group_oof': grouped, **{name: [v] for name, v in folds.items() if name.startswith('source_')}}
            result[target] = {}
            for name, parts in panels.items():
                checkpoint = OUT/target/(name+'.json')
                if checkpoint.exists():
                    cached = read(checkpoint)
                    if cached['prediction_lock_sha256'] != sha(lock_path):
                        raise ValueError('Score checkpoint provenance changed.')
                    r = cached['result']
                else:
                    print('[score]', target, name, flush=True)
                    r = score_panel(b, parts, target)
                    save(checkpoint, {'prediction_lock_sha256': sha(lock_path), 'result': r})
                result[target][name] = r
        verify(config['pins']); verify_all()
        final = OUT/'evaluation.json'
        save(final, {'status': 'completed_retrospective', 'evaluation_design': config['evaluation_design'],
                     'protocol_sha256': sha(registered), 'targets': result, 'prospective_targets_accessed': False})
        report_path = report(read(final))
        files = [registered, final, report_path, *OUT.glob('*/*.json')]
        save(commit, {'context': context, 'artifacts': {str(p): sha(p) for p in files}})
        print('[complete]', final, flush=True)


if __name__ == '__main__':
    main()
