"""Cache-only nested grouped experiment; immutable protocols and checkpoints."""
from collections import Counter
from pathlib import Path
import argparse
import importlib.metadata
import sys

from filelock import FileLock
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from . import data, policy, scoring
from v9_pure_equal_router.common import ROOT, checked_npz, commit_npz, key, read, save, sha, verify

OUT = ROOT/'results/real_research/dynamic_expert_selection'
METHODS = (*policy.EXPERTS, 'best_single', 'learned_static', 'equal_mean', *policy.DYNAMIC, 'selected')


def verify_prediction_chain():
    for panel_lock in OUT.glob('*/all_predictions_frozen.json'):
        panel = read(panel_lock)
        verify(panel['artifacts'])
        for fold_lock in panel['artifacts']:
            verify(read(fold_lock)['artifacts'])


def registry(pins, bootstrap, permutations):
    files = sorted(Path(__file__).parent.glob('*.py'))
    from safe_router_followup import run
    import router_transfer_benchmark as bridge
    import aflow_router_mixture_study as optimizer
    from v9_pure_equal_router import common
    files += [Path(m.__file__) for m in (run, bridge, optimizer, common)]
    files += [Path(run.__file__).with_name('policy.py')]
    return {'evaluation_design': 'retrospective development; nested composition-disjoint meta-selection',
            'input_contract': 'Raw expert predictions from identical masked text; text-derived TRAIN evidence only; no calibrated volume heads.',
            'question': 'Does dynamic selection outperform every single expert and a trained static mixture?',
            'primary_metrics': {'volume': 'MAE', 'band_gap': 'MAE', 'is_gap_direct': 'ROC_AUC'},
            'inner_folds': 3, 'outer_group_folds': 5,
            'dynamic_candidates': list(policy.DYNAMIC), 'selected': 'Inner winner; dynamic requires better primary metric than both inner baselines.',
            'fixed_hyperparameters': {'ridge_alpha': 100., 'tree_estimators': 80, 'tree_max_depth': 6,
                                     'tree_min_samples_leaf': 30, 'tree_max_features': .8,
                                     'soft_temperature_fraction': .15, 'risk_winsorization_quantile': .99},
            'static_objective': 'MAE for regression, Brier for binary probabilities; convex simplex.',
            'source_weighting': 'Equal total per source, inverse sqrt composition frequency within source; inference gets no source name.',
            'panels': ['pooled_group_oof', 'leave_one_source_out'],
            'bootstrap_draws': bootstrap, 'paired_randomization_draws': permutations,
            'multiplicity': 'Nine comparators per panel; Holm p and Bonferroni one-sided .05/9 lower bounds. No correction across panels/targets; all descriptive development.',
            'blind_cohort_policy': 'Prospective cohort and its targets are never loaded by this experiment.',
            'limitations': ['Expert models and representations are fixed historical caches, not refitted inside each fold.',
                            'Known outcomes previously influenced the project; grouped results remain retrospective.',
                            'An oracle uses held-out labels only after prediction locking and is never a selectable model.',
                            'No superiority is required or assumed; fallback-only selections are reported as such.'],
            'seed': policy.SEED,
            'environment': {'python': sys.version.split()[0], **{n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'scikit-learn', 'joblib')}},
            'pins': {**pins, **{str(p.resolve()): sha(p) for p in files}}}


def outer_splits(b):
    for i, (fit, held) in enumerate(GroupKFold(5).split(b['y'], groups=b['groups'])):
        yield f'group_{i}', fit, held
    for source in sorted(set(b['domain'])):
        held = np.flatnonzero(b['domain'] == source)
        fit = np.flatnonzero((b['domain'] != source) & ~np.isin(b['groups'], b['groups'][held]))
        yield 'source_'+source, fit, held


def fold(b, target, name, fit, held, context):
    directory = OUT/'folds'/target/name
    lock = directory/'prediction_lock.json'
    fitb, heldb = policy.take(b, fit), policy.take(b, held)
    if set(fitb['groups']) & set(heldb['groups']) or set(fitb['ids']) & set(heldb['ids']):
        raise ValueError('Outer leakage.')
    if len(fit) < 60 or len(set(fitb['groups'])) < 6:
        raise ValueError('Insufficient outer training support.')
    if lock.exists():
        receipt = read(lock)
        if receipt['context'] != context or receipt['ids_key'] != key(heldb['ids'].tolist()):
            raise ValueError('Existing fold context changed.')
        verify(receipt['artifacts'])
        return checked_npz(directory/'predictions.npz', context), receipt['selection']
    print('[selection]', target, name, 'fit', len(fit), 'held', len(held), flush=True)
    selected, selection = policy.choose(fitb, target)
    model = policy.train(fitb, target)
    forecasts, weights = model.predict(policy.inputs(heldb))
    pred = {**dict(zip(policy.EXPERTS, heldb['p'].T)), **forecasts,
            'equal_mean': heldb['p'].mean(axis=1), 'selected': forecasts[selected]}
    if selected in weights:
        chosen_weights = weights[selected]
    elif selected == 'best_single':
        chosen_weights = np.tile(np.eye(6)[model.best], (len(held), 1))
    else:
        chosen_weights = np.tile(model.static, (len(held), 1))
    directory.mkdir(parents=True, exist_ok=True)
    model_file = directory/'selector.joblib'
    joblib.dump(model, model_file, compress=3)
    path = directory/'predictions.npz'
    commit_npz(path, context, ids=heldb['ids'], groups=heldb['groups'],
               predictions=np.column_stack([pred[k] for k in METHODS]),
               weights=chosen_weights, held_indices=np.asarray(held), fit_indices=np.asarray(fit))
    receipt = {'context': context, 'ids_key': key(heldb['ids'].tolist()),
               'selection': selection, 'fit_rows': len(fit), 'held_rows': len(held),
               'composition_overlap': 0, 'fit_source_counts': dict(Counter(fitb['domain'].tolist())),
               'best_single': policy.EXPERTS[model.best], 'static_weights': model.static.tolist(),
               'artifacts': {str(p): sha(p) for p in (path, Path(str(path)+'.json'), model_file)},
               'held_labels_used_for_selection': False,
               'evaluation_design': 'retrospective; known labels are withheld from selector training'}
    save(lock, receipt)
    return checked_npz(path, context), selection


def score_panel(b, idx, predictions, weights, selections, config):
    target = config['target']
    result = scoring.paired(b['y'][idx], dict(zip(METHODS, predictions.T)), b['groups'][idx], target,
                            draws=config['bootstrap_draws'], permutations=config['paired_randomization_draws'])
    result['selection_counts'] = dict(Counter(s['selected'] for s in selections))
    result['dynamic_enabled_folds'] = sum(s['dynamic_enabled'] for s in selections)
    result['weight_argmax_counts'] = dict(zip(policy.EXPERTS, map(int, np.bincount(weights.argmax(axis=1), minlength=6))))
    result['mean_expert_weights'] = dict(zip(policy.EXPERTS, weights.mean(axis=0).tolist()))
    result['mean_weight_entropy'] = float(-np.sum(weights*np.log(np.maximum(weights, 1e-30)), axis=1).mean())
    base = predictions[:, METHODS.index('learned_static')]
    chosen = predictions[:, -1]
    delta = policy.loss(b['y'][idx], base, target)-policy.loss(b['y'][idx], chosen, target)
    changed = abs(chosen-base) > 1e-10
    result['changes_vs_static'] = {'changed': int(changed.sum()),
                                  'improved_loss': int((changed & (delta > 1e-10)).sum()),
                                  'worsened_loss': int((changed & (delta < -1e-10)).sum()),
                                  'tied_changed': int((changed & (abs(delta) <= 1e-10)).sum())}
    return result


def report(result):
    labels = {'llmprop': 'LLM-Prop', 'vector': 'Vector', 'hybrid': 'Hybrid', 'graph': 'Element-Motif Graph',
              'hyde': 'HyDE', 'structured': 'Structured'}
    lines = ['# Dinamik uzman seçimi: geliştirme deneyi', '',
             'Bu rapor kilitlenmiş gerçek tahminlerden üretilir. Sonuçlar retrospektiftir; bağımsız test başarısı değildir.', '',
             'Tüm uzmanlar ortak maskeli metnin ham tahminleriyle karşılaştırılmıştır. Hacim kalibrasyonlu tahminler kullanılmamıştır.', '',
             '| Hedef / panel | N | Ölçüt | LLM-Prop | En iyi tekil uzman* | Sabit karışım | İç doğrulamayla seçilen sistem | Dinamik etkin dış kat |',
             '|---|---:|---|---:|---|---:|---:|---:|']
    for target, panels in result['targets'].items():
        for panel, r in panels.items():
            metric = r['primary_metric']
            m = r['metrics']
            best = r['best_expert_on_heldout_labels_diagnostic_only']
            lines.append(f"| {target} / {panel} | {r['rows']} | {metric} | {m['llmprop'][metric]:.6f} | "
                         f"{labels[best]}: {m[best][metric]:.6f} | {m['learned_static'][metric]:.6f} | "
                         f"{m['selected'][metric]:.6f} | {r['dynamic_enabled_folds']} |")
    lines += ['', '*Bu sütundaki en iyi uzman, değerlendirme etiketleriyle yalnız tanı amacıyla bulunur. '
              'Gerçek karşılaştırmada eğitim verisinden seçilen tekil uzman ayrıca JSON içinde yer alır.', '',
              'MAE düşük, ROC-AUC yüksek oldukça iyidir. Ana panel bileşim bazlı dış çapraz doğrulamadır. '
              'Kaynak tutma panelleri farklı dağılımlara aktarım tanısıdır; bu paneller aynı satırları yeniden kullanır ve toplanmaz.', '',
              'Seçim yalnız iç katlarda yapılmıştır. Dinamik aday iki iç karşılaştırmayı geçmezse en güçlü iç sabit yöntem kullanılır. '
              'Bu geri dönüşler dinamik seçim kazanımı sayılmaz.', '',
              'JSON: altı tekil uzman, eğitimde seçilen uzman, sabit karışım, eşit ortalama, dört seçim adayı; '
              'MAE/RMSE/R²/MedAE veya Brier/ROC-AUC; bileşim-bootstrap aralıkları, eşleştirilmiş testler, '
              'çoklu karşılaştırma düzeltmesi, ağırlıklar ve zarar gören satır sayıları.', '',
              'Belirsizlik, sabitlenmiş kat tahminlerine koşulludur; uzmanların yeniden eğitilme belirsizliğini kapsamaz. '
              'Düzeltmeler panel içindedir. Tüm paneller arasında ortak doğrulayıcı anlamlılık iddiası kurulmaz.', '',
              'Yeni kör kümenin etiketleri bu çalışma tarafından okunmamıştır.', '']
    path = OUT/'report.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bootstrap', type=int, default=10000)
    ap.add_argument('--permutations', type=int, default=2048)
    args = ap.parse_args()
    if args.bootstrap < 1000 or args.permutations < 1000:
        raise ValueError('Research uncertainty requires at least 1000 replicates.')
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        print('[read-only] Verifying cached real expert packets.', flush=True)
        datasets, pins = data.load()
        config = registry(pins, args.bootstrap, args.permutations)
        protocol = OUT/'protocol.json'
        if protocol.exists() and read(protocol) != config:
            raise ValueError('Registered study changed; existing outputs are preserved.')
        if not protocol.exists():
            save(protocol, config)
        context = key(config)
        final_path = OUT/'evaluation.json'
        commit_path = OUT/'score_commit.json'
        if commit_path.exists():
            commit = read(commit_path)
            if commit['context'] != context:
                raise ValueError('Completed study context changed.')
            verify(commit['artifacts'])
            verify_prediction_chain()
            print('[complete]', final_path, flush=True)
            return
        results = {}
        for target, b in datasets.items():
            print('[data]', target, len(b['y']), dict(Counter(b['domain'].tolist())), flush=True)
            folds = {}
            for name, fit, held in outer_splits(b):
                folds[name] = fold(b, target, name, fit, held, context)
            # Lock every fold for this target before reading held labels for scoring.
            locks = {str(OUT/'folds'/target/n/'prediction_lock.json'): sha(OUT/'folds'/target/n/'prediction_lock.json') for n in folds}
            panel_lock = OUT/target/'all_predictions_frozen.json'
            state = {'context': context, 'artifacts': locks}
            if panel_lock.exists() and read(panel_lock) != state:
                raise ValueError('Fold lock changed before scoring.')
            if not panel_lock.exists():
                save(panel_lock, state)
            for f in locks:
                verify(read(f)['artifacts'])
            panels = {}
            groups = [v for n, v in folds.items() if n.startswith('group_')]
            indices = np.concatenate([a['held_indices'] for a, _ in groups])
            if sorted(indices.tolist()) != list(range(len(b['y']))):
                raise ValueError('OOF coverage is not exactly one prediction per row.')
            panels['pooled_group_oof'] = (indices, np.concatenate([a['predictions'] for a, _ in groups]),
                                          np.concatenate([a['weights'] for a, _ in groups]), [s for _, s in groups])
            for name, (a, s) in folds.items():
                if name.startswith('source_'):
                    panels[name] = (a['held_indices'], a['predictions'], a['weights'], [s])
            results[target] = {}
            for panel, args0 in panels.items():
                path = OUT/target/(panel+'.json')
                if path.exists():
                    cached = read(path)
                    if cached['prediction_lock_sha256'] != sha(panel_lock):
                        raise ValueError('Scoring checkpoint provenance changed.')
                    results[target][panel] = cached['result']
                    continue
                print('[score]', target, panel, flush=True)
                r = score_panel(b, *args0, {**config, 'target': target})
                save(path, {'prediction_lock_sha256': sha(panel_lock), 'result': r})
                results[target][panel] = r
        verify(config['pins'])
        verify_prediction_chain()
        evaluation = {'status': 'completed_retrospective', 'evaluation_design': config['evaluation_design'],
                      'protocol_sha256': sha(protocol), 'targets': results,
                      'prospective_targets_accessed': False}
        save(final_path, evaluation)
        report_file = report(evaluation)
        receipts = [final_path, report_file, protocol]
        receipts += list(OUT.glob('*/all_predictions_frozen.json'))
        receipts += list(OUT.glob('*/*.json'))
        save(commit_path, {'context': context, 'artifacts': {str(p): sha(p) for p in receipts}})
        print('[complete]', final_path, flush=True)


if __name__ == '__main__':
    main()
