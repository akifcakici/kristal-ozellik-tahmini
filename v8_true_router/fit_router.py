"""Stage 4: development-only hard router fitting; no inference or test access."""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from filelock import FileLock
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
from sklearn.metrics import r2_score, roc_auc_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from .prepare import ROOT, HERE, OUT, digest, save
from .bind_caches import read, atomic_npz
from .experts import EXPERTS, TARGETS
from .selector import HardRouter, features


def metrics(y, prediction, prop):
    if prop == 'is_gap_direct':
        return {'Brier': float(brier_score_loss(y, prediction)),
                'ROC_AUC': float(roc_auc_score(y, prediction)) if len(np.unique(y)) == 2 else None,
                'log_loss': float(log_loss(y, prediction, labels=[0, 1]))}
    return {'MAE': float(mean_absolute_error(y, prediction)),
            'RMSE': float(np.sqrt(mean_squared_error(y, prediction))),
            'MedAE': float(median_absolute_error(y, prediction)), 'R2': float(r2_score(y, prediction))}


def load_experts(path):
    with np.load(path, allow_pickle=False) as z:
        if z['experts'].astype(str).tolist() != list(EXPERTS) or z['targets'].astype(str).tolist() != list(TARGETS):
            raise ValueError('Independent expert/target ordering changed.')
        return {name: z[name] for name in z.files}


def main():
    directory = OUT / 'router_development'
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'stage4.lock'), timeout=0), threadpool_limits(limits=4):
        run(directory)


def run(directory):
    print('[1/5] Verify completed expert outputs; no repeated Qwen or expert fit.', flush=True)
    completed_path = OUT / 'expert_predictions/complete.json'
    stage3_protocol = OUT / 'expert_predictions/protocol.json'
    complete = read(completed_path)
    if digest(stage3_protocol) != complete['protocol_sha256']:
        raise ValueError('Independent expert protocol changed.')
    stage3 = read(stage3_protocol)
    binding_path = OUT / 'cache_bindings/bindings.json'
    if digest(binding_path) != stage3['binding_sha256']:
        raise ValueError('Independent expert bindings changed.')
    binding = read(binding_path)
    expected = {**binding['sources'], **binding['input_sha256'], **stage3['sources'], **complete['outputs']}
    for path, h in tqdm(expected.items(), desc='Verify frozen stage 3'):
        if digest(path) != h:
            raise ValueError('Frozen expert/cache/source changed: ' + path)
    first = read(OUT / 'protocol.json')
    for name, h in first['stage1_sources'].items():
        if digest(HERE / name) != h:
            raise ValueError('Registered selector/contract changed: ' + name)

    # Existing V7 protocol supplies only historical hashes and paths, not model decisions.
    archive = HERE / 'history/v7_snapshot/results/real_research/final_complete_v7/protocol.json'
    historical = read(archive)
    archived_receipt = read(OUT / 'v7_archive.json')
    if digest(archive) != archived_receipt['sha256']['results/real_research/final_complete_v7/protocol.json']:
        raise ValueError('Archived source manifest changed.')
    pins = {str(Path(p).resolve()): h for p, h in historical['sources'].items()}
    labels = {}
    for split in ('validation', 'guard'):
        path = Path(binding['development'][split]['label_path_registered_not_read']).resolve()
        if str(path) not in pins or digest(path) != pins[str(path)]:
            raise ValueError('Development labels lack matching historical fingerprint: ' + str(path))
        labels[split] = {'path': str(path), 'sha256': pins[str(path)]}
    config = {'version': 'v8-hard-router-development-1', 'expert_complete_sha256': digest(completed_path),
        'binding_sha256': digest(binding_path), 'labels': labels,
        'sources': {str(p): digest(p) for p in (Path(__file__), HERE / 'run_v8_stage4.ps1',
                                               HERE / 'selector.py', HERE / 'experts.py',
                                               ROOT / 'textedge_router/split_keys.py',
                                               ROOT / 'textedge_router/composition.py')},
        'packages': {p: version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'joblib')},
        'selection': 'validation composition-group OOF chooses leaf8/24; guard chooses fixed/mixture/hard',
        'targets': list(TARGETS), 'experts': list(EXPERTS),
        'classification_selection_metric': 'Brier, not a fabricated per-row AUC loss',
        'guard_is_development': True, 'independent_confirmation_claimed': False,
        'evaluation_status': 'development_selection_diagnostics_only',
        'test_labels_accessed': False, 'force_active_routing': False}
    protocol_path = directory / 'protocol.json'
    if protocol_path.exists():
        if read(protocol_path) != config:
            raise ValueError('Frozen stage-4 inputs/runtime/code changed; no automatic refit.')
    else:
        save(protocol_path, config)
    context = digest(protocol_path)
    lock_path = directory / 'policy_frozen.json'
    if lock_path.exists():
        previous = read(lock_path)
        if previous['protocol_sha256'] != context:
            raise ValueError('Completed policy belongs to a different protocol.')
        for path, h in previous['artifacts'].items():
            if digest(path) != h:
                raise ValueError('Frozen policy artifact changed: ' + path)
        print('[cache] Development policies already frozen; no fitting repeated.', flush=True)
        print(lock_path, flush=True)
        return

    print('[2/5] Open VALIDATION/GUARD labels only; keep every registered row.', flush=True)
    # The label access event is recorded before reading the values.
    access_path = directory / 'development_labels_opened.json'
    access = {'protocol_sha256': context, 'labels': labels, 'roles': ['validation', 'guard'],
              'test_or_ood_labels_opened': False}
    if access_path.exists() and read(access_path) != access:
        raise ValueError('Development label access belongs to another protocol.')
    save(access_path, access)
    from textedge_router.split_keys import composition_key
    bundles = {}
    for split in ('validation', 'guard'):
        packet_path = OUT / 'expert_predictions' / (split + '_experts.npz')
        if str(packet_path) not in complete['outputs']:
            raise ValueError('Expert matrix not committed by stage 3.')
        packet = load_experts(packet_path)
        spec = binding['development'][split]
        if digest(spec['input_bundle']) != spec['sha256']:
            raise ValueError('Development input bundle changed.')
        with np.load(spec['input_bundle'], allow_pickle=False) as z:
            ids, formulas = z['ids'].astype(str), z['formula'].astype(str)
        if packet['ids'].astype(str).tolist() != ids.tolist():
            raise ValueError('Independent expert matrix/query identity mismatch.')
        frame = pd.read_csv(labels[split]['path'], usecols=['material_id', *TARGETS], dtype=str, keep_default_na=False)
        if frame.material_id.duplicated().any() or not set(ids).issubset(set(frame.material_id)):
            raise ValueError('Duplicate/missing development label identities.')
        frame = frame.set_index('material_id').loc[ids]
        y = {}
        for prop in TARGETS:
            values = frame[prop].str.strip().str.lower().replace({'true': '1', 'false': '0'})
            y[prop] = pd.to_numeric(values, errors='coerce').to_numpy(float)
            if not np.isfinite(y[prop]).all():
                bad = ids[~np.isfinite(y[prop])].tolist()
                raise ValueError('Missing real development target; no scored-row removal: ' + split + '/' + prop + ': ' + str(bad))
        if not np.isin(y['is_gap_direct'], [0, 1]).all():
            raise ValueError('Development class labels must be binary.')
        if np.any(y['volume'] <= 0) or np.any(y['band_gap'] < 0):
            raise ValueError('Invalid development regression labels.')
        bundles[split] = {'ids': ids.tolist(), 'groups': np.array([composition_key(f) for f in formulas]),
                          'packet': packet, 'labels': y, 'role': split}
    if set(bundles['validation']['ids']) & set(bundles['guard']['ids']):
        raise ValueError('Development row identities overlap.')
    overlap = len(set(bundles['validation']['groups']) & set(bundles['guard']['groups']))
    print(f'[development] validation={len(bundles["validation"]["ids"])} guard={len(bundles["guard"]["ids"])}; shared composition groups={overlap}', flush=True)

    print('[3/5] Fit target-specific selectors; compare against fixed strategies on guard.', flush=True)
    summaries, artifacts, policies = {}, {str(access_path): digest(access_path)}, {}
    for prop in tqdm(TARGETS, desc='V8 development policies'):
        model_path = directory / (prop + '_router.joblib')
        summary_path = directory / (prop + '_development.json')
        guard_path = directory / (prop + '_guard_diagnostics.npz')
        checkpoint = directory / (prop + '_checkpoint.json')
        if checkpoint.exists():
            saved = read(checkpoint)
            if saved['protocol_sha256'] != context:
                raise ValueError('Per-target checkpoint context changed.')
            for path, h in saved['artifacts'].items():
                if digest(path) != h:
                    raise ValueError('Per-target policy checkpoint changed: ' + path)
            summary = read(summary_path)
            artifacts.update(saved['artifacts'])
            artifacts[str(checkpoint)] = digest(checkpoint)
            policies[prop] = summary['policy']
            summaries[prop] = summary
            continue

        def development(split):
            b = bundles[split]
            return {'role': split, 'ids': b['ids'], 'groups': b['groups'],
                    'predictions': b['packet'][prop + '_predictions'],
                    'diagnostics': b['packet'][prop + '_diagnostics'], 'labels': b['labels'][prop]}

        val, guard = development('validation'), development('guard')
        router = HardRouter().fit(val, guard, prop)
        tmp = model_path.with_suffix('.tmp')
        joblib.dump(router, tmp)
        tmp.replace(model_path)
        # Explicit development diagnostics: production predict() deliberately rejects
        # development IDs. Nothing here is an independent evaluation.
        p = guard['predictions']
        routes = router.model.predict(features(p, guard['diagnostics'])).argmin(axis=1)
        hard = p[np.arange(len(p)), routes]
        fixed = p[:, router.fixed]
        uniform = p.mean(axis=1)
        strategy_arrays = {'hard_router': hard, 'best_fixed': fixed, 'uniform_mixture': uniform}
        selected = strategy_arrays[router.strategy]
        y = guard['labels']
        table = {e: metrics(y, p[:, i], prop) for i, e in enumerate(EXPERTS)}
        table.update({name: metrics(y, value, prop) for name, value in strategy_arrays.items()})
        metric = 'Brier' if prop == 'is_gap_direct' else 'MAE'
        reference = table['llmprop'][metric]
        gain = (100 * (reference - table[router.strategy][metric]) / reference) if reference > 0 else None
        actual_routes = ([EXPERTS[i] for i in routes] if router.strategy == 'hard_router'
                         else [EXPERTS[router.fixed] if router.strategy == 'best_fixed' else 'uniform_mixture'] * len(p))
        summary = {'status': 'development_diagnostics_not_test_results', 'target': prop,
                   'policy': router.receipt, 'guard_metrics': table,
                   'selected_guard_gain_vs_llmprop_percent': gain,
                   'gain_metric': metric, 'hypothetical_hard_router_counts': dict(Counter(EXPERTS[i] for i in routes)),
                   'deployed_strategy_counts': dict(Counter(actual_routes)),
                   'guard_was_used_to_select_this_strategy': True,
                   'significance_tests_or_ci_claimed': False, 'query_rows_dropped': 0}
        atomic_npz(guard_path, ids=np.array(guard['ids']), selected_predictions=selected,
                   hard_router_predictions=hard, hard_router_expert=np.array([EXPERTS[i] for i in routes]),
                   deployed_route=np.array(actual_routes), fixed_predictions=fixed, uniform_predictions=uniform)
        save(summary_path, summary)
        per_target = {str(p): digest(p) for p in (model_path, summary_path, guard_path)}
        save(checkpoint, {'protocol_sha256': context, 'artifacts': per_target})
        artifacts.update(per_target)
        artifacts[str(checkpoint)] = digest(checkpoint)
        policies[prop], summaries[prop] = router.receipt, summary
        print(f'[{prop}] selected={router.strategy}; fixed={EXPERTS[router.fixed]}; guard {metric}={table[router.strategy][metric]:.6f}', flush=True)

    print('[4/5] Write honest development comparison, then freeze all three policies.', flush=True)
    lines = ['# V8 — geliştirme karşılaştırması', '',
             '**Bu tablo test sonucu değildir. Guard, strateji seçiminde kullanıldı.**', '',
             '| Hedef | Seçim | En iyi sabit uzman (validation) | Guard LLM-Prop | Guard sabit | Guard eşit birleşim | Guard seçici |',
             '|---|---|---|---:|---:|---:|---:|']
    for prop, summary in summaries.items():
        m = summary['gain_metric']
        table = summary['guard_metrics']
        policy = summary['policy']
        lines.append(f'| {prop} ({m}) | {policy["strategy"]} | {policy["fixed_expert"]} | '
                     f'{table["llmprop"][m]:.6f} | {table["best_fixed"][m]:.6f} | '
                     f'{table["uniform_mixture"][m]:.6f} | {table["hard_router"][m]:.6f} |')
    lines += ['', '## Kararın anlamı', '',
              '- hard_router: her kristalde tek bir uzmanın tahmini seçilir; residual düzeltme yapılmaz.',
              '- best_fixed: validation üzerinde seçilen tek uzman her kristalde kullanılır.',
              '- uniform_mixture: altı uzmanın sabit eşit ağırlıklı ortalaması kullanılır; uzman seçimi diye sunulmaz.',
              '- Guard hangi stratejiyi seçerse o politika dondurulur; aktif routing veya kazanım zorlanmaz.',
              '- Guard MAE/Brier kazanımı nihai başarı veya istatistiksel anlamlılık kanıtı değildir.',
              '- Direct/indirect seçim ölçütü Brier; AUC ve log-loss hedef JSON dosyalarında ayrıca bulunur.',
              f'- Validation/guard arasında {overlap} ortak bileşim grubu vardır; ayrık ID/yapı denetimi bununla aynı kavram değildir.',
              '- Sonraki adım: donmuş politikalarla değerlendirme girdileri üzerinde tahmin üretip kilitlemek.',
              '- Önceden incelenmiş MP/JARVIS değerlendirmeleri retrospektif olarak adlandırılacaktır.', '']
    report = directory / 'DEVELOPMENT_COMPARISON.md'
    temporary = report.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(report)
    artifacts[str(report)] = digest(report)
    save(directory / 'development_summary.json', {'status': 'development_selection_only', 'targets': summaries})
    artifacts[str(directory / 'development_summary.json')] = digest(directory / 'development_summary.json')
    # Verify labels and all committed expert sources remained unchanged before lock.
    for path, h in tqdm(expected.items(), desc='Final read-only source checks'):
        if digest(path) != h:
            raise ValueError('Source changed during development fitting: ' + path)
    for item in labels.values():
        if digest(item['path']) != item['sha256']:
            raise ValueError('Development label source changed during fit.')
    save(lock_path, {'protocol_sha256': context, 'policies': policies, 'artifacts': artifacts,
                    'fit_rows': {s: len(b['ids']) for s, b in bundles.items()},
                    'test_labels_used_for_selection': False, 'independent_confirmation_claimed': False,
                    'next_stage': 'frozen expert generation and blind prediction locking on retrospective evaluation inputs'})
    print('[5/5] COMPLETE: policies frozen; no test evaluation or new inference.', flush=True)
    print('\n'.join(lines[:9]), flush=True)
    print(lock_path, flush=True)


if __name__ == '__main__':
    main()
