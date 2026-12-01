"""Stage 6: score locked V8 predictions. No inference, fitting or policy changes."""
import argparse
import copy
import hashlib
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from .prepare import ROOT, HERE, OUT, digest, save
from .bind_caches import read
from .experts import EXPERTS


def signature(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def number(series):
    values = series.astype(str).str.strip().str.lower().replace({'true': '1', 'false': '0'})
    return pd.to_numeric(values, errors='coerce').to_numpy(float)


def holm_unique(cohorts):
    """Identical named prediction contrasts are aliases of one hypothesis.

    One family across all unique cohort/target/contrast/test combinations.
    Exact identical prediction vectors have no superiority hypothesis.
    """
    unique, aliases = {}, []
    for cohort in cohorts.values():
        for target in cohort['properties'].values():
            for result in [*target['vs_llmprop'].values(), *target['contrasts'].values()]:
                aliases.append(result)
                unique.setdefault(result['comparison_id'], result)
    entries = []
    for comparison_id, result in unique.items():
        if result['identical_predictions']:
            continue
        for field in ('wilcoxon_p', 'paired_t_p'):
            p = result['primary_cluster_paired_tests'].get(field)
            if p is not None:
                entries.append((float(p), comparison_id, field))
        p = result.get('auc_paired_cluster_permutation_p')
        if p is not None:
            entries.append((float(p), comparison_id, 'auc_paired_cluster_permutation_p'))
    entries.sort()
    adjusted, previous = {}, 0.
    for rank, (p, comparison_id, field) in enumerate(entries):
        previous = max(previous, min(1., p * (len(entries) - rank)))
        adjusted[(comparison_id, field)] = previous
    for result in aliases:
        cid = result['comparison_id']
        for field in ('wilcoxon_p', 'paired_t_p'):
            raw = result['primary_cluster_paired_tests'].get(field)
            result['primary_cluster_paired_tests'][field + '_holm'] = (
                1. if result['identical_predictions'] and raw is not None else adjusted.get((cid, field)))
        if 'auc_paired_cluster_permutation_p' in result:
            result['auc_paired_cluster_permutation_p_holm'] = (
                1. if result['identical_predictions'] and result['auc_paired_cluster_permutation_p'] is not None
                else adjusted.get((cid, 'auc_paired_cluster_permutation_p')))
    return {'unique_nonidentical_tests': len(entries), 'unique_contrasts': len(unique),
            'identical_named_prediction_contrasts_deduplicated': True,
            'family': 'all cohorts, targets, declared contrasts and test types together'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1000:
        parser.error('Use at least 1000 replicates; never replace statistics with a mock.')
    directory = OUT / 'evaluation_scores'
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'stage6.lock'), timeout=0), threadpool_limits(limits=4):
        run(directory, args.bootstrap)


def run(directory, replicates):
    prediction_dir = OUT / 'evaluation_predictions'
    lock_path = prediction_dir / 'all_predictions_frozen.json'
    plan_path = prediction_dir / 'protocol.json'
    lock, plan = read(lock_path), read(plan_path)
    policy_path = OUT / 'router_development/policy_frozen.json'
    if digest(plan_path) != lock['protocol_sha256'] or digest(policy_path) != lock['policy_sha256']:
        raise ValueError('Prediction lock/protocol/policy mismatch.')
    print('[1/6] Verify prediction lock and all committed artifacts; no new model calls.', flush=True)
    sources = {**plan['sources'], **lock['artifacts']}
    for path, h in tqdm(sources.items(), desc='Frozen prediction artifacts'):
        if digest(path) != h:
            raise ValueError('Locked artifact changed: ' + path)
    # Mathematical helpers only; these modules do no inference or work on import.
    helpers = [ROOT / 'final_v7_statistics.py', ROOT / 'publication_metrics.py',
               ROOT / 'textedge_router/split_keys.py', ROOT / 'textedge_router/composition.py']
    for path in helpers:
        if str(path) not in plan['input_sha256'] or digest(path) != plan['input_sha256'][str(path)]:
            raise ValueError('Previously verified statistical/grouping helper changed: ' + str(path))
    from final_v7_statistics import paired, check_math
    from publication_metrics import measures
    from textedge_router.split_keys import composition_key
    check_math()  # fast weighted AUC/median checks against literal replication/sklearn
    policy = read(policy_path)
    archive = HERE / 'history/v7_snapshot'
    archive_receipt = read(OUT / 'v7_archive.json')
    historical_files = {}
    for name in plan['cohorts']:
        relative = 'results/real_research/final_complete_v7/predictions/' + name + '.csv'
        path = archive / relative
        expected = archive_receipt['sha256'].get(relative)
        if not expected or digest(path) != expected:
            raise ValueError('Historical V7 prediction archive changed: ' + relative)
        historical_files[name] = {'path': str(path), 'sha256': expected}
    label_files = {}
    for spec in plan['cohorts'].values():
        path = spec['label_path_not_opened']
        h = spec['historical_label_sha256_not_read']
        if not h or digest(path) != h:
            raise ValueError('Historical label fingerprint missing or mismatched: ' + path)
        label_files[path] = h
    config = {'version': 'v8-retrospective-scoring-1', 'prediction_lock_sha256': digest(lock_path),
        'policy_sha256': digest(policy_path), 'replicates': replicates, 'seed': 82026,
        'sources': {str(p): digest(p) for p in [Path(__file__), HERE / 'run_v8_stage6.ps1', *helpers]},
        'packages': {p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn')},
        'labels': label_files, 'historical_v7': historical_files,
        'methods': [*EXPERTS, 'best_fixed', 'uniform_mixture', 'hard_router_diagnostic', 'selected_policy', 'historical_v7'],
        'contrasts': ['every non-LLM method versus LLM-Prop', 'selected_policy versus best_fixed',
                      'selected_policy versus uniform_mixture', 'selected_policy versus structured',
                      'hard_router_diagnostic versus best_fixed', 'hard_router_diagnostic versus uniform_mixture'],
        'bootstrap': 'paired reduced-composition-cluster multinomial bootstrap; pointwise percentile CI95',
        'tests': 'two-sided cluster-mean absolute-error/Brier Wilcoxon and paired-t; cluster-swap AUC permutation',
        'holm': 'one family; identical prediction-vector contrast aliases counted once; exact equality is not a superiority test',
        'test_rows_dropped_allowed': False, 'policy_refitting_allowed': False,
        'evaluation_design': 'retrospective', 'independent_confirmation_claimed': False}
    config_path = directory / 'protocol.json'
    if config_path.exists():
        if read(config_path) != config:
            raise ValueError('Scoring protocol/inputs/runtime changed; existing statistics preserved.')
    else:
        save(config_path, config)
    context = digest(config_path)
    commit_path = directory / 'score_commit.json'
    if commit_path.exists():
        commit = read(commit_path)
        if commit['protocol_sha256'] != context:
            raise ValueError('Completed scoring belongs to another protocol.')
        for path, h in commit['artifacts'].items():
            if digest(path) != h:
                raise ValueError('Completed scoring output changed: ' + path)
        print('[cache] Scoring already complete; completed statistics reused.', flush=True)
        print(directory / 'evaluation.json', flush=True)
        return
    print('[2/6] Record target access AFTER complete prediction lock; then read real labels.', flush=True)
    access_path = prediction_dir / 'evaluation_labels_opened.json'
    access = {'prediction_lock_sha256': digest(lock_path), 'scoring_protocol_sha256': context,
              'label_sha256': label_files, 'predictions_complete_before_access': True,
              'previous_historical_exposure_disclosed': True}
    if access_path.exists() and read(access_path) != access:
        raise ValueError('Existing target-access record differs; no automatic reset.')
    save(access_path, access)
    label_frames = {}
    for path in label_files:
        required = sorted({p for spec in plan['cohorts'].values() if spec['label_path_not_opened'] == path
                           for p in spec['properties']})
        frame = pd.read_csv(path, usecols=['material_id', *required], dtype=str, keep_default_na=False)
        if frame.material_id.duplicated().any():
            raise ValueError('Duplicate ground-truth identities: ' + path)
        label_frames[path] = frame.set_index('material_id')
    stats_dir = directory / 'paired_checkpoints'
    stats_dir.mkdir(exist_ok=True)
    cohorts = {}
    print('[3/6] Score every expert/fixed strategy/router and resume paired statistical checkpoints.', flush=True)
    for cohort_index, (name, spec) in enumerate(plan['cohorts'].items()):
        prediction_path = prediction_dir / (name + '_predictions.npz')
        if str(prediction_path) not in lock['artifacts']:
            raise ValueError('Cohort predictions not covered by final lock.')
        with np.load(prediction_path, allow_pickle=False) as z:
            packet = {k: z[k] for k in z.files}
        ids = packet['ids'].astype(str).tolist()
        if len(set(ids)) != len(ids) or len(ids) != spec['rows']:
            raise ValueError('Locked cohort IDs/count invalid: ' + name)
        if packet['experts'].astype(str).tolist() != list(EXPERTS) or packet['targets'].astype(str).tolist() != spec['properties']:
            raise ValueError('Prediction expert/target schema mismatch.')
        frame = label_frames[spec['label_path_not_opened']]
        if not set(ids).issubset(frame.index):
            raise ValueError('Missing real ground-truth IDs; no scored-row removal: ' + name)
        frame = frame.loc[ids]
        groups = np.array([composition_key(f) for f in packet['formula'].astype(str)])
        old = pd.read_csv(historical_files[name]['path'], dtype={'material_id': str}, keep_default_na=False,
                          usecols=['material_id', *['V7_Router::' + p for p in spec['properties']]])
        if old.material_id.duplicated().any() or set(old.material_id) != set(ids):
            raise ValueError('Historical V7 comparison cohort differs: ' + name)
        old = old.set_index('material_id').loc[ids]
        report = {'n': len(ids), 'properties': {}, 'evaluation_design': 'retrospective',
                  'routing': lock['cohorts'][name]['routing']}
        for prop_index, prop in enumerate(spec['properties']):
            y = number(frame[prop])
            if not np.isfinite(y).all():
                raise ValueError('Missing real target; no filtering/imputation: ' + name + '/' + prop)
            classification = prop == 'is_gap_direct'
            if classification and not np.isin(y, [0., 1.]).all():
                raise ValueError('Nonbinary true targets.')
            if (prop == 'volume' and np.any(y <= 0)) or (prop == 'band_gap' and np.any(y < 0)):
                raise ValueError('Invalid true regression targets.')
            p = packet[prop + '_experts']
            methods = {method: p[:, i] for i, method in enumerate(EXPERTS)}
            methods.update({'best_fixed': packet[prop + '_best_fixed'],
                            'uniform_mixture': packet[prop + '_uniform_mixture'],
                            'hard_router_diagnostic': packet[prop + '_hard_router'],
                            'selected_policy': packet[prop + '_selected'],
                            'historical_v7': number(old['V7_Router::' + prop])})
            for method, values in methods.items():
                if values.shape != y.shape or not np.isfinite(values).all():
                    raise ValueError('Incomplete paired prediction rows: ' + name + '/' + prop + '/' + method)
                if classification and np.any((values < 0) | (values > 1)):
                    raise ValueError('Prediction outside probability domain.')
            rule = policy['policies'][prop]
            fixed = p[:, list(EXPERTS).index(rule['fixed_expert'])]
            lookup = {e: i for i, e in enumerate(EXPERTS)}
            try:
                routes = np.array([lookup[e] for e in packet[prop + '_hard_route'].astype(str)])
            except KeyError as exc:
                raise ValueError('Unknown locked hard-router expert.') from exc
            hard = p[np.arange(len(p)), routes]
            expected_selected = {'hard_router': hard, 'best_fixed': fixed, 'uniform_mixture': p.mean(axis=1)}[rule['strategy']]
            for a, b in ((fixed, methods['best_fixed']), (p.mean(axis=1), methods['uniform_mixture']),
                         (hard, methods['hard_router_diagnostic']), (expected_selected, methods['selected_policy'])):
                if not np.array_equal(a, b):
                    raise ValueError('Locked strategy does not equal frozen policy: ' + name + '/' + prop)
            seed = 82026 + cohort_index * 100 + prop_index

            def compare(base_name, challenger_name):
                base, challenger = methods[base_name], methods[challenger_name]
                # Cohort identity/context included even when prediction values happen to match.
                cid = signature(np.array([name, prop, context]), y, groups, base, challenger)
                path = stats_dir / (cid + '.json')
                if path.exists():
                    envelope = read(path)
                    payload = envelope['payload']
                    from .live_hyde import key
                    if envelope['sha256'] != key(payload) or payload['comparison_id'] != cid:
                        raise ValueError('Statistical checkpoint checksum mismatch.')
                else:
                    payload = paired(y, base, challenger, groups, classification=classification,
                                     replicates=replicates, seed=seed)
                    payload['comparison_id'] = cid
                    payload['identical_predictions'] = bool(np.array_equal(base, challenger))
                    payload['mean_paired_loss_improvement'] = float(np.mean(
                        (y - base) ** 2 - (y - challenger) ** 2 if classification
                        else np.abs(y - base) - np.abs(y - challenger)))
                    payload['positive_improvement_favors_challenger'] = True
                    if classification:
                        denominator = payload['baseline']['Brier']
                        payload['brier_gain_percent'] = (100 * (denominator - payload['challenger']['Brier']) / denominator
                                                         if denominator > 0 else None)
                    from .live_hyde import key
                    save(path, {'payload': payload, 'sha256': key(payload)})
                return copy.deepcopy(payload)

            vs_llm = {}
            for method in tqdm([m for m in methods if m != 'llmprop'], desc=name + ' ' + prop + ' metrics/CI'):
                vs_llm[method] = compare('llmprop', method)
            contrasts = {}
            requested = [('selected_policy', base) for base in ('best_fixed', 'uniform_mixture', 'structured')]
            requested += [('hard_router_diagnostic', base) for base in ('best_fixed', 'uniform_mixture')]
            for challenger, base in tqdm(requested, desc=name + ' ' + prop + ' router contrasts'):
                contrasts[challenger + '_vs_' + base] = compare(base, challenger)
            report['properties'][prop] = {'metrics': {m: measures(y, v, classification) for m, v in methods.items()},
                                         'selected_strategy': rule['strategy'], 'fixed_expert': rule['fixed_expert'],
                                         'vs_llmprop': vs_llm, 'contrasts': contrasts,
                                         'n': len(y), 'rows_dropped': 0}
        cohorts[name] = report
    print('[4/6] Apply one Holm family; keep deterioration and exact ties visible.', flush=True)
    family = holm_unique(cohorts)
    evaluation = {'status': 'completed_retrospective_evaluation', 'version': config['version'],
                  'protocol_sha256': context, 'prediction_lock_sha256': digest(lock_path),
                  'independent_confirmation_claimed': False, 'policy_refitted': False,
                  'bootstrap_replicates': replicates, 'holm': family, 'cohorts': cohorts,
                  'notes': ['Guard was used for strategy selection, not an independent test.',
                            'MP/JARVIS were previously inspected during architectural development.',
                            'Classification selected_policy is a fixed mixture, not active per-row routing.',
                            'Wilcoxon/paired-t concern composition-cluster mean absolute/Brier loss differences, not RMSE/R2/AUC.',
                            'Wilcoxon assumes symmetric independent cluster differences; paired-t targets their mean.',
                            'Bootstrap CI95 are pointwise; small p-values can accompany deterioration.',
                            'Graph is a composition-neighbor channel, not a community GraphRAG reader.',
                            'Historical V7 is a different prediction architecture, not the same model with a new name.']}
    save(directory / 'evaluation.json', evaluation)
    write_tables(directory, evaluation)
    print('[5/6] Recheck locked predictions and unchanged policies/label sources.', flush=True)
    for path, h in tqdm(sources.items(), desc='Final prediction integrity'):
        if digest(path) != h:
            raise ValueError('Locked artifact changed during scoring: ' + path)
    if digest(policy_path) != config['policy_sha256'] or digest(lock_path) != config['prediction_lock_sha256']:
        raise ValueError('Policy/lock changed during scoring.')
    for path, h in label_files.items():
        if digest(path) != h:
            raise ValueError('True target source changed during scoring.')
    output_paths = [directory / p for p in ('evaluation.json', 'RESULTS.md', 'results.tex', 'all_methods.csv')]
    save(commit_path, {'protocol_sha256': context, 'prediction_lock_sha256': digest(lock_path),
                       'artifacts': {str(p): digest(p) for p in output_paths},
                       'statistics_checkpoints': {str(p): digest(p) for p in stats_dir.glob('*.json')},
                       'evaluation_design': 'retrospective', 'independent_confirmation_claimed': False})
    print('[6/6] COMPLETE: real scores saved; no model/inference steps repeated.', flush=True)
    print(directory / 'evaluation.json', flush=True)
    print((directory / 'RESULTS.md').read_text(encoding='utf-8').split('## Ayrıntılı')[0], flush=True)


def write_tables(directory, evaluation):
    def fmt(value, digits=5):
        return '—' if value is None else f'{value:.{digits}f}'
    lines = ['# V8 — donmuş gerçek uzman seçici: retrospektif sonuçlar', '',
             'Bu sonuçlar önceden incelenmiş 2.599 MP/JARVIS kristaline aittir. Yeni bağımsız doğrulama iddiası yoktur.', '',
             'Hacim/band-gap ana ölçütü MAE; direct/indirect için Brier. Aşağıdaki kazanım sınıflamada Brier azalmasıdır, AUC yüzdesi değildir.', '',
             '| Kohort | Hedef | Donmuş strateji | LLM-Prop MAE/Brier | Seçilen MAE/Brier | Kazanım % | Holm-W p |',
             '|---|---|---|---:|---:|---:|---:|']
    latex = [r'\begin{tabular}{llrrr}', r'\hline',
             r'Cohort & Target & LLM-Prop & Selected & Gain (\%) \\', r'\hline']
    rows = []
    def esc(value):
        return str(value).replace('_', r'\_').replace('%', r'\%')
    for name, cohort in evaluation['cohorts'].items():
        for prop, report in cohort['properties'].items():
            result = report['vs_llmprop']['selected_policy']
            m = 'Brier' if prop == 'is_gap_direct' else 'MAE'
            a, b = report['metrics']['llmprop'][m], report['metrics']['selected_policy'][m]
            gain = result.get('brier_gain_percent') if prop == 'is_gap_direct' else result['gain_percent']
            p = result['primary_cluster_paired_tests'].get('wilcoxon_p_holm')
            lines.append(f'| {name} | {prop} | {report["selected_strategy"]} | {fmt(a)} | {fmt(b)} | {fmt(gain, 2)} | {fmt(p, 6)} |')
            latex.append(f'{esc(name)} & {esc(prop)} & {fmt(a)} & {fmt(b)} & {fmt(gain, 2)} ' + r'\\')
            for method, values in report['metrics'].items():
                pair = report['vs_llmprop'].get(method)
                row = {'cohort': name, 'target': prop, 'n': report['n'], 'method': method,
                       'selected_strategy': report['selected_strategy'], **values}
                if pair:
                    row.update({'gain_vs_llmprop_percent': pair.get('brier_gain_percent') if prop == 'is_gap_direct' else pair['gain_percent'],
                                'wilcoxon_holm_p': pair['primary_cluster_paired_tests'].get('wilcoxon_p_holm'),
                                'paired_t_holm_p': pair['primary_cluster_paired_tests'].get('paired_t_p_holm'),
                                'auc_permutation_holm_p': pair.get('auc_paired_cluster_permutation_p_holm')})
                rows.append(row)
    latex += [r'\hline', r'\end{tabular}', '% Retrospective evaluation; classification gain denotes Brier reduction.']
    lines += ['', '## Ayrıntılı uzman karşılaştırmaları', '',
              'Her satırda aynı kristaller kullanıldı; eksik hedef/tahmin nedeniyle satır silinmedi. Negatif kazanım kötüleşmedir.', '',
              'İstatistiksel testlerin yönü ayrıca etki işaretinden okunmalıdır; küçük p-değeri tek başına router üstünlüğü değildir.', '']
    for name, cohort in evaluation['cohorts'].items():
        for prop, report in cohort['properties'].items():
            lines += [f'### {name} — {prop}', '']
            columns = ['ROC_AUC', 'Brier', 'LogLoss'] if prop == 'is_gap_direct' else ['MAE', 'RMSE', 'MedAE', 'R2']
            lines += ['| Yöntem | ' + ' | '.join(columns) + ' |', '|---|' + '---:|' * len(columns)]
            for method, values in report['metrics'].items():
                lines.append('| ' + method + ' | ' + ' | '.join(fmt(values[m], 6) for m in columns) + ' |')
            lines += ['', '| Karşılaştırma | Ortalama hata azalması | Holm-W p | Holm-t p |', '|---|---:|---:|---:|']
            for contrast, stat in report['contrasts'].items():
                tests = stat['primary_cluster_paired_tests']
                lines.append(f'| {contrast} | {fmt(stat["mean_paired_loss_improvement"], 6)} | '
                             f'{fmt(tests.get("wilcoxon_p_holm"), 6)} | {fmt(tests.get("paired_t_p_holm"), 6)} |')
            lines += ['', 'Pozitif hata azalması ilk yazılan yöntemin lehinedir. Tüm metriklerin ve farkların CI95 değerleri evaluation.json içindedir.', '']
    lines += ['## Yorum sınırları', '', *['- ' + note for note in evaluation['notes']], '',
              f'- Holm ailesi: {evaluation["holm"]["unique_nonidentical_tests"]} benzersiz, eşit olmayan tahmin karşılaştırması testi.',
              '- Eşit girdili Structured kontrol komşu kanallarını almaz; model ailesi ve eğitim bütçesi router ile aynı değildir. Bu kıyas tek başına saf nedensel RAG kanıtı sayılmaz.',
              '- Hacim birimi Å³; band-gap birimi eV. AUC, doğruluk yüzdesi değildir.', '']
    for name, text in (('RESULTS.md', '\n'.join(lines)), ('results.tex', '\n'.join(latex))):
        path = directory / name
        tmp = path.with_suffix('.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(path)
    tmp = directory / 'all_methods.csv.tmp'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(directory / 'all_methods.csv')


if __name__ == '__main__':
    main()
