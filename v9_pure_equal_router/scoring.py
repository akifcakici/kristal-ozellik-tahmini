"""Post-lock evaluation only; legacy structure-scaled outputs are references."""
import copy
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from .common import ROOT, HOME, OUT, EXPERTS, read, save, sha, key, verify, numeric, checked_npz


def correct(cohorts):
    unique, aliases = {}, []
    for cohort in cohorts.values():
        for prop in cohort['properties'].values():
            for result in [*prop['vs_llmprop'].values(), *prop['contrasts'].values()]:
                aliases.append(result)
                unique.setdefault(result['comparison_id'], result)
    tests = []
    for cid, r in unique.items():
        if r['identical_predictions']:
            continue
        for field in ('wilcoxon_p', 'paired_t_p'):
            p = r['primary_cluster_paired_tests'].get(field)
            if p is not None:
                tests.append((float(p), cid, field))
        if r.get('auc_paired_cluster_permutation_p') is not None:
            tests.append((r['auc_paired_cluster_permutation_p'], cid, 'auc_paired_cluster_permutation_p'))
    tests.sort()
    adjusted, previous = {}, 0.
    for rank, (p, cid, field) in enumerate(tests):
        previous = max(previous, min(1., p * (len(tests) - rank)))
        adjusted[cid, field] = previous
    for r in aliases:
        for field in ('wilcoxon_p', 'paired_t_p'):
            raw = r['primary_cluster_paired_tests'].get(field)
            r['primary_cluster_paired_tests'][field + '_holm'] = (1. if r['identical_predictions'] and raw is not None
                                                               else adjusted.get((r['comparison_id'], field)))
        if 'auc_paired_cluster_permutation_p' in r:
            raw = r['auc_paired_cluster_permutation_p']
            r['auc_paired_cluster_permutation_p_holm'] = (None if raw is None else 1. if r['identical_predictions'] else
                adjusted.get((r['comparison_id'], 'auc_paired_cluster_permutation_p')))
    return {'tests': len(tests), 'family': 'all declared cohorts, targets, unique contrasts and test types',
            'identical_prediction_aliases_deduplicated': True}


def score(args):
    from .pipeline import config, manifest, labels, runtime_repair_info
    from final_v7_statistics import paired, check_math
    from publication_metrics import measures
    c, context = config()
    lock_path = OUT / 'all_predictions_frozen.json'
    lock = read(lock_path)
    if lock['context'] != context or lock['policy_sha256'] != sha(OUT / 'policy_frozen.json'):
        raise ValueError('Scoring before complete frozen predictions is forbidden.')
    if lock.get('runtime_repair') != runtime_repair_info():
        raise ValueError('Runtime repair provenance differs from the prediction lock.')
    verify(lock['artifacts'], progress=True)
    check_math()
    datasets = manifest()
    scoring_context = key({'prediction_lock': sha(lock_path), 'replicates': args.bootstrap, 'version': 'v9-score-1'})
    commit_path = OUT / 'score_commit.json'
    if commit_path.exists():
        commit = read(commit_path)
        if commit['context'] != scoring_context:
            raise ValueError('Existing scoring has a different context.')
        verify(commit['artifacts'])
        print('[cache] Completed V9 statistics reused.', flush=True)
        return
    stage = OUT / 'statistics'
    stage.mkdir(parents=True, exist_ok=True)
    score_protocol = {'context': scoring_context, 'bootstrap': args.bootstrap, 'seed': 92026,
        'comparison_plan': ['every method versus LLM-Prop', 'V9 router versus validation-best fixed',
                            'V9 router versus static ensemble', 'V9 router versus Structured'],
        'CI': 'pointwise paired reduced-visible-composition cluster bootstrap',
        'paired_tests': 'cluster-mean absolute/Brier loss Wilcoxon and paired-t; AUC group-swap permutation',
        'multiplicity': 'one Holm family over unique nonidentical contrasts/test types',
        'no_test_row_dropping_or_refitting': True, 'retrospective': True}
    save(OUT / 'scoring_protocol.json', score_protocol)
    save(OUT / 'evaluation_labels_opened.json', {'prediction_lock_sha256': sha(lock_path),
         'scoring_context': scoring_context, 'all_predictions_locked_before_access': True})
    policy = read(OUT / 'policy_frozen.json')
    v8_lock = read(ROOT / 'v8_true_router/artifacts/evaluation_predictions/all_predictions_frozen.json')
    v7_archive = ROOT / 'v8_true_router/history/v7_snapshot'
    v7_receipt = read(ROOT / 'v8_true_router/artifacts/v7_archive.json')
    cohorts, reference_hashes = {}, {}
    for index, (name, spec) in enumerate(lock['cohorts'].items()):
        if sha(spec['labels']) != spec['label_sha256_before_access']:
            raise ValueError('True target source changed after prediction lock.')
        packet = checked_npz(OUT / 'predictions' / (name + '.npz'), context)
        truth = labels(datasets[name], packet['ids'].tolist(), spec['properties'])
        v8_path = ROOT / 'v8_true_router/artifacts/evaluation_predictions' / (name + '_predictions.npz')
        if sha(v8_path) != v8_lock['artifacts'][str(v8_path)]:
            raise ValueError('Historical V8 predictions changed.')
        with np.load(v8_path, allow_pickle=False) as z:
            if z['ids'].astype(str).tolist() != packet['ids'].astype(str).tolist():
                raise ValueError('V8 comparison identities differ.')
            old8 = {p: z[p + '_selected'].astype(float) for p in spec['properties']}
        relative = 'results/real_research/final_complete_v7/predictions/' + name + '.csv'
        v7_path = v7_archive / relative
        if sha(v7_path) != v7_receipt['sha256'][relative]:
            raise ValueError('Historical V7 predictions changed.')
        v7 = pd.read_csv(v7_path, usecols=['material_id', *['V7_Router::' + p for p in spec['properties']]],
                         dtype={'material_id': str}, keep_default_na=False).set_index('material_id').loc[packet['ids']]
        reference_hashes[str(v8_path)], reference_hashes[str(v7_path)] = sha(v8_path), sha(v7_path)
        report = {'rows': spec['rows'], 'routing': spec['routing'], 'properties': {}}
        for prop in spec['properties']:
            y = truth[prop]
            predictions = packet[prop + '_experts']
            methods = {e: predictions[:, j] for j, e in enumerate(EXPERTS)}
            methods.update({'best_fixed': packet[prop + '_best_fixed'], 'static_ensemble': packet[prop + '_static'],
                            'V9_router': packet[prop + '_router'], 'V8_structure_scaled': old8[prop],
                            'V7_structure_scaled': numeric(v7['V7_Router::' + prop])})
            if any(not np.isfinite(p).all() or p.shape != y.shape for p in methods.values()):
                raise ValueError('Every fixed row needs real finite paired predictions.')
            classification = prop == 'is_gap_direct'
            if classification and any(np.any((p < 0) | (p > 1)) for p in methods.values()):
                raise ValueError('Invalid binary probability.')

            def contrast(base, candidate):
                a, b = methods[base], methods[candidate]
                cid = key({'context': scoring_context, 'cohort': name, 'target': prop,
                           'base': key(a.tolist()), 'candidate': key(b.tolist())})
                path = stage / (cid + '.json')
                if path.exists():
                    envelope = read(path)
                    result = envelope['result']
                    if key(result) != envelope['sha256'] or result['comparison_id'] != cid:
                        raise ValueError('Statistical checkpoint checksum failed.')
                else:
                    if len(set(packet['groups'])) < 2:
                        raise ValueError('Insufficient visible composition clusters for honest cluster statistics.')
                    result = paired(y, a, b, packet['groups'], classification=classification,
                                    replicates=args.bootstrap, seed=92026 + index)
                    result['comparison_id'] = cid
                    result['identical_predictions'] = bool(np.array_equal(a, b))
                    if classification:
                        base_brier = result['baseline']['Brier']
                        result['brier_gain_percent'] = 100 * (base_brier - result['challenger']['Brier']) / base_brier if base_brier > 0 else None
                    result['statistical_note'] = 'Paired tests concern cluster-mean absolute/Brier loss; not RMSE or R2. Small p can mean deterioration.'
                    save(path, {'result': result, 'sha256': key(result)})
                return copy.deepcopy(result)

            pairs = {m: contrast('llmprop', m) for m in tqdm([m for m in methods if m != 'llmprop'], desc=name + '/' + prop + ' CI/tests')}
            contrasts = {base: contrast(base, 'V9_router') for base in ('best_fixed', 'static_ensemble', 'structured')}
            report['properties'][prop] = {'metrics': {m: measures(y, p, classification) for m, p in methods.items()},
                'vs_llmprop': pairs, 'contrasts': contrasts, 'rows': len(y), 'rows_dropped': 0,
                'best_fixed_selected_on': 'validation_only', 'best_fixed_name': policy['policies'][prop]['best_fixed_control']}
        cohorts[name] = report
    family = correct(cohorts)
    evaluation = {'status': 'completed_retrospective_equal_query_evaluation', 'version': 'v9-pure-equal-1',
        'prediction_lock_sha256': sha(lock_path), 'policy_sha256': sha(OUT / 'policy_frozen.json'),
        'runtime_repair': runtime_repair_info(),
        'cohorts': cohorts, 'holm': family, 'bootstrap': args.bootstrap, 'independent_confirmation_claimed': False,
        'main_label': 'Eşit Girdili Saf Metin RAG-Router (Ana Model)',
        'legacy_label': 'CIF atom-ölçekli referanslar (Structure-Scaled Ablation; matematiksel üst sınır değildir)',
        'baseline_token_compatibility': {name:{'token_identical_cache_rows':spec.get('legacy_token_identical_rows'),
                                              'frozen_weight_refresh_rows':spec.get('llmprop_refresh_required_rows')}
                                         for name,spec in datasets.items() if spec['role'] != 'train'},
        'fairness': {'same_query_information': True, 'physical_query_metadata_used': False,
                     'new_masked_only_hyde': True, 'hybrid_is_BM25_plus_dense': True,
                     'three_targets_are_per_crystal_selection': True,
                     'formula_source': 'reduced ratios derivable from the common visible text only',
                     'same_pretraining_or_compute_budget_claimed': False},
        'notes': ['All query features are deterministic functions of the common masked visible window; measurement regexes run BEFORE stopword removal.',
                  'Official cached LLM-Prop outputs are reused only after exact T5 input-ID equality; changed rows are re-inferred with the same frozen weights and normalization.',
                  'No LLM-Prop fine-tuning is performed. Changed masking can shift the input distribution of shipped pretrained weights.',
                  'Graph means Element-Motif graph; no community GraphRAG claim.',
                  'RAG legitimately reads TRAIN target evidence; query ground truth is closed until final prediction lock.',
                  'Shipped LLM-Prop weights are not retrained; identical model capacity/pretraining is not claimed.',
                  'Previously exposed MP/JARVIS cohorts are retrospective for V9.',
                  'Unknown visible formulas share a conservative unknown composition cluster.',
                  'No target-specific improvement is forced; selecting LLM-Prop everywhere counts as no routing gain.',
                  'Legacy scaled outputs use extra information and are not fair-query baselines or guaranteed upper bounds.',
                  'Pointwise CI95; Wilcoxon symmetry and independent-cluster assumptions apply.']}
    save(OUT / 'evaluation.json', evaluation)
    rows, text = [], ['# V9 — Eşit Girdili Saf Metin RAG-Router', '',
                      'Retrospektif değerlendirme; V7/V8 ek girdili ablation, matematiksel üst sınır değil.', '',
                      '| Küme | Hedef | LLM-Prop | V9 | Hata azalması % | Holm-W p |', '|---|---|---:|---:|---:|---:|']
    latex = [r'\begin{tabular}{llrrr}', r'\hline', r'Cohort & Target & LLM-Prop & V9 & Gain (\%) \\', r'\hline']
    def f(x):
        return 'N/A' if x is None else f'{x:.6g}'
    for name, c2 in cohorts.items():
        for prop, p in c2['properties'].items():
            metric = 'Brier' if prop == 'is_gap_direct' else 'MAE'
            pair = p['vs_llmprop']['V9_router']
            gain = pair.get('brier_gain_percent') if prop == 'is_gap_direct' else pair['gain_percent']
            a, b = p['metrics']['llmprop'][metric], p['metrics']['V9_router'][metric]
            w = pair['primary_cluster_paired_tests'].get('wilcoxon_p_holm')
            text.append(f'| {name} | {prop} ({metric}) | {f(a)} | {f(b)} | {f(gain)} | {f(w)} |')
            n, t = name.replace('_', r'\_'), prop.replace('_', r'\_')
            latex.append(f'{n} & {t} & {f(a)} & {f(b)} & {f(gain)} ' + r'\\')
            for method, metrics in p['metrics'].items():
                rows.append({'cohort': name, 'target': prop, 'n': p['rows'], 'method': method, **metrics})
    text += ['', 'Sınıflama kazanımı Brier azalmasıdır; ROC-AUC yüzdesi değildir. Negatif değer kötüleşmedir.', '',
             'Her uzman, sabit kontroller, üç hedefte router kararları, tüm CI95 ve testler evaluation.json içindedir.', '',
             'V9 sayılarının V8 kadar iyi olması beklenmez veya zorlanmaz. Geometri avantajı kaldırılmıştır.', '']
    latex += [r'\hline', r'\end{tabular}', '% Retrospective; classification gain is Brier reduction.']
    (OUT / 'RESULTS.md').write_text('\n'.join(text), encoding='utf-8')
    (OUT / 'results.tex').write_text('\n'.join(latex), encoding='utf-8')
    pd.DataFrame(rows).to_csv(OUT / 'all_methods.csv', index=False)
    verify(lock['artifacts'])
    verify(reference_hashes)
    verify(read(HOME / 'historical_registration.json')['sha256'])
    for spec in lock['cohorts'].values():
        if sha(spec['labels']) != spec['label_sha256_before_access']:
            raise ValueError('True targets changed during scoring.')
    artifacts = {str(OUT / p): sha(OUT / p) for p in ('evaluation.json', 'RESULTS.md', 'results.tex', 'all_methods.csv')}
    save(commit_path, {'context': scoring_context, 'prediction_lock_sha256': sha(lock_path), 'artifacts': artifacts})
    print('\n'.join(text[:20]), flush=True)
    print('[complete] ' + str(OUT / 'evaluation.json'), flush=True)
