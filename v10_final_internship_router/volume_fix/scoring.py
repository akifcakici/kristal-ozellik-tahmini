"""Read evaluation labels only against the complete prediction lock."""
import csv

import numpy as np

from publication_metrics import measures, _paired_tests
from v9_pure_equal_router.common import EXPERTS, TARGETS, checked_npz, key, read, save, sha, verify
from ..router import loss

METHODS = (*EXPERTS, 'best_fixed', 'static_ensemble', 'v10_router')
DISPLAY = ('LLM-Prop', 'Vector', 'Hybrid', 'Graph', 'HyDE', 'Structured', 'Best Fixed', 'Static Ens.', 'V10 Router')
COHORTS = {'mp_standard': 'MP Standard', 'mp_composition_ood': 'MP OOD',
           'mp_structural_stress': 'MP Stress', 'jarvis_standard': 'JARVIS Standard',
           'jarvis_composition_ood': 'JARVIS OOD', 'jarvis_structural_stress': 'JARVIS Stress'}


def paired(y, base, router, groups, target, seed):
    diff = loss(y, base, target) - loss(y, router, target)
    _, group = np.unique(groups, return_inverse=True)
    sizes = np.bincount(group)
    sums = np.bincount(group, weights=diff)
    tests = _paired_tests(sums / sizes)
    interval = None
    if len(sizes) > 1:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(8):
            count = rng.multinomial(len(sizes), np.full(len(sizes), 1 / len(sizes)), size=128)
            draws.extend(((count @ sums) / (count @ sizes)).tolist())
        interval = np.quantile(draws, [.025, .975]).tolist()
    mean_base = float(loss(y, base, target).mean())
    return {'primary_loss_reduction': float(diff.mean()),
            'gain_percent': 100 * float(diff.mean()) / mean_base if mean_base > 0 else None,
            'cluster_bootstrap_ci95_loss_reduction': interval,
            'bootstrap_replicates': 1024 if interval is not None else 0,
            'cluster_paired_tests': tests, 'identical_predictions': bool(np.array_equal(base, router))}


def correct(family):
    tests = []
    for cid, result in family.items():
        for field in ('wilcoxon_p', 'paired_t_p'):
            p = result['cluster_paired_tests'][field]
            if p is not None and not result['identical_predictions']:
                tests.append((p, cid, field))
    tests.sort()
    previous = 0.
    for i, (p, cid, field) in enumerate(tests):
        previous = max(previous, min(1., p * (len(tests) - i)))
        family[cid]['cluster_paired_tests'][field + '_holm'] = previous
    for result in family.values():
        t = result['cluster_paired_tests']
        for field in ('wilcoxon_p', 'paired_t_p'):
            t.setdefault(field + '_holm', t[field] if result['identical_predictions'] else None)
    return len(tests)


def table(rows):
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    return '\n'.join('  '.join(str(v).ljust(w) for v, w in zip(row, widths)).rstrip() for row in rows)


def fmt(value):
    return 'N/A' if value is None else f'{value:.6g}'


def score(out, ctx, frozen, load_targets, electronic):
    lock_path = out / 'all_predictions_frozen.json'
    lock_sha = sha(lock_path)
    if read(lock_path) != frozen or frozen['context'] != ctx or frozen['evaluation_labels_opened'] is not False:
        raise ValueError('Evaluation labels require the complete, verified V10 prediction lock.')
    verify(frozen['artifacts'])
    for spec in frozen['cohorts'].values():
        if sha(spec['labels']) != spec['label_sha256']:
            raise ValueError('Evaluation target file differs from the V9 frozen cohort.')
    access = out / 'evaluation_labels_opened.json'
    marker = {'prediction_lock_sha256': lock_sha, 'context': ctx, 'fit_after_access': False}
    if access.exists() and read(access) != marker:
        raise ValueError('Existing label access marker belongs to a different prediction lock.')
    save(access, marker)
    policy = read(out / 'policy_frozen.json')
    prep = read(out / 'prepared/complete.json')
    print('[score] Read fixed evaluation labels; no refit.', flush=True)
    results, family, flat = {}, {}, []
    header = ['Cohort', 'Target / metric', 'N', *DISPLAY]
    rows = [header]
    routes = [['Cohort', 'Target', *DISPLAY[:6]]]
    top_k_included = [['Cohort', 'Target', *DISPLAY[:6]]]
    comparisons = [['Cohort', 'Target', 'Compared to', 'Gain %', 'Holm W p', 'Holm t p']]
    for ci, (name, spec) in enumerate(frozen['cohorts'].items()):
        path = out / 'predictions' / (name + '.npz')
        b = checked_npz(path, ctx)
        if len(b['ids']) != spec['rows']:
            raise ValueError('Prediction lock row count differs.')
        truth = load_targets(spec['labels'], b['ids'], ['volume'])
        result = {'rows': spec['rows'], 'regimes': spec['regimes'], 'properties': {}}
        for target in TARGETS:
            cohort = COHORTS[name]
            classification = target == 'is_gap_direct'
            primary = 'Brier' if classification else 'MAE'
            if target != 'volume' and target in spec['properties']:
                previous = electronic['cohorts'][name]['properties'][target]
                result['properties'][target] = previous
                metrics = previous['metrics']
                for metric in (primary, 'ROC_AUC') if classification else (primary,):
                    rows.append([cohort, target+' / '+metric, len(b['ids']), *[fmt(metrics[m][metric]) for m in METHODS]])
                routes.append([cohort,target,*[previous['routing']['top_expert_count'][m] for m in EXPERTS]])
                top_k_included.append([cohort,target,*[previous['routing']['included_count'][m] for m in EXPERTS]])
                for method, values in metrics.items():
                    flat.append({'cohort':name,'target':target,'n':len(b['ids']),'method':method,**values})
                continue
            if target not in truth:
                reason = 'No registered JARVIS targets or matching V9 LLM-Prop/expert cache for this target.'
                result['properties'][target] = {'status': 'unavailable', 'reason': reason}
                rows.append([cohort, target + ' / ' + primary, '-', *(['N/A'] * len(METHODS))])
                if classification:
                    rows.append([cohort, target + ' / AUC', '-', *(['N/A'] * len(METHODS))])
                continue
            methods = {arm: b[target + '_experts'][:, i] for i, arm in enumerate(EXPERTS)}
            methods.update({'best_fixed': b[target + '_fixed'], 'static_ensemble': b[target + '_static'],
                            'v10_router': b[target + '_router']})
            if target == 'volume':
                methods['global_train_calibration'] = b['global_calibration']
            y = truth[target]
            if any(p.shape != y.shape or not np.isfinite(p).all() or
                   (classification and (np.any(p < 0) or np.any(p > 1))) for p in methods.values()):
                raise ValueError('Invalid prediction; no scored rows dropped.')
            metrics = {k: measures(y, p, classification) for k, p in methods.items()}
            wt = b[target + '_weights']
            top = np.bincount(b[target + '_routes'], minlength=len(EXPERTS))
            active = (wt > 0).sum(axis=0)
            if (wt.shape != (len(y), len(EXPERTS)) or np.any(wt < 0) or not np.allclose(wt.sum(axis=1), 1.) or
                    np.any((wt > 0).sum(axis=1) < 1) or top.sum() != len(y)):
                raise ValueError('Invalid route accounting.')
            routing = {'top_expert_count': dict(zip(EXPERTS, top.tolist())),
                       'included_count': dict(zip(EXPERTS, active.tolist())),
                       'mean_weight': dict(zip(EXPERTS, wt.mean(axis=0).tolist()))}
            router = methods['v10_router']
            contrasts = {}
            controls = ['llmprop', 'best_fixed', 'static_ensemble']
            if target == 'volume':
                controls.append('global_train_calibration')
            for base in controls:
                cid = key({'cohort': name, 'target': target, 'baseline': methods[base].tolist()})
                if cid not in family:
                    family[cid] = paired(y, methods[base], router, b['groups'], target, 92026 + ci)
                contrasts[base] = family[cid]
            result['properties'][target] = {'status': 'scored', 'n': len(y), 'metrics': metrics, 'routing': routing,
                                             'best_fixed_expert': policy['targets'][target]['best_fixed'],
                                             'contrasts_v10': contrasts, 'primary_metric': primary}
            rows.append([cohort, target + ' / ' + primary, len(y), *[fmt(metrics[m][primary]) for m in METHODS]])
            if classification:
                rows.append([cohort, target + ' / AUC', len(y), *[fmt(metrics[m]['ROC_AUC']) for m in METHODS]])
            routes.append([cohort, target, *top.tolist()])
            top_k_included.append([cohort, target, *active.tolist()])
            for method, values in metrics.items():
                flat.append({'cohort': name, 'target': target, 'n': len(y), 'method': method, **values})
        results[name] = result
    tested = correct(family)
    for name, report in results.items():
        for p, prop in report['properties'].items():
            for base, c in (prop.get('contrasts_v10', {}).items() if p == 'volume' else ()):
                t = c['cluster_paired_tests']
                comparisons.append([COHORTS[name], p, base, fmt(c['gain_percent']),
                                    fmt(t['wilcoxon_p_holm']), fmt(t['paired_t_p_holm'])])
    result = {'status': 'completed_retrospective', 'prediction_lock_sha256': lock_sha,
              'policy_sha256': sha(out / 'policy_frozen.json'), 'cohorts': results,
              'train_volume_calibration': prep['train_volume_calibration'], 'preparation_audit': prep['cohorts'],
              'evaluation_design': frozen['design'], 'holm_tests': tested, 'holm_scope': 'new volume contrasts only; electronic metrics and adjusted p-values copied unchanged',
              'statistics': 'Composition-cluster paired Wilcoxon/t on primary loss. Row-weighted cluster bootstrap CI. AUC descriptive.',
              'notes': ['Same V9 masked query information; no CIF fields, no cell count, no geometry scaling.',
                        'Volume residual heads are LLM-Prop-anchored calibrations, not standalone predictors.',
                        'Band-gap/direct use genuine TRAIN neighbors; no official TRAIN residual cache for these targets.',
                        'Best Fixed is selected on validation only. No post-hoc best expert as a selection policy.',
                        'Gain is loss reduction, not ROC-AUC increase. A small p-value can indicate deterioration.',
                        'No new Qwen/LLM-Prop/encoder inference, PDF, or claim of independent confirmation.']}
    save(out / 'evaluation.json', result)
    names = ['cohort', 'target', 'n', 'method', 'MAE', 'RMSE', 'R2', 'MedAE', 'Brier', 'ROC_AUC', 'LogLoss']
    with (out / 'all_methods.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(flat)
    output = '\n\n'.join([
        'V10 Volume Fix | Retrospective equal-input evaluation | MAE/Brier: lower is better; AUC: higher is better.',
        table(rows), 'Primary expert per crystal (one vote each):\n' + table(routes),
        'Included in top-k (a crystal can count for multiple experts):\n' + table(top_k_included),
        'Paired V10 contrasts | positive gain is lower loss | Holm across new volume tests only:\n' + table(comparisons),
        'Best Fixed experts: ' + ', '.join(p + '=' + d['best_fixed'] for p, d in policy['targets'].items()),
        'N/A: JARVIS has volume only in the registered V9 benchmark.',
        'Full metrics, confidence intervals, routes and calibration coverage: ' + str(out / 'evaluation.json')])
    (out / 'terminal_table.txt').write_text(output + '\n', encoding='utf-8')
    if sha(lock_path) != lock_sha:
        raise ValueError('Prediction lock changed during scoring.')
    verify(frozen['artifacts'])
    for spec in frozen['cohorts'].values():
        if sha(spec['labels']) != spec['label_sha256']:
            raise ValueError('Target file changed during scoring.')
    outputs = ('evaluation.json', 'all_methods.csv', 'terminal_table.txt')
    save(out / 'score_commit.json', {'context': ctx, 'prediction_lock_sha256': lock_sha,
                                    'artifacts': {str(out / p): sha(out / p) for p in outputs}})
    print(output, flush=True)
