"""Cache-only, target-specific V7. Executed by the user, never on import.

No structure matching, embedding generation, acquisition or LLM inference.
All model/rule selection uses the existing 566/282 development rows only.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
from filelock import FileLock
from threadpoolctl import threadpool_limits
from tqdm import tqdm

import fair_router_v6 as old
from physics_volume_features import symmetry_features
from textedge_router.composition import fractional_composition
from textedge_router.structured_predictor import ELEMENTS
from textedge_router.split_keys import composition_key
from final_v7_statistics import paired, check_math

ROOT, BASE = old.ROOT, old.RESEARCH / 'fair_router_v6'
DEFAULT = old.RESEARCH / 'final_complete_v7'
VERSION = 'target-specific-cache-only-v7.0'
METHODS = ('LLM_Prop', 'matched_no_rag_control', 'V7_Router')
FAMILIES = {'matched_no_rag_control': 'matched_no_rag', 'V7_Router': 'full'}
ALPHAS = (10., 100., 1000., 10000.)
KS = (4, 8, 16, 32)
save, array, csv, sha = old.save, old.array, old.csv, old.sha256


def old_data(key):
    path = BASE / ('label_repair_features' if key in ('validation', 'guard') else 'features') / f'{key}.npz'
    return array(path)


def element_table():
    from pymatgen.core import Element
    values = []
    for symbol in ELEMENTS:
        element = Element(symbol)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            en = element.X
        number = lambda v: np.nan if v is None else float(v)
        values.append([number(en), number(element.group),
            number(element.row), number(element.Z), float(element.is_metal),
            float(not element.is_metal and not element.is_metalloid),
            float(element.is_transition_metal), float(element.is_metalloid)])
    return np.asarray(values, float)


def electronic_summary(fractions, table):
    parts, names = [], []
    for j, name in enumerate(('pauling', 'group', 'period', 'atomic_number')):
        present = np.isfinite(table[:, j])
        x = np.where(present, table[:, j], 0.)
        mass = fractions[:, present].sum(axis=1)
        mean = np.divide(fractions @ x, mass, out=np.zeros(len(fractions)), where=mass > 0)
        variance = np.divide(fractions @ (x * x), mass, out=np.zeros(len(fractions)), where=mass > 0) - mean * mean
        low = np.min(np.where((fractions > 0) & present, x, np.inf), axis=1)
        high = np.max(np.where((fractions > 0) & present, x, -np.inf), axis=1)
        low, high = np.where(mass > 0, low, 0.), np.where(mass > 0, high, 0.)
        parts.extend((mean, np.sqrt(np.maximum(0, variance)), high - low, 1 - mass))
        names.extend(name + '_' + suffix for suffix in ('mean', 'std', 'range', 'missing_fraction'))
    for j, name in enumerate(('metal_fraction', 'nonmetal_fraction', 'transition_metal_fraction', 'metalloid_fraction'), 4):
        parts.append(fractions @ table[:, j])
        names.append(name)
    return np.column_stack(parts), names


def prepare(out, bootstrap):
    path = out / 'protocol.json'
    if path.exists():
        protocol = old.read_json(path)
        if protocol['bootstrap'] != bootstrap or protocol['packages'] != old.packages():
            raise ValueError('Frozen V7 settings/runtime changed.')
        old.verify(protocol['sources'])
        return protocol
    prior = old.read_json(BASE / 'protocol.json')
    policy = old.read_json(BASE / 'policy_frozen.json')
    lock = old.read_json(BASE / 'all_predictions_frozen.json')
    commit = old.read_json(BASE / 'score_commit.json')
    if (sha(BASE / 'policy_frozen.json') != lock['policy_sha256'] or
            sha(BASE / 'evaluation.json') != commit['evaluation_sha256']):
        raise ValueError('Completed V6 records changed.')
    old.verify(prior['artifacts'])
    old.verify(policy['artifacts'])
    old.verify(lock['artifacts'])
    files = {Path(__file__), ROOT / 'final_v7_statistics.py', ROOT / 'final_v7_pdf.py',
        ROOT / 'run_final_complete_v7.ps1', ROOT / 'generate_final_pdf_report.py',
        ROOT / 'fair_router_v6.py', ROOT / 'physics_volume_features.py',
        ROOT / 'textedge_router/composition.py', ROOT / 'textedge_router/structured_predictor.py',
        ROOT / 'textedge_router/split_keys.py', ROOT / 'textedge_router/common.py', ROOT / 'publication_metrics.py',
        BASE / 'protocol.json', BASE / 'policy_frozen.json', BASE / 'all_predictions_frozen.json',
        BASE / 'score_commit.json', BASE / 'evaluation.json', BASE / 'structure_audit.json',
        BASE / 'development_label_repair.json', old.TRAIN, old.DEV / 'train_dense.npy',
        old.DEV / 'train_dense.npy.json', old.V4 / 'train_physics.npz'}
    for key, spec in prior['datasets'].items():
        files.add(BASE / ('label_repair_features' if key in ('validation', 'guard') else 'features') / f'{key}.npz')
        if spec['domain'] == 'development' or spec['domain'] == 'mp':
            files.update(Path(spec[k]) for k in ('inputs', 'neighbors', 'retrieval_query'))
        if spec['domain'] != 'development':
            files.add(BASE / 'predictions' / f'{key}.csv')
        files.add(Path(spec['labels']))
    for variant in FAMILIES.values():
        entry = policy['policies'][variant + '__volume']
        files.add(BASE / 'cv' / f'{variant}__volume_alpha{float(entry["alpha"])}.npz')
        files.add(Path(entry['model_path']))
    # Rendering has its own manifest: layout-only fixes must not refit models
    # or invalidate expensive immutable research caches.
    rendering_files = {ROOT / 'final_v7_pdf.py', ROOT / 'generate_final_pdf_report.py',
                       ROOT / 'run_final_complete_v7.ps1'}
    files.difference_update(rendering_files)
    print('[1/5] Freeze cache-only V7 sources; preserve V6 and all model/index caches.', flush=True)
    sources = {str(p.resolve()): sha(p) for p in tqdm(sorted(files), desc='V7 source fingerprints')}
    dense_manifest = old.read_json(old.DEV / 'train_dense.npy.json')
    if (not dense_manifest['complete'] or dense_manifest['sha256'] !=
            sources[str((old.DEV / 'train_dense.npy').resolve())]):
        raise ValueError('Existing dense training index does not match its completed manifest.')
    for split, expected in (('validation', 566), ('guard', 282)):
        if len(old_data(split)['ids']) != expected:
            raise ValueError('This V7 protocol requires the existing complete-case 566/282 development cohorts.')
    snapshot = element_table()
    protocol = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'datasets': prior['datasets'], 'sources': sources, 'packages': old.packages(),
        'rendering_sources_at_registration': {str(p): sha(p) for p in rendering_files},
        'rendering_provenance': 'separate current renderer/font/source hashes in pdf/manifest.json',
        'bootstrap': bootstrap, 'seed': 731, 'alphas': list(ALPHAS), 'top_k': list(KS),
        'element_table': [[None if not np.isfinite(v) else float(v) for v in row] for row in snapshot],
        'electronic_inputs': 'fractions, electronic element summaries, text-derived symmetry, identical cached query embedding, '
            'existing gap/direct baseline predictions; NO atom count, total volume, radius-cube or per-atom gap scaling',
        'neighbor_pool': 'deduplicated union of cached train-only Vector, element-composition and structural-HyDE neighbors',
        'electronic_neighbor_residual': 'real train property minus QUERY LLM-Prop baseline; '
            'train-neighbor LLM-Prop gap/direct predictions unavailable and never fabricated',
        'volume_safety': 'frozen V6 experts; choose correction clipping using validation OOF and guard only; '
            'at most 2% development MAE budget, minimize normalized development RMSE; Huber tie-break',
        'electronic_selection': 'validation grouped OOF shortlist; guard selection; baseline is always eligible',
        'evaluation_design': 'retrospective architecture comparison; iteration history disclosed once in report',
        'independent_confirmation_claimed': False, 'new_llm_embedding_or_structure_matching_calls': 0,
        'statistics': 'paired composition-cluster multinomial bootstrap, cluster score-swap AUC permutation, '
            'Holm across all declared tests; pointwise CI95'}
    save(path, protocol)
    return protocol


def build_features(out, protocol):
    table = np.asarray([[np.nan if v is None else v for v in row] for row in protocol['element_table']], float)
    with np.load(old.V4 / 'train_physics.npz', allow_pickle=False) as source:
        train_ids = source['ids'].astype(str)
        fractions = source['fractions']
        train_sg = source['space_group'].astype(str)
    index = {mid: i for i, mid in enumerate(train_ids)}
    labels = pd.read_csv(old.TRAIN, usecols=['material_id', 'band_gap', 'is_gap_direct'], keep_default_na=False)
    labels = labels.set_index('material_id').loc[train_ids]
    targets = {p: old.numeric(labels[p]).to_numpy(float) for p in ('band_gap', 'is_gap_direct')}
    vectors = np.load(old.DEV / 'train_dense.npy', mmap_mode='r')
    if vectors.shape[0] != len(train_ids):
        raise ValueError('Train identity/vector row mismatch.')
    if fractions.shape[1] != len(ELEMENTS):
        raise ValueError('Train element schema mismatch.')
    train_e, _ = electronic_summary(fractions, table)
    # Distance uses normalized element-only averages, never cell size/target values.
    columns, scales = [0, 4, 8, 12, 16, 18, 19], np.array([4., 18., 7., 118., 1., 1., 1.])
    for key, spec in protocol['datasets'].items():
        if spec['domain'] == 'jarvis':
            continue  # This cached JARVIS protocol has volume targets only.
        path = out / 'features' / f'{key}.npz'
        sidecar = Path(str(path) + '.json')
        if path.exists() and sidecar.exists():
            receipt = old.read_json(sidecar)
            if sha(path) != receipt['sha256'] or receipt['protocol_sha256'] != sha(out / 'protocol.json'):
                raise ValueError('Electronic feature cache changed: ' + key)
            continue
        data = old_data(key)
        ids = data['ids'].astype(str)
        if set(ids) & set(index):
            raise ValueError('Query ID in training corpus.')
        raw = csv(spec['inputs'], ['material_id', 'formula', 'description']).set_index('material_id')
        positions = raw.index.get_indexer(ids)
        if np.any(positions < 0):
            raise ValueError('Cached query ID absent from source.')
        rows = raw.loc[ids]
        query = np.load(spec['retrieval_query'], allow_pickle=False)[positions]
        compositions = [fractional_composition(f) for f in rows.formula]
        qf = np.array([[c.get(e, 0.) for e in ELEMENTS] for c in compositions])
        qe, enames = electronic_summary(qf, table)
        symmetry = [symmetry_features(t) for t in rows.description]
        common = np.column_stack((qf, qe, np.vstack([x[0] for x in symmetry]), query,
            data['base_band_gap'], logit(np.clip(data['base_is_gap_direct'], 1e-8, 1 - 1e-8))))
        names = (['fraction_' + e for e in ELEMENTS] + enames + ['symmetry_' + str(i) for i in range(24)] +
            ['query_embedding_' + str(i) for i in range(query.shape[1])] + ['baseline_band_gap', 'baseline_direct_logit'])
        saved = array(spec['neighbors'])
        pools = [saved[a + '_neighbor_ids'] if a + '_neighbor_ids' in saved else saved[a] for a in old.ARMS.values()]
        neighbor_rows = np.concatenate([a[positions].astype(str) for a in pools], axis=1)
        result = {'ids': ids, 'formula': data['formula'], 'common': common, 'common_names': np.asarray(names),
                  'base_band_gap': data['base_band_gap'], 'base_is_gap_direct': data['base_is_gap_direct']}
        for p in targets:
            result['rag_' + p] = np.zeros((len(ids), len(KS) * 5))
            for k in KS:
                for prefix in ('local_', 'spread_', 'coverage_'):
                    result[prefix + p + '_' + str(k)] = np.zeros(len(ids))
        for field in ('similarity', 'graph_affinity', 'spacegroup_fraction'):
            result[field] = np.zeros(len(ids))
        for row in tqdm(range(len(ids)), desc='Cached local electronic neighbors ' + key):
            donors = np.array(sorted({index[mid] for mid in neighbor_rows[row]}), int)
            if len(donors) < 32:
                raise ValueError('Incomplete real cached donor pool.')
            dense = np.clip(np.asarray(vectors[donors]) @ query[row], -1., 1.)
            graph = np.minimum(fractions[donors], qf[row]).sum(1) / np.maximum(
                np.maximum(fractions[donors], qf[row]).sum(1), 1e-12)
            electronic = np.exp(-np.linalg.norm((train_e[donors][:, columns] - qe[row, columns]) / scales, axis=1))
            sg = (train_sg[donors] == symmetry[row][1]) & (symmetry[row][1] != 'unknown')
            rank = .60 * dense + .25 * graph + .10 * electronic + .05 * sg
            order = np.lexsort((train_ids[donors], -rank))[:32]
            donors, rank = donors[order], rank[order]
            result['similarity'][row] = float(np.max(dense[order[:8]]))
            result['graph_affinity'][row] = float(np.mean(graph[order[:8]]))
            result['spacegroup_fraction'][row] = float(np.mean(sg[order[:8]]))
            for p, y in targets.items():
                for j, k in enumerate(KS):
                    values = y[donors[:k]]
                    valid = np.isfinite(values)
                    w = np.exp((rank[:k] - rank[0]) / .08) * valid
                    mu = float(w @ np.where(valid, values, 0.) / w.sum()) if w.sum() else 0.
                    spread = float(np.sqrt(w @ np.where(valid, (values - mu) ** 2, 0.) / w.sum())) if w.sum() else 0.
                    coverage = float(valid.mean())
                    result['local_' + p + '_' + str(k)][row] = mu
                    result['spread_' + p + '_' + str(k)][row] = spread
                    result['coverage_' + p + '_' + str(k)][row] = coverage
                    # Mean-minus-query-baseline is not a fabricated donor model residual.
                    result['rag_' + p][row, j * 5:j * 5 + 5] = [mu - data['base_' + p][row],
                        spread, coverage, result['similarity'][row], result['spacegroup_fraction'][row]]
        if not np.isfinite(common).all():
            raise ValueError('Nonfinite electronic descriptors.')
        old.npz(path, **result)
        save(sidecar, {'sha256': sha(path), 'protocol_sha256': sha(out / 'protocol.json'),
            'rows': len(ids), 'new_llm_or_embedding_calls': 0, 'missing_element_values': 'zero encoding plus explicit missing fraction'})


def development_labels(protocol, key, ids, prop):
    return old.labels(protocol['datasets'][key], ids, prop)


def v6_volume(key, method):
    data = old_data(key)
    base = data['base_volume']
    if key not in ('validation', 'guard'):
        frame = csv(BASE / 'predictions' / f'{key}.csv').set_index('material_id').loc[data['ids']]
        return base, pd.to_numeric(frame[FAMILIES[method] + '::volume'], errors='raise').to_numpy(float)
    entry = old.read_json(BASE / 'policy_frozen.json')['policies'][FAMILIES[method] + '__volume']
    if key == 'validation':
        proposal = array(BASE / 'cv' / f'{FAMILIES[method]}__volume_alpha{float(entry["alpha"])}.npz')['prediction']
        if len(proposal) != len(base):
            raise ValueError('V6 OOF/development complete-case order differs.')
    else:
        X, names = old.design(data, 'volume', FAMILIES[method])
        if names != entry['feature_names']:
            raise ValueError('Frozen V6 volume schema changed.')
        proposal = old.candidate(joblib.load(entry['model_path']), X, base, 'volume')
    return base, old.mix(base, proposal, 'volume', entry['weight'])


def volume_apply(base, original, rule):
    if rule['weight'] == 0:
        return base.copy()
    delta = original - base
    limit = np.full(len(base), rule['absolute_limit'])
    if rule['relative_limit'] is not None:
        limit = np.minimum(limit, rule['relative_limit'] * base)
    return np.maximum(1e-8, base + rule['weight'] * np.clip(delta, -limit, limit))


def volume_fit(out, protocol, method):
    vb, vp = v6_volume('validation', method)
    gb, gp = v6_volume('guard', method)
    vy = development_labels(protocol, 'validation', old_data('validation')['ids'], 'volume')
    gy = development_labels(protocol, 'guard', old_data('guard')['ids'], 'volume')
    mae = lambda y, p: float(np.mean(np.abs(y - p)))
    rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
    delta = max(1e-8, float(np.quantile(np.abs(vy - vb), .9)))
    huber = lambda y, p: float(np.mean(np.where(np.abs(y - p) <= delta, .5 * (y - p) ** 2,
                                               delta * (np.abs(y - p) - .5 * delta))))
    trials = []
    for quantile in (.80, .90, .95, 1.):
        limit = max(1e-8, float(np.quantile(np.abs(vp - vb), quantile)))
        for relative in (None, .25, .5, 1.):
            for weight in (0., .75, .9, 1.):
                rule = {'absolute_limit': limit, 'relative_limit': relative, 'weight': weight}
                v, g = volume_apply(vb, vp, rule), volume_apply(gb, gp, rule)
                safe = mae(vy, v) <= 1.02 * mae(vy, vp) + 1e-12 and mae(gy, g) <= 1.02 * mae(gy, gp) + 1e-12
                if safe:
                    risk = .5 * (rmse(vy, v) / max(rmse(vy, vp), 1e-8) + rmse(gy, g) / max(rmse(gy, gp), 1e-8))
                    trials.append({'rule': rule, 'risk': risk, 'guard_mae': mae(gy, g),
                        'guard_rmse': rmse(gy, g), 'guard_huber': huber(gy, g)})
    # The exact unmodified frozen V6 result is always an eligible candidate.
    trials.append({'rule': {'absolute_limit': float(max(np.max(np.abs(vp - vb)), np.max(np.abs(gp - gb)), 1.)),
                           'relative_limit': None, 'weight': 1., 'preserve_v6_exact': True},
                   'risk': 1., 'guard_mae': mae(gy, gp), 'guard_rmse': rmse(gy, gp), 'guard_huber': huber(gy, gp)})
    selected = min(trials, key=lambda t: (round(t['risk'], 12), round(t['guard_huber'], 10),
                                         round(t['guard_mae'], 10), not t['rule'].get('preserve_v6_exact', False)))
    save(out / 'trials' / f'{method}_volume.json', trials)
    return selected


def matrix(data, prop, method):
    return data['common'] if method == 'matched_no_rag_control' else np.column_stack((data['common'], data['rag_' + prop]))


def proposal(data, model, prop, method, source):
    if source.startswith('local_'):
        return data['local_' + prop + '_' + source.split('_')[-1]]
    return old.candidate(model, matrix(data, prop, method), data['base_' + prop], prop)


def electronic_apply(data, proposed, prop, method, rule):
    base = data['base_' + prop]
    if rule['weight'] == 0:
        return base.copy(), np.zeros(len(base), bool)
    active = np.abs(proposed - base) <= rule['disagreement_max']
    if method == 'V7_Router':
        k = str(rule['top_k'])
        active &= (data['similarity'] >= rule['similarity_min']) & (data['graph_affinity'] >= rule['graph_min'])
        active &= (data['spacegroup_fraction'] >= rule['spacegroup_min'])
        active &= (data['spread_' + prop + '_' + k] <= rule['spread_max']) & (data['coverage_' + prop + '_' + k] >= .75)
    result = base.copy()
    result[active] = (1 - rule['weight']) * base[active] + rule['weight'] * proposed[active]
    return result, active & (np.abs(result - base) > 1e-10)


def electronic_fit(out, protocol, method, prop):
    v, g = array(out / 'features/validation.npz'), array(out / 'features/guard.npz')
    y, gy = (development_labels(protocol, k, d['ids'], prop) for k, d in (('validation', v), ('guard', g)))
    X, G = matrix(v, prop, method), matrix(g, prop, method)
    groups = np.asarray([composition_key(f) for f in v['formula']])
    folds = list(GroupKFold(5).split(X, groups=groups))
    alphas = []
    for alpha in ALPHAS:
        path = out / 'cv' / f'{method}_{prop}_{alpha}.npz'
        state = array(path) if path.exists() else {}
        if state and str(state['protocol_sha256'].item()) != sha(out / 'protocol.json'):
            raise ValueError('Electronic OOF checkpoint belongs to another protocol.')
        predicted = state.get('prediction', np.zeros(len(y)))
        for fold, (tr, va) in enumerate(folds):
            if fold < int(state.get('completed', 0)):
                continue
            model = old.fit_target(old.estimator(prop, alpha), X[tr], y[tr], v['base_' + prop][tr], prop)
            predicted[va] = old.candidate(model, X[va], v['base_' + prop][va], prop)
            old.npz(path, prediction=predicted, completed=fold + 1, protocol_sha256=sha(out / 'protocol.json'))
        loss = float(log_loss(y, predicted, labels=[0, 1])) if prop == 'is_gap_direct' else float(np.mean(np.abs(y - predicted)))
        alphas.append((loss, -alpha, predicted.copy()))
    chosen = min(alphas, key=lambda a: (a[0], a[1]))
    alpha, oof = -chosen[1], chosen[2]
    model = old.fit_target(old.estimator(prop, alpha), X, y, v['base_' + prop], prop)
    model_path = out / 'models' / f'{method}_{prop}.joblib'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(model_path) + '.tmp')
    joblib.dump(model, temporary)
    temporary.replace(model_path)
    classification = prop == 'is_gap_direct'
    def quality(target, values, base):
        if classification:
            auc = float(roc_auc_score(target, values))
            brier = float(np.mean((target - values) ** 2))
            safe = auc >= float(roc_auc_score(target, base)) - 1e-12 and brier <= float(np.mean((target - base) ** 2)) + 1e-12
            return safe, 1 - auc, brier
        mae = float(np.mean(np.abs(target - values)))
        rmse = float(np.sqrt(np.mean((target - values) ** 2)))
        return (mae <= float(np.mean(np.abs(target - base))) + 1e-12 and
                rmse <= float(np.sqrt(np.mean((target - base) ** 2))) + 1e-12), mae, rmse
    sources = ['model'] + ([f'local_{k}' for k in KS] if method == 'V7_Router' else [])
    trials = []
    for source in sources:
        p = oof if source == 'model' else proposal(v, model, prop, method, source)
        gates = [(0., 0., 0., 1e12, 8)]
        if method == 'V7_Router':
            gates = [(max(.70, min(.995, float(np.quantile(v['similarity'], q)))), graph, sg,
                      float(np.quantile(v['spread_' + prop + '_' + str(k)], spread)), k)
                     for q in (.5, .75, .9) for graph in (.4, .7) for sg in (0., .25)
                     for spread in (.5, .8) for k in ([int(source.split('_')[-1])] if source.startswith('local_') else [8, 16])]
        for sim, graph, sg, spread, k in gates:
            for difference in ((.25, .5, 1., 2.) if not classification else (.1, .25, .5, 1.)):
                for weight in (.25, .5, .75, 1.):
                    rule = {'source': source, 'top_k': k, 'similarity_min': sim, 'graph_min': graph,
                        'spacegroup_min': sg, 'spread_max': spread, 'disagreement_max': difference, 'weight': weight}
                    values, active = electronic_apply(v, p, prop, method, rule)
                    safe, loss, tie = quality(y, values, v['base_' + prop])
                    if safe and active.sum() >= 10:
                        trials.append({'rule': rule, 'validation_loss': loss, 'tie': tie})
    trials.sort(key=lambda t: (t['validation_loss'], t['tie'], json.dumps(t['rule'], sort_keys=True)))
    baseline_rule = {'source': 'model', 'top_k': 8, 'similarity_min': 1., 'graph_min': 1.,
        'spacegroup_min': 1., 'spread_max': 0., 'disagreement_max': 0., 'weight': 0.}
    _, loss, tie = quality(gy, g['base_' + prop], g['base_' + prop])
    choices = [{'rule': baseline_rule, 'guard_loss': loss, 'tie': tie, 'guard_routed': 0}]
    for trial in trials[:12]:
        rule = trial['rule']
        p = proposal(g, model, prop, method, rule['source'])
        values, active = electronic_apply(g, p, prop, method, rule)
        safe, loss, tie = quality(gy, values, g['base_' + prop])
        if safe and active.sum() >= 8:
            choices.append({'rule': rule, 'guard_loss': loss, 'tie': tie, 'guard_routed': int(active.sum())})
    selected = min(choices, key=lambda t: (t['guard_loss'], t['tie'], t['rule']['weight']))
    save(out / 'trials' / f'{method}_{prop}.json', {'validation_shortlist': trials[:12], 'guard': choices})
    return {'alpha': alpha, 'model_path': str(model_path), 'rule': selected['rule'],
            'guard_routed': selected['guard_routed'], 'feature_count': X.shape[1]}


def fit(out, protocol):
    if (out / 'policy_frozen.json').exists():
        old.verify(old.read_json(out / 'policy_frozen.json')['artifacts'])
        return
    if (out / 'all_predictions_frozen.json').exists():
        raise ValueError('Do not refit after predictions.')
    build_features(out, protocol)
    print('[2/5] Target-specific experts; development labels only.', flush=True)
    policies = {}
    for method in FAMILIES:
        for prop in tqdm(old.PROPS, desc='V7 policy ' + method):
            checkpoint = out / 'policies' / f'{method}_{prop}.json'
            if checkpoint.exists():
                selected = old.read_json(checkpoint)
                if selected['protocol_sha256'] != sha(out / 'protocol.json'):
                    raise ValueError('Policy checkpoint belongs to another protocol.')
                if 'model_path' in selected and sha(selected['model_path']) != selected['model_sha256']:
                    raise ValueError('Electronic model checkpoint changed.')
            else:
                selected = volume_fit(out, protocol, method) if prop == 'volume' else electronic_fit(out, protocol, method, prop)
                selected['protocol_sha256'] = sha(out / 'protocol.json')
                if 'model_path' in selected:
                    selected['model_sha256'] = sha(selected['model_path'])
                save(checkpoint, selected)
            policies[method + '::' + prop] = selected
            print('[selected]', method, prop, selected['rule'], flush=True)
    files = [out / 'protocol.json', *sorted((out / 'models').glob('*')), *sorted((out / 'features').glob('*.npz')),
             *sorted((out / 'policies').glob('*')), *sorted((out / 'trials').glob('*'))]
    save(out / 'policy_frozen.json', {'version': VERSION, 'protocol_sha256': sha(out / 'protocol.json'),
        'policies': policies, 'artifacts': {str(p.resolve()): sha(p) for p in files},
        'fit_rows': {'validation': 566, 'guard': 282}, 'test_targets_used_for_selection': False})


def predict(out, protocol):
    policy = old.read_json(out / 'policy_frozen.json')
    old.verify(policy['artifacts'])
    if (out / 'all_predictions_frozen.json').exists():
        previous = old.read_json(out / 'all_predictions_frozen.json')
        if previous['policy_sha256'] != sha(out / 'policy_frozen.json'):
            raise ValueError('Prediction lock uses another policy.')
        old.verify(previous['artifacts'])
        return
    if (out / 'labels_opened.json').exists():
        raise ValueError('Prediction generation after target access is forbidden.')
    files, cohorts = {}, {}
    print('[3/5] Predict all fixed rows and lock before scoring.', flush=True)
    for key, spec in tqdm(protocol['datasets'].items(), desc='V7 prediction cohorts'):
        if spec['domain'] == 'development':
            continue
        data = old_data(key)
        frame = pd.DataFrame({'material_id': data['ids']})
        decisions = {}
        for prop in spec['properties']:
            frame['LLM_Prop::' + prop] = data['base_' + prop]
            for method in FAMILIES:
                entry = policy['policies'][method + '::' + prop]
                if prop == 'volume':
                    base, original = v6_volume(key, method)
                    values = original.copy() if entry['rule'].get('preserve_v6_exact') else volume_apply(base, original, entry['rule'])
                    active = np.abs(values - base) > 1e-10
                else:
                    electronic = array(out / 'features' / f'{key}.npz')
                    model = joblib.load(entry['model_path'])
                    p = proposal(electronic, model, prop, method, entry['rule']['source'])
                    values, active = electronic_apply(electronic, p, prop, method, entry['rule'])
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite locked prediction; no evaluation row dropping.')
                frame[method + '::' + prop] = values
                decisions[method + '::' + prop] = {'routed': int(active.sum()), 'rows': len(values)}
        path = out / 'predictions' / f'{key}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(str(path) + '.tmp')
        frame.to_csv(temporary, index=False)
        if path.exists() and sha(path) != sha(temporary):
            raise ValueError('Cached V7 prediction differs on resume.')
        temporary.replace(path)
        files[str(path.resolve())] = sha(path)
        cohorts[key] = {'rows': len(frame), 'decisions': decisions}
    save(out / 'all_predictions_frozen.json', {'version': VERSION, 'policy_sha256': sha(out / 'policy_frozen.json'),
        'artifacts': files, 'cohorts': cohorts, 'evaluation_targets_read_in_prediction_phase': False})


def score(out, protocol):
    lock = old.read_json(out / 'all_predictions_frozen.json')
    old.verify(lock['artifacts'])
    if lock['policy_sha256'] != sha(out / 'policy_frozen.json'):
        raise ValueError('Policy changed after prediction lock.')
    marker = {'prediction_lock_sha256': sha(out / 'all_predictions_frozen.json')}
    if (out / 'labels_opened.json').exists() and old.read_json(out / 'labels_opened.json') != marker:
        raise ValueError('Previously opened targets use another prediction lock.')
    save(out / 'labels_opened.json', marker)
    reports, all_stats = {}, []
    print('[4/5] Vectorized exact paired cluster statistics; per-contrast checkpoints.', flush=True)
    for key, record in lock['cohorts'].items():
        spec = protocol['datasets'][key]
        data = old_data(key)
        frame = csv(out / 'predictions' / f'{key}.csv').set_index('material_id').loc[data['ids']]
        groups = np.asarray([composition_key(f) for f in data['formula']])
        properties = {}
        for prop in spec['properties']:
            y = old.labels(spec, data['ids'], prop)
            ps = {m: pd.to_numeric(frame[m + '::' + prop], errors='raise').to_numpy(float) for m in METHODS}
            stats = {}
            for a, b in tqdm([('V7_Router', 'LLM_Prop'), ('matched_no_rag_control', 'LLM_Prop'),
                             ('V7_Router', 'matched_no_rag_control')], desc=key + ' ' + prop):
                name = a + '_vs_' + b
                path = out / 'statistics' / f'{key}_{prop}_{name}.json'
                identity = {'prediction_lock_sha256': sha(out / 'all_predictions_frozen.json'),
                            'replicates': protocol['bootstrap'], 'labels_sha256': sha(spec['labels'])}
                if path.exists():
                    prior = old.read_json(path)
                    if prior['identity'] != identity:
                        raise ValueError('Statistical cache identity differs.')
                    result = prior['result']
                else:
                    result = paired(y, ps[b], ps[a], groups, prop == 'is_gap_direct', protocol['bootstrap'], protocol['seed'])
                    save(path, {'identity': identity, 'result': result})
                stats[name] = result
                all_stats.append(result)
            properties[prop] = {'point_metrics': {m: old.measures(y, p, prop == 'is_gap_direct') for m, p in ps.items()},
                                'statistics': stats}
        reports[key] = {'rows': record['rows'], 'properties': properties, 'decisions': record['decisions']}
    rmse = reports['mp_standard']['properties']['volume']['point_metrics']['V7_Router']['RMSE']
    evaluation = {'version': VERSION, 'status': 'completed_retrospective_comparison', 'cohorts': reports,
        'holm_family_size': old.holm(all_stats), 'protocol_sha256': sha(out / 'protocol.json'),
        'policy_sha256': sha(out / 'policy_frozen.json'), 'prediction_lock_sha256': sha(out / 'all_predictions_frozen.json'),
        'volume_standard_rmse': {'actual': rmse, 'reference': 165.05, 'below_reference': rmse < 165.05,
                                 'reference_used_for_training_or_rule_selection': False},
        'independent_confirmation_claimed': False, 'structure_audit_reused': True,
        'new_llm_embedding_or_structure_matching_calls': 0}
    save(out / 'evaluation.json', evaluation)
    save(out / 'score_commit.json', {'evaluation_sha256': sha(out / 'evaluation.json'),
                                    'prediction_lock_sha256': evaluation['prediction_lock_sha256']})


def report(out):
    evaluation = old.read_json(out / 'evaluation.json')
    if sha(out / 'evaluation.json') != old.read_json(out / 'score_commit.json')['evaluation_sha256']:
        raise ValueError('Scoring provenance mismatch.')
    lines = ['# V7 - Özelliğe özgü uzmanlar ve eş-girdili karşılaştırma', '',
        'Hacimde V6 uzmanını koruyup geliştirme verisinde clipping koruması seçtim. Elektronik hedeflerde '
        'atom sayısı/hacim/radyus-küp ölçeklemesi kullanmadım. Aynı elektronik/simetri ve sorgu vektörlerini '
        'RAG’siz kontrole de verdim; yalnız router yerel eğitim komşularını ve komşu güven kapısını kullandı.', '',
        'V6 band-gap tahminini atom sayısıyla çarpmıyordu; ortak girdilerinde hacimle ilgili özellikler vardı. '
        'V7’de bu girdileri elektronik koldan çıkardım. Önceki sıfır ağırlığın tek nedenini bu girdilerin '
        'oluşturduğunu kanıtladığımı iddia etmedim.', '',
        'Yalnız 566 validation ve 282 guard kaydıyla model/kapı seçtim. Mimariyi önceki MP/JARVIS sonuçlarını '
        'gördükten sonra geliştirdiğim için bu karşılaştırmayı yeni bağımsız kör doğrulama diye sunmadım. '
        'Gevşetilmiş yapıdan türetilen girdilerle kaynak hücre özelliklerini kestirdim; bilinmeyen geometri '
        'keşfi iddia etmedim. Eş-girdili kontrol farkını komşu kanalının katkısına destek olarak yorumladım; '
        'kesin nedensellik veya bütün metriklerde üstünlük garantisi vermedim.', '',
        '| Küme | Hedef | Model | N | MAE/AUC | RMSE | R² | MedAE |', '|---|---|---|---:|---:|---:|---:|---:|']
    tex = [r'\begin{tabular}{lllrrrrr}', r'\hline', r'Cohort & Target & Model & N & MAE/AUC & RMSE & $R^2$ & MedAE \\', r'\hline']
    fmt = lambda x: '--' if x is None else f'{x:.6g}'
    for key, cohort in evaluation['cohorts'].items():
        for prop, value in cohort['properties'].items():
            for method, metrics in value['point_metrics'].items():
                row = [key, prop, method, str(cohort['rows']), fmt(metrics.get('MAE', metrics.get('ROC_AUC'))),
                       fmt(metrics.get('RMSE')), fmt(metrics.get('R2')), fmt(metrics.get('MedAE'))]
                lines.append('| ' + ' | '.join(row) + ' |')
                tex.append(' & '.join(v.replace('_', r'\_') for v in row) + r' \\')
    tex += [r'\hline', r'\end{tabular}']
    ci_tex = [r'\begin{tabular}{llllrr}', r'\hline',
              r'Cohort & Target & Model & Metric & CI low & CI high \\', r'\hline']
    stats_tex = [r'\begin{tabular}{lllrrrr}', r'\hline',
                 r'Cohort & Target & Contrast & Effect & Holm W $p$ & Holm $t$ $p$ & Holm AUC $p$ \\', r'\hline']
    lines += ['', '## Eş-girdili kontrole göre etki ve belirsizlik', '',
        '| Küme | Hedef | MAE kazanımı % / AUC farkı | Noktasal CI95 | Holm-W p | Holm-t p | Holm-AUC p |',
        '|---|---|---:|---|---:|---:|---:|']
    for key, cohort in evaluation['cohorts'].items():
        for prop, values in cohort['properties'].items():
            primary = values['statistics']['V7_Router_vs_matched_no_rag_control']
            classification = prop == 'is_gap_direct'
            effect = primary['gain_percent']
            interval = primary['gain_percent_ci95']
            if classification:
                a, b = primary['challenger']['ROC_AUC'], primary['baseline']['ROC_AUC']
                effect = None if a is None or b is None else a - b
                interval = primary['improvement_ci95']['ROC_AUC']
            tests = primary['primary_cluster_paired_tests']
            ci = '--' if interval is None else '[' + ', '.join(map(fmt, interval)) + ']'
            lines.append('| ' + ' | '.join([key, prop, fmt(effect), ci,
                fmt(tests.get('wilcoxon_p_holm')), fmt(tests.get('paired_t_p_holm')),
                fmt(primary.get('auc_paired_cluster_permutation_p_holm'))]) + ' |')
            for method in METHODS:
                pair = values['statistics']['matched_no_rag_control_vs_LLM_Prop' if method == 'matched_no_rag_control'
                                            else 'V7_Router_vs_LLM_Prop']
                intervals = pair['baseline_metric_ci95'] if method == 'LLM_Prop' else pair['metric_ci95']
                for metric, limits in intervals.items():
                    row = [key, prop, method, metric,
                           '--' if limits is None else fmt(limits[0]), '--' if limits is None else fmt(limits[1])]
                    ci_tex.append(' & '.join(s.replace('_', r'\_') for s in row) + r' \\')
            for name, stat in values['statistics'].items():
                t = stat['primary_cluster_paired_tests']
                a, b = stat['challenger'].get('ROC_AUC'), stat['baseline'].get('ROC_AUC')
                difference = (None if a is None or b is None else a - b) if classification else stat['gain_percent']
                row = [key, prop, name, fmt(difference), fmt(t.get('wilcoxon_p_holm')),
                       fmt(t.get('paired_t_p_holm')), fmt(stat.get('auc_paired_cluster_permutation_p_holm'))]
                stats_tex.append(' & '.join(s.replace('_', r'\_') for s in row) + r' \\')
    ci_tex += [r'\hline', r'\end{tabular}']
    stats_tex += [r'\hline', r'\end{tabular}']
    lines += ['', 'Komşu LLM-Prop band-gap/direct eğitim tahminleri mevcut olmadığından bunları '
        'uydurmadım. Yerel residual, gerçek komşu hedefi eksi sorgunun mevcut temel tahminidir. '
        'Yeni LLM, embedding, yapı eşleştirme veya indirme çalıştırmadım.', '',
        'Tüm CI95, Holm-Wilcoxon/paired-t ve AUC permutation sonuçlarını evaluation.json içine yazdım. '
        'Wilcoxon/t testleri sınıflandırmada Brier, regresyonda mutlak hata farklarını sınar; '
        'AUC farkı için ayrı permutation testi kullandım. Pozitif kazanım veya 165,05 Å³ RMSE '
        'eşiğine ulaşmayı seçim koşulu yapmadım.']
    body = '\n'.join(lines) + '\n'
    (out / 'FINAL_V7_REPORT.md').write_text(body, encoding='utf-8')
    (out / 'tables.tex').write_text('\n'.join(tex), encoding='utf-8')
    (out / 'confidence_intervals.tex').write_text('\n'.join(ci_tex), encoding='utf-8')
    (out / 'paired_statistics.tex').write_text('\n'.join(stats_tex), encoding='utf-8')
    advisor = ROOT / 'FRIDAY_ADVISOR_REPORT.md'
    if advisor.exists():
        original = advisor.read_text(encoding='utf-8')
        backup = out / 'FRIDAY_ADVISOR_REPORT_before_v7.md'
        if not backup.exists():
            backup.write_text(original, encoding='utf-8')
        advisor.write_text(body + '\nÖnceki danışman raporunu bu koşunun '
                           '`FRIDAY_ADVISOR_REPORT_before_v7.md` dosyasında korudum.\n', encoding='utf-8')
    print('[5/5 complete]', out / 'evaluation.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'fit', 'predict', 'score', 'report'), required=True)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    out = args.output.resolve()
    protected = (BASE, old.DEV, old.V3, old.V4, old.ADVISOR, old.MP, old.JARVIS,
                 ROOT / 'data', ROOT / 'external')
    if any(out == p or p in out.parents or out in p.parents for p in protected):
        raise ValueError('V7 needs a separate output folder.')
    if args.bootstrap < 200:
        raise ValueError('At least 200 predeclared replicates are required.')
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        protocol = prepare(out, args.bootstrap)
        if args.phase == 'prepare':
            check_math()
            print('[math] Weighted AUC/median and paired-swap checks passed.', flush=True)
        elif args.phase == 'fit':
            fit(out, protocol)
        elif args.phase == 'predict':
            predict(out, protocol)
        elif args.phase == 'score':
            score(out, protocol)
        else:
            report(out)


if __name__ == '__main__':
    main()
