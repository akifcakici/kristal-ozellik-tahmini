"""v4 physics-informed volume router; cache-only preparation and exploration.

Validation selects the log-relative expert with composition-grouped CV. Guard
selects the regime mixture and is explicitly development data. Previously
scored publication cohorts never select a parameter and are exploratory tests.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from physics_volume_runtime import (ROOT, DEV, V3, COHORTS, VERSION, Sources,
    digest, save, npz, frozen, verify, frame)
from textedge_router.common import read_json, sha256, numeric, PROPERTIES
from textedge_router.split_keys import composition_key
from publication_metrics import measures, paired_statistics, holm_adjust

DEFAULT_PUBLICATION = ROOT / 'results/real_research/publication_benchmark_mp_fresh'
DEFAULT_OUTPUT = ROOT / 'results/real_research/physics_v4'
ALPHAS = (1., 10., 100.)
LOG_LIMITS = tuple(float(np.log(value)) for value in (1.25, 1.5, 2.))


def dump(path, value):
    path = Path(path)
    temporary = Path(str(path) + '.tmp')
    joblib.dump(value, temporary)
    temporary.replace(path)


def verify_policy(output):
    policy = read_json(output / 'router_policy_frozen.json')
    verify(policy['artifacts'])
    source = read_json(output / 'source_manifest.json')
    if digest(source) != policy['source_signature']:
        raise ValueError('Frozen v4 source signature differs from its policy.')
    for package, version in source['packages'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError('V4 runtime package changed: ' + package)
    if policy['version'] != VERSION:
        raise ValueError('Unsupported v4 policy schema.')
    return policy


def legacy_guard(features):
    """Use the real frozen v3 expert; never call a language model."""
    with np.load(V3 / 'guard_meta.npz') as cache:
        if cache['material_ids'].astype(str).tolist() != features['ids'].tolist():
            raise ValueError('Guard meta/physics material order differs.')
        X = cache['X']
        nearest = cache['nearest']
    model = joblib.load(V3 / 'stacked_model.joblib')
    q = X[:, model['indices']]
    correction = model['estimator'].predict(q)
    if 'high_estimator' in model:
        weight = 1. / (1. + np.exp(-np.clip((X[:, 0] - model['cutoff']) / model['transition'], -30, 30)))
        correction = (1 - weight) * correction + weight * model['high_estimator'].predict(q)
    correction = np.clip(correction, *model['clip'])
    rule = read_json(V3 / 'router_policy_frozen.json')['rule']
    eligible = np.isfinite(correction) & (nearest >= rule['similarity_min']) & (np.abs(correction) >= rule['disagreement_min'])
    prediction = np.where(eligible, np.maximum(0, X[:, 0] + rule['weight'] * correction), X[:, 0])
    if not np.allclose(X[:, 0], features['base'], atol=1e-8, rtol=1e-10):
        raise ValueError('Frozen guard LLM-Prop baseline differs from the physics baseline.')
    return prediction


def dev_labels(split, ids):
    labels = frame(DEV / (split + '_labels.csv'), ('material_id', 'volume')).set_index('material_id')
    return pd.to_numeric(labels.loc[ids, 'volume'], errors='coerce').to_numpy(float)


def physics_prediction(model, features, limit):
    correction = np.clip(model.predict(features['X']), -limit, limit)
    proposal = features['base'] * np.exp(correction)
    return proposal, correction


def gate_mask(features, rule):
    # Regime thresholds depend on development INPUTS, never true test volumes.
    low_similarity = features['nearest'] < rule['similarity_max']
    large_cell = np.zeros(len(features['ids']), bool) if rule['atom_count_min'] is None else features['n_atoms'] >= rule['atom_count_min']
    disagreement = (np.zeros(len(features['ids']), bool) if rule['density_disagreement_min'] is None
                    else features['density_disagreement'] >= rule['density_disagreement_min'])
    protected = features['nearest'] >= rule['protect_similarity_min']
    return features['physics_valid'].astype(bool) & ~protected & (low_similarity | large_cell | disagreement)


def blend(v3, physics, features, rule):
    pred = np.asarray(v3, float).copy()
    active = gate_mask(features, rule) & np.isfinite(physics) & (physics > 0) & (v3 > 0)
    if rule['weight'] <= 0:
        return pred, np.zeros(len(pred), bool)
    # Relative/log interpolation preserves positivity and bounds corrections.
    log_ratio = np.log(physics[active] / v3[active])
    pred[active] = v3[active] * np.exp(rule['weight'] * np.clip(log_ratio, -rule['log_limit'], rule['log_limit']))
    return pred, active


def fit(sources):
    output = sources.output
    target = output / 'router_policy_frozen.json'
    if target.exists():
        policy = verify_policy(output)
        if policy['source_signature'] != sources.signature:
            raise ValueError('V4 source configuration differs from the frozen policy.')
        print('[cache] v4 expert and development-selected policy already frozen.', flush=True)
        return policy
    if (output / 'all_predictions_frozen.json').exists():
        raise ValueError('Cannot fit a missing v4 policy after evaluation predictions.')
    print('[2/5] Prepare real per-atom/radius features; cached vectors/Qwen stay read-only.', flush=True)
    validation = sources.features('validation')
    guard = sources.features('guard')
    if validation['names'].tolist() != guard['names'].tolist():
        raise ValueError('Validation/guard feature schema differs.')
    if set(validation['ids']) & set(guard['ids']):
        raise ValueError('Validation and guard IDs overlap.')
    y = dev_labels('validation', validation['ids'])
    gy = dev_labels('guard', guard['ids'])
    usable = np.isfinite(y) & (y > 0) & validation['physics_valid'].astype(bool) & (validation['base'] > 0)
    if usable.sum() < 30:
        raise ValueError('Insufficient real validation rows with verified atom counts for a physics expert.')
    groups = np.array([composition_key(formula) for formula in validation['formula']])
    if len(np.unique(groups[usable])) < 5:
        raise ValueError('At least five validation composition groups are required.')
    folds = list(GroupKFold(5).split(validation['X'][usable], y[usable], groups[usable]))
    indices = np.flatnonzero(usable)
    X, base = validation['X'], validation['base']
    trials, oof_by_alpha = [], {}
    print('[3/5] Validation-only grouped CV: learn log(true volume / cached baseline).', flush=True)
    for alpha in tqdm(ALPHAS, desc='v4 log-volume experts'):
        path = output / ('oof_alpha_' + str(alpha) + '.npz')
        correction = np.full(len(y), np.nan)
        completed = 0
        if path.exists():
            with np.load(path) as old:
                if str(old['source_signature'].item()) != sources.signature:
                    raise ValueError('V4 OOF checkpoint source changed.')
                correction, completed = old['correction'], int(old['completed'].item())
        for fold, (train, heldout) in enumerate(folds):
            if fold < completed:
                continue
            tr, va = indices[train], indices[heldout]
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(X[tr], np.log(y[tr] / base[tr]))
            correction[va] = model.predict(X[va])
            npz(path, correction=correction, completed=fold + 1, source_signature=sources.signature)
        oof_by_alpha[alpha] = correction
        for limit in LOG_LIMITS:
            prediction = base[usable] * np.exp(np.clip(correction[usable], -limit, limit))
            trials.append({'alpha': alpha, 'log_limit': limit,
                           'validation_oof_mae_angstrom3': float(np.mean(np.abs(y[usable] - prediction)))})
    # Selection is in Å³; log-space fitting does not redefine the error metric.
    trials.sort(key=lambda row: (row['validation_oof_mae_angstrom3'], -row['alpha'], row['log_limit']))
    selected = trials[0]
    model = make_pipeline(StandardScaler(), Ridge(alpha=selected['alpha']))
    model.fit(X[usable], np.log(y[usable] / base[usable]))
    model_path = output / 'log_volume_expert.joblib'
    dump(model_path, model)
    legacy = legacy_guard(guard)
    proposal, _ = physics_prediction(model, guard, selected['log_limit'])
    valid_guard = np.isfinite(gy) & np.isfinite(legacy)
    if not valid_guard.any():
        raise ValueError('No guard targets available for the declared development selection.')
    n_valid = validation['n_atoms'][validation['physics_valid'].astype(bool)]
    protect = float(np.quantile(validation['nearest'], .9))
    floors = [float(np.quantile(validation['nearest'], q)) for q in (.1, .25, .4)]
    sizes = [None, *[float(np.quantile(n_valid, q)) for q in (.75, .9)]]
    disagreement = [None, *[float(np.quantile(validation['density_disagreement'][usable], q)) for q in (.75, .9)]]
    # A fixed development-input stress weighting prevents selecting a different
    # labeled subset for each gate. Every eligible guard label remains scored.
    development_hard = ((guard['nearest'] < floors[1]) |
                        (guard['n_atoms'] >= float(np.quantile(n_valid, .75))))
    selection_weights = np.where(development_hard, 2., 1.)
    choices = []
    print('[4/5] Guard-only regime selection; guard is development, not an independent test.', flush=True)
    for floor in floors:
        for size in sizes:
            for delta in disagreement:
                for weight in (0., .25, .5, .75, 1.):
                    rule = {'similarity_max': floor, 'atom_count_min': size,
                            'density_disagreement_min': delta, 'protect_similarity_min': protect,
                            'weight': weight, 'log_limit': selected['log_limit']}
                    pred, routed = blend(legacy, proposal, guard, rule)
                    loss = np.abs(gy[valid_guard] - pred[valid_guard])
                    score = float(np.average(loss, weights=selection_weights[valid_guard]))
                    choices.append({'rule': rule, 'guard_weighted_mae': score,
                                    'guard_mae': float(np.mean(loss)), 'eligible_guard_rows': int(routed.sum()),
                                    'changed_guard_rows': int((np.abs(pred - legacy) > 1e-8).sum())})
    choices.sort(key=lambda row: (row['guard_weighted_mae'], row['rule']['weight'],
                                 json.dumps(row['rule'], sort_keys=True)))
    chosen = choices[0]
    save(output / 'development_trials.json', {'validation_trials': trials, 'guard_trials': choices,
        'guard_hard_case_weight': 2., 'selection_uses_publication_targets': False})
    code = [ROOT / name for name in ('physics_volume_features.py', 'physics_volume_runtime.py', 'physics_volume_router.py',
        'publication_metrics.py', 'textedge_router/composition.py', 'textedge_router/split_keys.py',
        'textedge_router/structured_predictor.py')]
    artifacts = [output / 'source_manifest.json', model_path, output / 'development_trials.json',
                 output / 'features/validation.npz', output / 'features/guard.npz',
                 DEV / 'validation_labels.csv', DEV / 'guard_labels.csv', *code]
    policy = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_signature': sources.signature, 'feature_names': validation['names'].tolist(),
        'model_path': str(model_path), 'validation_selection': selected, 'rule': chosen['rule'],
        'guard_selection': chosen, 'fit_rows': int(usable.sum()), 'fit_composition_groups': int(len(np.unique(groups[usable]))),
        'fitting': 'validation only, composition-grouped CV; no in-sample v3 validation prediction used',
        'gating': 'guard development only; high-similarity v3 branch preserved; zero physics weight was eligible',
        'evaluation_status': 'exploratory after previously observed publication outcomes',
        'test_labels_used_for_fit_or_selection': False, 'guard_is_independent_test': False,
        'exact_13_94_percent_preservation_guaranteed': False,
        'artifacts': {str(path.resolve()): sha256(path) for path in artifacts}}
    save(target, policy)
    print('[policy] Frozen v4: physics weight', chosen['rule']['weight'],
          'guard MAE', chosen['guard_mae'], 'guard changed rows', chosen['changed_guard_rows'], flush=True)
    return policy


def predict(sources, policy):
    output = sources.output
    lock = output / 'all_predictions_frozen.json'
    if lock.exists():
        verify(read_json(lock)['artifacts'])
        print('[cache] All v4 predictions already frozen.', flush=True)
        return
    model = joblib.load(policy['model_path'])
    artifacts = [output / 'router_policy_frozen.json']
    for split in COHORTS:
        path = output / (split + '_predictions.csv')
        manifest_path = Path(str(path) + '.json')
        if path.exists() and manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest['policy_sha256'] != sha256(output / 'router_policy_frozen.json') or manifest['sha256'] != sha256(path):
                raise ValueError('Committed v4 predictions changed.')
            artifacts += [path, manifest_path]
            continue
        features = sources.features(split)
        if features['names'].tolist() != policy['feature_names']:
            raise ValueError('V4 feature schema mismatch.')
        original_path = sources.publication / 'cohorts' / split / 'predictions.csv'
        original = pd.read_csv(original_path).set_index('material_id').loc[features['ids']]
        raw_columns = ['material_id', *['LLM_Prop::' + prop for prop in PROPERTIES],
                       *['Frozen_full_router::' + prop for prop in PROPERTIES]]
        original_literals = frame(original_path, raw_columns).set_index('material_id').loc[features['ids']]
        legacy = original['Frozen_full_router::volume'].to_numpy(float)
        proposal, correction = physics_prediction(model, features, policy['rule']['log_limit'])
        volume, active = blend(legacy, proposal, features, policy['rule'])
        result = pd.DataFrame({'material_id': features['ids']})
        for prop in PROPERTIES:
            # Preserve copied decimal tokens as well as values; avoid a second
            # float round-trip changing an unchanged band-gap/direct tie.
            result['LLM_Prop::' + prop] = original_literals['LLM_Prop::' + prop].to_numpy()
            result['V3::' + prop] = original_literals['Frozen_full_router::' + prop].to_numpy()
            result['V4::' + prop] = volume if prop == 'volume' else original_literals['Frozen_full_router::' + prop].to_numpy()
        result['physics_eligible'] = features['physics_valid'].astype(int)
        result['v4_gate_selected'] = active.astype(int)
        result['v4_changed_v3'] = (np.abs(volume - legacy) > 1e-8).astype(int)
        result['v3_changed_llmprop'] = (np.abs(legacy - features['base']) > 1e-8).astype(int)
        result['occupied_atoms_input_cell'] = features['n_atoms']
        result['semantic_similarity'] = features['nearest']
        prediction_columns = [column for column in result if '::' in column]
        if not np.isfinite(result[prediction_columns].to_numpy(float)).all():
            raise ValueError('Nonfinite prediction; no evaluation row will be dropped.')
        temporary = Path(str(path) + '.tmp')
        result.to_csv(temporary, index=False)
        temporary.replace(path)
        save(manifest_path, {'sha256': sha256(path), 'policy_sha256': sha256(output / 'router_policy_frozen.json'),
            'source_predictions_sha256': sha256(original_path), 'rows': len(result),
            'new_llm_embedding_calls': 0, 'candidate_labels_loaded': False,
            'physics_available': int(result.physics_eligible.sum()), 'v4_changed_v3': int(result.v4_changed_v3.sum()),
            'v3_changed_llmprop': int(result.v3_changed_llmprop.sum()), 'evaluation_status': 'exploratory'})
        artifacts += [path, manifest_path]
        print('[predict]', split, 'rows', len(result), 'physics available', int(result.physics_eligible.sum()),
              'v4 changed', int(result.v4_changed_v3.sum()), 'v3 already changed', int(result.v3_changed_llmprop.sum()), flush=True)
    save(lock, {'artifacts': {str(path.resolve()): sha256(path) for path in artifacts},
                'frozen_utc': datetime.now(timezone.utc).isoformat(), 'candidate_labels_loaded': False,
                'evaluation_status': 'exploratory; all predictions precede this v4 label read'})


def score(publication, output, full_statistics=False):
    policy = verify_policy(output)
    verify(read_json(output / 'all_predictions_frozen.json')['artifacts'])
    original_sources = read_json(output / 'source_manifest.json')['sources']
    publication_files = [publication / 'protocol.json', publication / 'all_predictions_frozen.json']
    for path in publication_files:
        expected = original_sources.get(str(path.resolve()))
        if expected is None or sha256(path) != expected:
            raise ValueError('Publication source/protocol differs from the one frozen for v4.')
    verify(read_json(publication / 'all_predictions_frozen.json')['artifacts'])
    protocol = read_json(publication / 'protocol.json')
    labels_path = Path(protocol['sealed_labels_source'])
    if sha256(labels_path) != protocol['sealed_labels_sha256']:
        raise ValueError('Original sealed labels changed.')
    # Sole evaluation-label read: policy and ALL v4 predictions are frozen first.
    labels = pd.read_csv(labels_path, usecols=['material_id', *PROPERTIES]).set_index('material_id')
    if labels.index.has_duplicates:
        raise ValueError('Duplicate evaluation label IDs.')
    reports, statistics = {}, {}
    print('[5/5] Exploratory rescore of frozen v4 predictions; no fitting or inference.', flush=True)
    lines = ['| Cohort | N | LLM-Prop volume MAE | v3 volume MAE | v4 volume MAE | v4 gain vs LLM-Prop % | Changed vs v3 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for split in COHORTS:
        pred = pd.read_csv(output / (split + '_predictions.csv'))
        truth = labels.loc[pred.material_id]
        reports[split] = {'rows': len(pred), 'physics_available': int(pred.physics_eligible.sum()),
            'changed_v4_vs_v3': int(pred.v4_changed_v3.sum()), 'changed_v3_vs_llmprop': int(pred.v3_changed_llmprop.sum()),
            'properties': {}}
        for prop in PROPERTIES:
            y = numeric(truth[prop]).to_numpy(float)
            common = np.isfinite(y)
            item = {'label_count': int(common.sum())}
            for arm in ('LLM_Prop', 'V3', 'V4'):
                values = pred[arm + '::' + prop].to_numpy(float)
                item[arm] = measures(y[common], values[common], prop == 'is_gap_direct')
            if prop == 'volume':
                reference = item['LLM_Prop']['MAE']
                legacy = item['V3']['MAE']
                item['v4_gain_vs_llmprop_percent'] = 100 * (reference - item['V4']['MAE']) / reference if reference > 0 else None
                item['v4_gain_vs_v3_percent'] = 100 * (legacy - item['V4']['MAE']) / legacy if legacy > 0 else None
            reports[split]['properties'][prop] = item
        v = reports[split]['properties']['volume']
        lines.append(f"| {split} | {len(pred)} | {v['LLM_Prop']['MAE']:.5f} | {v['V3']['MAE']:.5f} | {v['V4']['MAE']:.5f} | {v['v4_gain_vs_llmprop_percent']:.5f} | {int(pred.v4_changed_v3.sum())} |")
        if full_statistics:
            inputs = frame(publication / 'cohorts' / split / (split + '_blind.csv'), ('material_id', 'formula')).set_index('material_id').loc[pred.material_id]
            groups = np.array([composition_key(formula) for formula in inputs.formula])
            y = numeric(truth.volume).to_numpy(float)
            methods = {}
            for baseline in ('LLM_Prop', 'V3'):
                path = output / (split + '_V4_vs_' + baseline + '_statistics.json')
                signature = {'predictions': sha256(output / (split + '_predictions.csv')),
                             'labels': sha256(labels_path), 'policy': sha256(output / 'router_policy_frozen.json'),
                             'baseline': baseline, 'bootstrap': 2000, 'seed': 731}
                if path.exists():
                    cached = read_json(path)
                    if cached['signature'] != signature:
                        raise ValueError('V4 statistics checkpoint changed.')
                    result = cached['result']
                else:
                    result = paired_statistics(y, pred[baseline + '::volume'], pred['V4::volume'], groups, bootstrap=2000, seed=731)
                    save(path, {'signature': signature, 'result': result})
                methods['V4_vs_' + baseline] = result
            statistics[split] = {'properties': {'volume': methods}}
    family = holm_adjust(statistics) if full_statistics else None
    report = {'version': VERSION, 'evaluation_status': 'exploratory after previously observed 2000-row outcomes',
        'policy_sha256': sha256(output / 'router_policy_frozen.json'),
        'prediction_lock_sha256': sha256(output / 'all_predictions_frozen.json'),
        'original_publication_protocol_sha256': sha256(publication / 'protocol.json'),
        'labels_read_after_all_v4_predictions': True, 'test_targets_used_for_training_or_gating': False,
        'other_targets': 'identical frozen v3 band-gap and direct/indirect predictions',
        'guard_role': 'development selection; not an independent test',
        'statistics_mode': 'volume paired cluster bootstrap/tests' if full_statistics else 'fast point metrics only; no new CI or p-values',
        'cohorts': reports, 'volume_statistics': statistics, 'holm_family_size': family,
        'limitations': ['Architecture motivated by already observed evaluation outcomes; not a new confirmatory experiment.',
            'V4 adds occupied-cell atom/radius metadata beyond the v3 text inputs; any gain combines information and architecture changes.',
            'Per-atom transfer uses occupied input-cell atoms and radius-cubed packing proxies, not cell volume or lattice determinants.',
            'Ionic basis is unavailable when explicit source oxidation/radius support is absent.',
            'A high-similarity v3 branch is protected, but its old aggregate gain is not guaranteed.',
            'Volume improvement on OOD/stress is measured, never enforced.']}
    # A later fast rescore must not erase a previously completed CI report.
    report_path = output / ('evaluation_full_statistics.json' if full_statistics else 'evaluation.json')
    save(report_path, report)
    (output / 'volume_comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print('[complete]', report_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publication', type=Path, default=DEFAULT_PUBLICATION)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--rescore-only', action='store_true')
    parser.add_argument('--full-statistics', action='store_true')
    args = parser.parse_args()
    publication, output = args.publication.resolve(), args.output.resolve()
    research_root = ROOT / 'results/real_research'
    protected = (publication, DEV, V3, research_root / 'textedge_public')
    overlaps = any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected)
    if (not publication.is_relative_to(ROOT) or not output.is_relative_to(research_root) or
            output == research_root or overlaps):
        raise ValueError('Use a separate v4 directory inside the project; preserve the original publication output.')
    output.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings('error', category=InconsistentVersionWarning)
    with FileLock(str(output / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        if not args.rescore_only:
            sources = Sources(publication, output)
            policy = fit(sources)
            predict(sources, policy)
        score(publication, output, args.full_statistics)


if __name__ == '__main__':
    main()
