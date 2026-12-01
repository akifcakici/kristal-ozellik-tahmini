"""User-run, input-matched multi-target research correction. No work on import.

Old experiments are immutable. Existing evaluated cohorts are retrospective,
including JARVIS-600 for this NEW method. No Qwen/embedding requests are made.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from filelock import FileLock
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from textedge_router.common import ROOT, numeric, read_json, sha256
from textedge_router.split_keys import composition_key
from publication_metrics import measures, paired_statistics

VERSION = 'fair-input-matched-multitarget-v6.0'
RESEARCH = ROOT / 'results/real_research'
DEV = RESEARCH / 'semantic_v2'
V3 = RESEARCH / 'semantic_v3'
V4 = RESEARCH / 'physics_v4'
ADVISOR = RESEARCH / 'final_advisor'
MP = RESEARCH / 'publication_benchmark_mp_fresh'
JARVIS = RESEARCH / 'jarvis_lockbox_600'
TRAIN = ROOT / 'data/textedge_real/leakage_clean/train.csv'
PROPS = ('volume', 'band_gap', 'is_gap_direct')
COHORTS = ('standard', 'composition_ood', 'structural_stress')
ARMS = {'vector': 'Vector_augmented', 'element_composition': 'ElementGraph_augmented',
        'hyde': 'HyDE_augmented'}
VARIANTS = {'matched_no_rag': (), 'vector': ('vector',),
    'element_composition': ('element_composition',), 'hyde': ('hyde',),
    'full': tuple(ARMS), 'minus_vector': ('element_composition', 'hyde'),
    'minus_element_composition': ('vector', 'hyde'),
    'minus_hyde': ('vector', 'element_composition')}
ALPHAS = (1., 10., 100., 1000., 10000.)
WEIGHTS = (0., .25, .5, .75, 1.)


def packages():
    return {name: importlib.metadata.version(name) for name in
            ('numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib', 'torch', 'transformers', 'pymatgen')}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def csv(path, columns=None):
    # Preserve literal NaN (sodium/nitrogen) formulas.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=columns)
    if 'material_id' in frame and (frame.material_id.eq('').any() or frame.material_id.duplicated().any()):
        raise ValueError('Empty/duplicate identity: ' + str(path))
    return frame


def array(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def verify(artifacts):
    for filename, expected in tqdm(artifacts.items(), desc='Verify immutable sources', leave=False):
        if not Path(filename).is_file() or sha256(filename) != expected:
            raise ValueError('Frozen artifact changed; preserve run and use a new version: ' + filename)


def definitions():
    result = {}
    for split in ('validation', 'guard'):
        result[split] = {'domain': 'development', 'cohort': split, 'properties': list(PROPS),
            'inputs': str(DEV / f'{split}_blind.csv'),
            'structures': str(DEV / f'{split}_blind.csv'),
            'stack': str(V3 / f'{split}_meta.npz'),
            'control': str(ADVISOR / 'features' / f'{split}_physics_control.npz'),
            'physics': str(V4 / 'features' / f'{split}.npz'),
            'neighbors': str(MP / 'validation_controls/publication_neighbor_arms.npz'
                if split == 'validation' else V4 / 'guard_neighbor_ids.npz'),
            'baseline': str(DEV / f'llmprop_{split}.csv'),
            'retrieval_query': str(DEV / f'{split}_retrieval_dense.npy'),
            'labels': str(DEV / f'{split}_labels.csv')}
    for domain in ('mp', 'jarvis'):
        for split in COHORTS:
            directory = (MP / 'cohorts' / split if domain == 'mp'
                         else JARVIS / 'inference/cohorts' / split)
            result[domain + '_' + split] = {'domain': domain, 'cohort': split,
                'properties': list(PROPS) if domain == 'mp' else ['volume'],
                'inputs': str((MP if domain == 'mp' else JARVIS) / 'cohorts' / split / f'{split}_blind.csv'),
                'structures': str(Path(read_json(MP / 'protocol.json')['candidate_source'])
                    if domain == 'mp' else JARVIS / 'cohorts' / split / 'structure_audit_inputs.csv'),
                'stack': str(directory / 'stack_features/fresh_stress_meta.npz'),
                'control': str(ADVISOR / 'features' / f'{split}_physics_control.npz'
                    if domain == 'mp' else JARVIS / 'inference/control_features' / f'{split}.npz'),
                'physics': str(V4 / 'features' / f'{split}.npz' if domain == 'mp'
                    else JARVIS / 'inference/v4_features/features' / f'{split}.npz'),
                'neighbors': str(directory / 'publication_neighbor_arms.npz'),
                'baseline': str(directory / f'llmprop_{split}.csv'),
                'retrieval_query': str(directory / f'{split}_retrieval_dense.npy'),
                'labels': str(Path(read_json(MP / 'protocol.json')['sealed_labels_source'])
                    if domain == 'mp' else JARVIS / 'labels.csv')}
    return result


def prepare(out, bootstrap):
    destination = out / 'protocol.json'
    if destination.exists():
        protocol = read_json(destination)
        if protocol['bootstrap'] != bootstrap:
            raise ValueError('Do not change statistical settings in a committed experiment.')
        if protocol['packages'] != packages():
            raise ValueError('Frozen scientific package versions changed.')
        verify(protocol['artifacts'])
        return protocol
    specs = definitions()
    files = {Path(__file__), ROOT / 'run_fair_router_v6.ps1', ROOT / 'publication_metrics.py',
        ROOT / 'fair_router_v6_structures.py', ROOT / 'publication_integrity.py',
        ROOT / 'jarvis_quota_selection.py', ROOT / 'physics_volume_features.py',
        ROOT / 'textedge_router/official_llmprop.py', ROOT / 'textedge_router/split_keys.py',
        ROOT / 'textedge_router/common.py', ROOT / 'textedge_router/composition.py',
        ROOT / 'external/LLM-Prop/upstream/llmprop_model.py',
        TRAIN, DEV.parent / 'textedge_public/normalization_frozen.json'}
    upstream = ROOT / 'external/LLM-Prop/upstream'
    files.update(path for path in (upstream / 'tokenizers').rglob('*') if path.is_file())
    files.update((upstream / 'stopwords/en').glob('*.txt'))
    for prop in ('band_gap', 'is_gap_direct'):
        files.add(RESEARCH / 'textedge_public' / f'llmprop_validation_{prop}_raw.csv.manifest.json')
        files.add(ROOT / 'external/LLM-Prop/official_artifacts/paper_release/checkpoints' /
                  f'llmprop_{prop}_prediction_best_checkpoint.pt')
    for spec in specs.values():
        files.update(Path(spec[key]) for key in ('inputs', 'structures', 'stack', 'control', 'physics',
                                                 'neighbors', 'baseline', 'retrieval_query', 'labels'))
    print('[1/5] Pin all inputs and labels by hash; label VALUES are not opened here.', flush=True)
    artifacts = {str(path.resolve()): sha256(path)
        for path in tqdm(sorted(files), desc='Source fingerprints')}
    protocol = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'artifacts': artifacts, 'datasets': specs, 'bootstrap': bootstrap, 'seed': 731,
        'alphas': list(ALPHAS), 'weights': list(WEIGHTS), 'variants': VARIANTS,
        'fit': 'validation-only composition-grouped CV; guard-only global mixture per target/variant',
        'classification_selection': 'validation OOF log loss; guard ROC-AUC, Brier tie-break',
        'regression_selection': 'validation OOF MAE; guard MAE',
        'shared_inputs': 'identical cached short-window AND full-text retrieval-query embeddings, numeric bond summaries, composition, '
            'atom/radius/symmetry descriptors, train-fitted query-only residual experts and baseline predictions',
        'treatment': 'only train-neighbor channels differ; no Qwen vote/retrieval gate in shared inputs',
        'graph_name': 'element-composition weighted-Jaccard neighbor channel; not a GraphRAG community reader',
        'task': 'estimate source-cell properties conditional on relaxed-structure text and atom metadata',
        'not_claimed': ['prospective unknown-geometry volume discovery', 'new band-gap/direct JARVIS evaluation',
            'RAG-only improvement over an equal-input plain LLM-Prop', 'historical 6.87% sample replication'],
        'evaluation_status': 'ALL existing MP/JARVIS cohorts retrospective for this revised architecture',
        'train_source': str(TRAIN),
        'structural_exclusions': 'selected rows only, scale=True; input-only equivalent/unresolved '
            'train/development/evaluation structures excluded; actual retained counts reported',
        'prior_structure_cache': str(JARVIS / 'structure_audit_quota.sqlite3'),
        'new_independent_validation': 'PENDING: an independently sourced, preregistered outcome-unseen cohort is required',
        'old_frozen_experiments_modified': False, 'new_qwen_or_embedding_requests': False,
        'packages': packages()}
    save(destination, protocol)
    return protocol


def baseline(out, key, spec):
    original = csv(spec['baseline']).set_index('material_id')
    ids = csv(spec['inputs'], ['material_id']).material_id.tolist()
    original = original.loc[ids]
    missing = [p for p in spec['properties'] if 'prediction_' + p not in original]
    if missing:
        if key != 'guard':
            raise ValueError('Unexpected missing baseline, no synthetic substitution: ' + key)
        # Only two previously uncomputed development baselines may need real CPU inference.
        # No previous cache is overwritten, and no Qwen/embedding model is requested.
        from textedge_router.official_llmprop import infer
        norm = read_json(RESEARCH / 'textedge_public/normalization_frozen.json')['normalizers']
        from scipy.special import expit
        for prop in missing:
            published = read_json(RESEARCH / 'textedge_public' / f'llmprop_validation_{prop}_raw.csv.manifest.json')
            checkpoint = ROOT / 'external/LLM-Prop/official_artifacts/paper_release/checkpoints' / f'llmprop_{prop}_prediction_best_checkpoint.pt'
            if published['checkpoint_sha256'] != sha256(checkpoint):
                raise ValueError('Guard must use exactly the same checkpoint as the existing validation baseline.')
            path = out / 'new_development_baselines' / f'guard_{prop}_raw.csv'
            if path.exists() and Path(str(path) + '.manifest.json').exists():
                if sha256(path) != read_json(str(path) + '.manifest.json')['sha256']:
                    raise ValueError('New guard inference cache changed.')
                raw = csv(path)
            else:
                print('[real LLM-Prop] Missing GUARD baseline:', prop, '; resumable CPU inference.', flush=True)
                raw = infer(spec['inputs'], prop, path, batch_size=8, max_length=888)
            signature = read_json(str(path) + '.jsonl.manifest.json')
            if (signature['input_sha256'] != sha256(spec['inputs']) or
                    signature['checkpoint_sha256'] != published['checkpoint_sha256']):
                raise ValueError('Guard baseline cache has incompatible inputs/weights.')
            if raw.material_id.tolist() != ids:
                raise ValueError('Guard inference IDs/order differ.')
            values = pd.to_numeric(raw['raw_prediction_' + prop], errors='raise').to_numpy(float)
            original['prediction_' + prop] = (expit(values) if prop == 'is_gap_direct'
                else values * norm[prop]['scale'] + norm[prop]['offset'])
    result = {p: pd.to_numeric(original['prediction_' + p], errors='raise').to_numpy(float)
              for p in spec['properties']}
    for prop, values in result.items():
        if not np.isfinite(values).all() or (prop == 'volume' and np.any(values <= 0)):
            raise ValueError('Invalid real baseline; do not fabricate a replacement: ' + key)
        if prop == 'is_gap_direct' and np.any((values < 0) | (values > 1)):
            raise ValueError('Invalid direct-gap probability.')
    return result


def feature_set(out, key, spec, train):
    path = out / 'features' / f'{key}.npz'
    receipt = Path(str(path) + '.json')
    if path.exists() and receipt.exists():
        if sha256(path) != read_json(receipt)['sha256']:
            raise ValueError('Matched feature checkpoint changed: ' + key)
        return array(path)
    rows = csv(spec['inputs'], ['material_id', 'formula'])
    ids = rows.material_id.to_numpy(str)
    if set(ids) & set(train.index):
        raise ValueError('Query in train-only donor corpus: ' + key)
    stack, control, physical = (array(spec[k]) for k in ('stack', 'control', 'physics'))
    for block, idkey in ((stack, 'material_ids'), (control, 'ids'), (physical, 'ids')):
        if block[idkey].astype(str).tolist() != ids.tolist():
            raise ValueError('Input/cache material order differs: ' + key)
    # These train-fitted residual experts see ONLY the individual query text;
    # retrieval, Qwen votes, similarities and expert disagreements are excluded.
    prefixes = ('structure_', 'base_hinge_', 'composition_', 'embedding_', 'trained_')
    selected = [i for i, name in enumerate(stack['names'].astype(str))
                if name == 'base_scaled' or name.startswith(prefixes)]
    if not selected:
        raise ValueError('No shared scientific input features.')
    names = (['query_' + str(stack['names'][i]) for i in selected] +
             ['physics_' + str(n) for n in control['names']])
    full_query = np.load(spec['retrieval_query'], allow_pickle=False)
    if full_query.ndim != 2 or len(full_query) != len(ids) or not np.isfinite(full_query).all():
        raise ValueError('Invalid genuine full-text query vectors.')
    names += ['full_text_query_embedding_' + str(i) for i in range(full_query.shape[1])]
    result = {'ids': ids, 'formula': rows.formula.to_numpy(str),
        'common': np.column_stack((stack['X'][:, selected], control['X'], full_query)),
        'common_names': np.asarray(names, str)}
    base = baseline(out, key, spec)
    if not np.allclose(control['base'], base['volume'], rtol=1e-10, atol=1e-8):
        raise ValueError('Shared cached physics baseline differs from genuine LLM-Prop: ' + key)
    neighbor_cache = array(spec['neighbors'])
    for arm, old in ARMS.items():
        nkey = old + '_neighbor_ids' if old + '_neighbor_ids' in neighbor_cache else old
        neighbors = neighbor_cache[nkey].astype(str)
        if neighbors.shape != (len(ids), 32) or not set(neighbors.ravel()).issubset(train.index):
            raise ValueError('Unknown/non-train donor identities: ' + key + '/' + arm)
        for prop in spec['properties']:
            if prop == 'volume':
                # No raw total-volume transfer: reuse only audited per-atom/radius/log-residual features.
                indices = [i for i, name in enumerate(physical['names'].astype(str))
                           if name.startswith(old + '_')]
                if not indices:
                    raise ValueError('Missing scale-invariant donor features.')
                values = physical['X'][:, indices]
                fnames = [str(physical['names'][i]) for i in indices]
            else:
                donor = numeric(train.loc[neighbors.ravel(), prop]).to_numpy(float).reshape(neighbors.shape)
                parts, fnames = [], []
                for k in (4, 8, 16, 32):
                    subset = donor[:, :k]
                    valid = np.isfinite(subset)
                    count = valid.sum(axis=1)
                    mean = np.divide(np.where(valid, subset, 0.).sum(axis=1), count,
                                     out=np.zeros(len(ids)), where=count > 0)
                    variance = np.divide(np.where(valid, (subset - mean[:, None]) ** 2, 0.).sum(axis=1),
                                         count, out=np.zeros(len(ids)), where=count > 0)
                    # Zero with an explicit coverage indicator is missing-value encoding,
                    # never a generated property label or replacement model prediction.
                    parts.extend((mean, np.sqrt(variance), count / k))
                    fnames.extend((f'{old}_k{k}_mean', f'{old}_k{k}_std', f'{old}_k{k}_label_coverage'))
                values = np.column_stack(parts)
            result[prop + '__' + arm] = values
            result[prop + '__' + arm + '_names'] = np.asarray(fnames, str)
    for prop, values in base.items():
        result['base_' + prop] = values
    clean = read_json(out / 'structure_audit.json')['datasets'][key]
    mask = np.isin(ids, clean['kept_ids'])
    row_keys = {'ids', 'formula', 'common', *['base_' + p for p in spec['properties']],
                *[p + '__' + a for p in spec['properties'] for a in ARMS]}
    for column in row_keys:
        result[column] = result[column][mask]
    if result['ids'].tolist() != clean['kept_ids']:
        raise ValueError('Input-only structure exclusions changed query order.')
    if not np.isfinite(result['common']).all() or any(
            not np.isfinite(result[p + '__' + a]).all() for p in spec['properties'] for a in ARMS):
        raise ValueError('Nonfinite model features; retain every fixed evaluation row and stop.')
    npz(path, **result)
    save(receipt, {'sha256': sha256(path), 'rows': int(mask.sum()), 'source_rows': len(ids),
        'structure_audit_sha256': sha256(out / 'structure_audit.json'),
        'no_qwen_vote_features': True, 'shared_input_budget_matched': True,
        'label_values_loaded': 'train donors only; no query outcomes'})
    return result


def design(data, prop, variant):
    base = data['base_' + prop]
    own = (logit(np.clip(base, 1e-8, 1 - 1e-8)) if prop == 'is_gap_direct'
           else np.log(base) if prop == 'volume' else base)
    names = data['common_names'].astype(str).tolist() + ['own_baseline', 'own_baseline_squared']
    parts = [data['common'], own[:, None], (own ** 2)[:, None]]
    for arm in VARIANTS[variant]:
        parts.append(data[prop + '__' + arm])
        names.extend(data[prop + '__' + arm + '_names'].astype(str))
    return np.column_stack(parts), names


def labels(spec, ids, prop):
    # Call ONLY for development during fitting, or after the prediction lock in scoring.
    frame = csv(spec['labels'], ['material_id', prop]).set_index('material_id')
    y = numeric(frame.loc[list(ids), prop]).to_numpy(float)
    if not np.isfinite(y).all() or (prop == 'volume' and np.any(y <= 0)):
        raise ValueError('Incomplete real target values; no scored-row cherry picking.')
    if prop == 'is_gap_direct' and not set(np.unique(y)).issubset({0., 1.}):
        raise ValueError('Nonbinary direct-gap targets.')
    return y


def estimator(prop, alpha):
    return make_pipeline(StandardScaler(),
        LogisticRegression(C=1 / alpha, max_iter=3000, tol=1e-5) if prop == 'is_gap_direct'
        else Ridge(alpha=alpha))


def fit_target(model, X, y, base, prop):
    target = (np.log(y / base) if prop == 'volume' else y - base
              if prop == 'band_gap' else y.astype(int))
    if prop == 'is_gap_direct' and len(np.unique(target)) != 2:
        raise ValueError('A development training fold has only one class; no fake probability fallback.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(X, target)
    return model


def candidate(model, X, base, prop):
    if prop == 'is_gap_direct':
        return model.predict_proba(X)[:, 1]
    correction = model.predict(X)
    if prop == 'volume':
        return base * np.exp(np.clip(correction, -np.log(2.), np.log(2.)))
    return np.maximum(0., base + np.clip(correction, -4., 4.))


def mix(base, proposed, prop, weight):
    if weight == 0:
        return base.copy()
    if prop == 'volume':
        return base * np.exp(weight * np.log(proposed / base))
    return (1 - weight) * base + weight * proposed


def fit(out, protocol):
    target = out / 'policy_frozen.json'
    if target.exists():
        policy = read_json(target)
        if policy['protocol_sha256'] != sha256(out / 'protocol.json'):
            raise ValueError('Policy/protocol mismatch.')
        verify(policy['artifacts'])
        print('[cache] All eight three-target policies are frozen.', flush=True)
        return
    if (out / 'all_predictions_frozen.json').exists():
        raise ValueError('No fitting is allowed after evaluation predictions.')
    print('[2/5] Input-matched fitting: validation grouped CV; guard chooses mixtures.', flush=True)
    from fair_router_v6_structures import audit
    audit(out, protocol, save)
    train = pd.read_csv(TRAIN, usecols=['material_id', *PROPS], keep_default_na=False).set_index('material_id')
    if train.index.duplicated().any():
        raise ValueError('Duplicate training donor ID.')
    v = feature_set(out, 'validation', protocol['datasets']['validation'], train)
    g = feature_set(out, 'guard', protocol['datasets']['guard'], train)
    if set(v['ids']) & set(g['ids']):
        raise ValueError('Validation/guard identity overlap.')
    groups = np.asarray([composition_key(f) for f in v['formula']])
    folds = list(GroupKFold(5).split(v['common'], groups=groups))
    entries, artifacts = {}, {}
    for variant, prop in tqdm([(a, p) for a in VARIANTS for p in PROPS], desc='Matched model/target policies'):
        name = variant + '__' + prop
        partial = out / 'models' / (name + '.json')
        if partial.exists():
            record = read_json(partial)
            if record['protocol_sha256'] != sha256(out / 'protocol.json'):
                raise ValueError('Completed model checkpoint belongs to another protocol.')
            verify(record['artifacts'])
            entries[name] = record
            artifacts.update(record['artifacts'])
            continue
        X, names = design(v, prop, variant)
        G, gnames = design(g, prop, variant)
        if names != gnames:
            raise ValueError('Development feature schema mismatch.')
        y = labels(protocol['datasets']['validation'], v['ids'], prop)
        gy = labels(protocol['datasets']['guard'], g['ids'], prop)
        base, gb = v['base_' + prop], g['base_' + prop]
        trials = []
        for alpha in ALPHAS:
            checkpoint = out / 'cv' / f'{name}_alpha{alpha}.npz'
            previous = array(checkpoint) if checkpoint.exists() else {}
            prediction = previous.get('prediction', np.full(len(y), np.nan))
            completed = int(previous.get('completed', 0))
            for fold, (tr, va) in enumerate(folds):
                if fold < completed:
                    continue
                model = fit_target(estimator(prop, alpha), X[tr], y[tr], base[tr], prop)
                prediction[va] = candidate(model, X[va], base[va], prop)
                npz(checkpoint, prediction=prediction, completed=fold + 1)
            score = (float(log_loss(y, np.clip(prediction, 1e-8, 1 - 1e-8), labels=[0, 1]))
                     if prop == 'is_gap_direct' else float(np.mean(np.abs(y - prediction))))
            trials.append({'alpha': alpha, 'validation_oof_loss': score})
        selected = min(trials, key=lambda t: (t['validation_oof_loss'], -t['alpha']))
        model = fit_target(estimator(prop, selected['alpha']), X, y, base, prop)
        proposed = candidate(model, G, gb, prop)
        guard = []
        for weight in WEIGHTS:
            p = mix(gb, proposed, prop, weight)
            if prop == 'is_gap_direct':
                if len(np.unique(gy)) != 2:
                    raise ValueError('Guard AUC selection requires both classes.')
                score, tie = 1 - float(roc_auc_score(gy, p)), float(np.mean((gy - p) ** 2))
            else:
                score, tie = float(np.mean(np.abs(gy - p))), 0.
            guard.append({'weight': weight, 'loss': score, 'tie_brier': tie})
        chosen = min(guard, key=lambda t: (t['loss'], t['tie_brier'], t['weight']))
        model_path = out / 'models' / (name + '.joblib')
        model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(str(model_path) + '.tmp')
        joblib.dump(model, temporary)
        temporary.replace(model_path)
        record = {'protocol_sha256': sha256(out / 'protocol.json'), 'feature_names': names,
            'validation_rows': len(y), 'guard_rows': len(gy),
            'alpha': selected['alpha'], 'weight': chosen['weight'], 'validation_trials': trials,
            'guard_trials': guard, 'model_path': str(model_path.resolve()),
            'artifacts': {str(model_path.resolve()): sha256(model_path)},
            'decision': 'active_development_selected' if chosen['weight'] else 'baseline_selected_by_development_evidence'}
        save(partial, record)
        entries[name] = record
        artifacts.update(record['artifacts'])
        print('[policy]', name, 'weight', chosen['weight'], flush=True)
    artifacts.update({str(p.resolve()): sha256(p) for p in (out / 'features').glob('*.npz')})
    artifacts[str((out / 'structure_audit.json').resolve())] = sha256(out / 'structure_audit.json')
    save(target, {'version': VERSION, 'protocol_sha256': sha256(out / 'protocol.json'),
        'policies': entries, 'artifacts': artifacts, 'fit_sources': ['validation', 'guard'],
        'evaluation_labels_used_in_parameter_selection': False,
        'architecture_after_previous_outcome_feedback': True,
        'created_utc': datetime.now(timezone.utc).isoformat()})


def predict(out, protocol):
    policy_path = out / 'policy_frozen.json'
    policy = read_json(policy_path)
    verify(policy['artifacts'])
    if policy['protocol_sha256'] != sha256(out / 'protocol.json'):
        raise ValueError('Policy/protocol mismatch.')
    lock = out / 'all_predictions_frozen.json'
    if lock.exists():
        existing = read_json(lock)
        if existing['policy_sha256'] != sha256(policy_path):
            raise ValueError('Prediction policy changed.')
        verify(existing['artifacts'])
        print('[cache] All revised predictions are locked.', flush=True)
        return
    if (out / 'labels_opened.json').exists():
        raise ValueError('Never regenerate predictions after scoring targets are opened.')
    print('[3/5] Freeze predictions for every available target; no evaluation labels.', flush=True)
    train = pd.read_csv(TRAIN, usecols=['material_id', *PROPS], keep_default_na=False).set_index('material_id')
    artifacts, cohorts = {}, {}
    development_ids = set(array(out / 'features/validation.npz')['ids']) | set(array(out / 'features/guard.npz')['ids'])
    evaluated_ids = set()
    for key, spec in tqdm(protocol['datasets'].items(), desc='Prediction cohorts'):
        if spec['domain'] == 'development':
            continue
        data = feature_set(out, key, spec, train)
        if set(data['ids']) & (development_ids | evaluated_ids):
            raise ValueError('Development/evaluation/cohort identity overlap: ' + key)
        evaluated_ids.update(data['ids'])
        frame = pd.DataFrame({'material_id': data['ids']})
        decisions = {}
        for prop in spec['properties']:
            base = data['base_' + prop]
            frame['LLM_Prop::' + prop] = base
            for variant in VARIANTS:
                entry = policy['policies'][variant + '__' + prop]
                X, names = design(data, prop, variant)
                if names != entry['feature_names']:
                    raise ValueError('Frozen inference feature schema changed: ' + key)
                proposed = candidate(joblib.load(entry['model_path']), X, base, prop)
                values = mix(base, proposed, prop, entry['weight'])
                if not np.isfinite(values).all():
                    raise ValueError('Incomplete real predictions; no row dropping.')
                frame[variant + '::' + prop] = values
                decisions[variant + '::' + prop] = {'weight': entry['weight'],
                    'changed_rows': int(np.sum(np.abs(values - base) > 1e-10)), 'decision': entry['decision']}
        path = out / 'predictions' / (key + '.csv')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(str(path) + '.tmp')
        frame.to_csv(temporary, index=False)
        if path.exists() and sha256(path) != sha256(temporary):
            raise ValueError('A completed prediction differs on resume; old file retained.')
        temporary.replace(path)
        artifacts[str(path.resolve())] = sha256(path)
        artifacts[str((out / 'features' / f'{key}.npz').resolve())] = sha256(out / 'features' / f'{key}.npz')
        cohorts[key] = {'rows': len(frame), 'properties': spec['properties'], 'decisions': decisions}
    save(lock, {'version': VERSION, 'policy_sha256': sha256(policy_path),
        'protocol_sha256': sha256(out / 'protocol.json'), 'artifacts': artifacts, 'cohorts': cohorts,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'query_targets_read_in_this_prediction_phase': False,
        'historical_query_targets_previously_observed': True, 'independent_confirmation_claimed': False})


def holm(entries):
    tests = []
    # Keep undefined tests in the declared multiplicity family (as p=1 for
    # adjustment only); their reported p-values remain undefined, never zero.
    declared = sum(2 + int('auc_paired_cluster_permutation_p' in result) for result in entries)
    for result in entries:
        target = result['primary_cluster_paired_tests']
        for name in ('wilcoxon_p', 'paired_t_p'):
            if target.get(name) is not None:
                tests.append((target[name], target, name + '_holm'))
        if result.get('auc_paired_cluster_permutation_p') is not None:
            tests.append((result['auc_paired_cluster_permutation_p'], result,
                          'auc_paired_cluster_permutation_p_holm'))
    tests.sort(key=lambda t: t[0])
    last = 0.
    for rank, (p, target, name) in enumerate(tests):
        last = max(last, min(1., (declared - rank) * p))
        target[name] = last
    return declared


def score(out, protocol):
    lock_path = out / 'all_predictions_frozen.json'
    lock = read_json(lock_path)
    verify(lock['artifacts'])
    if lock['policy_sha256'] != sha256(out / 'policy_frozen.json'):
        raise ValueError('Policy changed after prediction lock.')
    marker = {'prediction_lock_sha256': sha256(lock_path), 'protocol_sha256': sha256(out / 'protocol.json')}
    if (out / 'labels_opened.json').exists() and read_json(out / 'labels_opened.json') != marker:
        raise ValueError('Previously opened targets belong to another prediction lock.')
    save(out / 'labels_opened.json', marker)
    print('[4/5] Retrospective scoring; paired statistical checkpoints resume individually.', flush=True)
    cohorts, adjusted = {}, []
    contrasts = [('matched_no_rag', 'LLM_Prop'), ('full', 'LLM_Prop'), ('full', 'matched_no_rag')]
    contrasts += [(a, 'matched_no_rag') for a in ARMS]
    contrasts += [('full', a) for a in ('minus_vector', 'minus_element_composition', 'minus_hyde')]
    for key in lock['cohorts']:
        spec = protocol['datasets'][key]
        frame = csv(out / 'predictions' / (key + '.csv')).set_index('material_id')
        features = array(out / 'features' / (key + '.npz'))
        ids = features['ids'].astype(str)
        if frame.index.tolist() != ids.tolist():
            raise ValueError('Scoring input/prediction order changed.')
        groups = np.asarray([composition_key(f) for f in features['formula']])
        reports = {}
        for prop in spec['properties']:
            y = labels(spec, ids, prop)
            predictions = {a: pd.to_numeric(frame[a + '::' + prop], errors='raise').to_numpy(float)
                           for a in ('LLM_Prop', *VARIANTS)}
            point = {a: measures(y, p, prop == 'is_gap_direct') for a, p in predictions.items()}
            statistics = {}
            for challenger, baseline_name in tqdm(contrasts, desc=key + ' ' + prop):
                contrast = challenger + '_vs_' + baseline_name
                cache = out / 'statistics' / f'{key}__{prop}__{contrast}.json'
                identity = {**marker, 'labels_sha256': sha256(spec['labels']),
                            'bootstrap': protocol['bootstrap'], 'seed': protocol['seed']}
                if cache.exists():
                    saved = read_json(cache)
                    if saved['identity'] != identity:
                        raise ValueError('Statistical checkpoint provenance changed.')
                    result = saved['result']
                else:
                    result = paired_statistics(y, predictions[baseline_name], predictions[challenger], groups,
                        classification=prop == 'is_gap_direct', bootstrap=protocol['bootstrap'],
                        permutations=protocol['bootstrap'], seed=protocol['seed'])
                    if result['n'] != len(ids):
                        raise ValueError('Statistics excluded a fixed evaluation row.')
                    save(cache, {'identity': identity, 'result': result})
                statistics[contrast] = result
                adjusted.append(result)
            reports[prop] = {'point_metrics': point, 'statistics': statistics}
        cohorts[key] = {'rows': len(ids), 'status': 'retrospective_method_comparison', 'properties': reports}
    evaluation = {'version': VERSION, 'cohorts': cohorts, 'holm_family_size': holm(adjusted),
        'structural_audit': read_json(out / 'structure_audit.json'),
        'protocol_sha256': marker['protocol_sha256'], 'prediction_lock_sha256': marker['prediction_lock_sha256'],
        'new_independent_validation': protocol['new_independent_validation'],
        'primary_causal_contrast': 'full_vs_matched_no_rag; query inputs, estimator families and mixture search matched',
        'limitations': ['Existing cohort outcomes had been observed before this architecture revision.',
            'Per-variant regularization is selected on development data; finite-sample ablation is not universal causal proof.',
            'Conditional relaxed-structure property estimation, not prospective unknown-structure volume discovery.',
            'JARVIS has volume only in this protocol; no fabricated direct/indirect labels.',
            'Pointwise cluster-bootstrap CI95; paired tests concern absolute/Brier loss, not RMSE/R2/AUC.',
            'Different DFT sources/functionals and unknown pretrained model exposure remain limitations.']}
    save(out / 'evaluation.json', evaluation)
    save(out / 'score_commit.json', {'evaluation_sha256': sha256(out / 'evaluation.json'), **marker})


def report(out, protocol):
    evaluation = read_json(out / 'evaluation.json')
    if read_json(out / 'score_commit.json')['evaluation_sha256'] != sha256(out / 'evaluation.json'):
        raise ValueError('Completed evaluation checksum differs.')
    lines = ['# V6 — Eş-girdili karşılaştırma ve düzeltilmiş bilimsel kapsam', '',
        '**Bütün mevcut MP/JARVIS sonuçları bu yeni sürüm için keşifseldir. Yeni bağımsız doğrulama bekleniyor.**', '',
        'Önceki V4 sayıları silinmedi. V6 hiçbir başarı yüzdesini hedefe zorlamaz. '
        'Band-gap ve direct/indirect bu kez ayrı modellerle ve geliştirme verisinde seçilen karışımlarla hesaplanır. '
        'Sıfır ağırlık seçilmişse bu karar açıkça raporlanır.', '',
        'Kontrol ve RAG varyantları aynı sayısal bağ uzunluğu, atom/radyus/simetri, bileşim, '
        'hem kısa pencere hem tam metin yoğun sorgu vektörlerini ve sorgu-bazlı residual özelliklerini alır. Aynı Ridge/Logistic ailesi, '
        'aynı alfa listesi, aynı gruplu CV ve aynı guard karışım taraması kullanılır. '
        'Qwen komşu-koşullu oyları kontrol girdisine gizlenmez: iki taraftan da çıkarılmıştır. '
        'HyDE yalnızca açıkça adlandırılan komşu kanalında kalır.', '',
        'Graph kolunun doğru adı **element-bileşim komşu kanalıdır**; GraphRAG community reader değildir. '
        'Hacim hedefi kaynak gevşetilmiş hücreye aittir; girdi CIF geometrisi varsa determinantla hesaplanabilir. '
        'Model bu determinantı özellik olarak almaz; bu deney bilinmeyen geometrinin ileriye dönük keşfi değildir.', '',
        '| Küme | Hedef | Model | N | MAE / AUC | RMSE | R² | MedAE |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    tex = [r'\begin{tabular}{lllrrrrr}', r'\hline',
           r'Cohort & Target & Model & N & MAE/AUC & RMSE & $R^2$ & MedAE \\', r'\hline']
    fmt = lambda x: '--' if x is None else f'{x:.6g}'
    for key, cohort in evaluation['cohorts'].items():
        for prop, values in cohort['properties'].items():
            for model, metrics in values['point_metrics'].items():
                row = [key, prop, model, str(cohort['rows']), fmt(metrics.get('MAE', metrics.get('ROC_AUC'))),
                       fmt(metrics.get('RMSE')), fmt(metrics.get('R2')), fmt(metrics.get('MedAE'))]
                lines.append('| ' + ' | '.join(row) + ' |')
                tex.append(' & '.join(v.replace('_', r'\_') for v in row) + r' \\')
    tex += [r'\hline', r'\end{tabular}']
    lines += ['', '## Hedef kullanılmadan yapılan yapı dışlamaları', '',
        'Kohort sırası ve yapı toleransları protokolde önceden sabittir. Eşdeğer veya çözülemeyen '
        'yapılar hedef/hata kullanılmadan dışlanır. Kayıtlar bütün modeller için aynıdır; '
        'mevcut örneklemler zaten görülmüş olduğundan bu temizlik yeni bir kör test iddiası üretmez.', '',
        '| Küme | Özgün N | Denetim sonrası N | Dışlanan |', '|---|---:|---:|---:|']
    for key, audit in evaluation['structural_audit']['datasets'].items():
        lines.append(f'| {key} | {audit["source_rows"]} | {audit["retained_rows"]} | {len(audit["excluded"])} |')
    lines += ['', '## Eş-girdili tam model − RAG’siz kontrol', '',
        '| Küme | Hedef | MAE kazanımı % / AUC farkı | CI95 | Holm-Wilcoxon p | Holm paired-t p |',
        '|---|---|---:|---|---:|---:|']
    contrasts_tex = [r'\begin{tabular}{llrrrr}', r'\hline',
        r'Cohort & Target & Gain/AUC delta & CI95 & Holm W $p$ & Holm $t$ $p$ \\', r'\hline']
    for key, cohort in evaluation['cohorts'].items():
        for prop, values in cohort['properties'].items():
            stat = values['statistics']['full_vs_matched_no_rag']
            classification = prop == 'is_gap_direct'
            effect = (stat['challenger']['ROC_AUC'] - stat['baseline']['ROC_AUC'] if classification
                      and stat['challenger']['ROC_AUC'] is not None and stat['baseline']['ROC_AUC'] is not None
                      else None if classification else stat['gain_percent'])
            interval = stat['improvement_ci95'].get('ROC_AUC') if classification else stat['gain_percent_ci95']
            tests = stat['primary_cluster_paired_tests']
            row = [key, prop, fmt(effect), '--' if interval is None else '[' + ', '.join(map(fmt, interval)) + ']',
                   fmt(tests.get('wilcoxon_p_holm')), fmt(tests.get('paired_t_p_holm'))]
            lines.append('| ' + ' | '.join(row) + ' |')
            contrasts_tex.append(' & '.join(v.replace('_', r'\_') for v in row) + r' \\')
    contrasts_tex += [r'\hline', r'\end{tabular}']
    lines += ['', 'Classification satırındaki Wilcoxon/t testleri Brier kaybını sınar; '
        'AUC için eşleştirilmiş permutation p-değeri JSON’daki ilgili alandadır. '
        'Tüm modellerin metrik CI95 ve ablation karşılaştırmaları evaluation.json içindedir.', '',
        '## Geliştirme verisiyle verilen gerçek yönlendirme kararları', '',
        '| Model | Hedef | Guard seçimi ağırlığı | Karar |', '|---|---|---:|---|']
    policy = read_json(out / 'policy_frozen.json')
    for name, entry in policy['policies'].items():
        model, prop = name.split('__')
        lines.append(f'| {model} | {prop} | {entry["weight"]} | {entry["decision"]} |')
    lines += ['', '## Kalan doğrulama sınırı', '', protocol['new_independent_validation'], '',
        'Bu sürüm mevcut sonuçları gördükten sonra tasarlandığından aynı 2.600 kristal '
        'tekrar untouched olarak adlandırılamaz. Yeni veri üzerinde çalışma yapılacaksa önce bu politika '
        'hash ile kilitlenmeli; kaynak, seçim ve etiket erişim protokolü önceden kaydedilmeli. '
        'Eski örneklemden olumlu alt küme seçilerek bağımsızlık üretilmez.']
    body = '\n'.join(lines) + '\n'
    (out / 'ACADEMIC_CORRECTIONS_V6.md').write_text(body, encoding='utf-8')
    (ROOT / 'ACADEMIC_CORRECTIONS_V6.md').write_text(body, encoding='utf-8')
    (out / 'metrics.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    (out / 'matched_ablation.tex').write_text('\n'.join(contrasts_tex) + '\n', encoding='utf-8')
    advisor = ROOT / 'FRIDAY_ADVISOR_REPORT.md'
    if advisor.exists():
        start, end = '<!-- FAIR_V6_START -->', '<!-- FAIR_V6_END -->'
        old = advisor.read_text(encoding='utf-8')
        backup = out / 'FRIDAY_ADVISOR_REPORT_before_v6.md'
        if not backup.exists():
            backup.write_text(old, encoding='utf-8')
        if start in old:
            begin = old.index(start)
            finish = old.index(end, begin) + len(end)
            old = old[:begin] + old[finish:]
        advisor.write_text(old.rstrip() + '\n\n' + start + '\n\n## Bölüm 6: V6 akademik düzeltmeler\n\n' +
            body.replace('# V6 —', '### V6 —', 1) + '\n' + end + '\n', encoding='utf-8')
    print('[5/5 complete]', out / 'evaluation.json', flush=True)
    print('[honesty] New independent confirmation is PENDING; existing cohorts remain retrospective.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'fit', 'predict', 'score', 'report'), required=True)
    parser.add_argument('--output', type=Path, default=RESEARCH / 'fair_router_v6')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 200:
        raise ValueError('At least 200 bootstrap replicates; settings freeze before fitting.')
    out = args.output.resolve()
    if out == RESEARCH or any(out == x or out in x.parents or x in out.parents
                              for x in (DEV, V3, V4, ADVISOR, MP, JARVIS)):
        raise ValueError('Use a separate new output directory; old caches are immutable.')
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        protocol = prepare(out, args.bootstrap)
        if args.phase == 'fit':
            fit(out, protocol)
        elif args.phase == 'predict':
            predict(out, protocol)
        elif args.phase == 'score':
            score(out, protocol)
        elif args.phase == 'report':
            report(out, protocol)


if __name__ == '__main__':
    main()
