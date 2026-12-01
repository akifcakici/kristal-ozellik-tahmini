"""Input-matched volume control with no retrieval, HyDE or language-model calls.

The model sees only cached LLM-Prop volume and allowlisted composition/cell
metadata. True volume is accepted exclusively by ``fit_control`` for named
validation/guard development arrays. All evaluation rows remain predictions,
including rows with unavailable cell metadata (explicit missing indicators).
No functions are run on import.
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from physics_volume_features import (SCHEMA as INPUT_SCHEMA, cell_metadata,
    composition_fractions, radius_snapshot, symmetry_features)
from textedge_router.common import read_json, sha256
from textedge_router.split_keys import composition_key
from textedge_router.structured_predictor import ELEMENTS


VERSION = 'no-rag-physics-control-1'
ALPHAS = (1., 10., 100.)
LOG_LIMITS = tuple(float(np.log(v)) for v in (1.25, 1.5, 2.))
WEIGHTS = (0., .25, .5, .75, 1.)
INPUT_COLUMNS = ('material_id', 'formula', 'description', 'cif_structure', 'baseline_volume')
FORBIDDEN_FEATURES = ('neighbors', 'retrieval', 'HyDE', 'Qwen', 'target_volume',
                      'cell_volume', 'lattice_lengths', 'density', 'coordinates')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def _packages():
    return {name: importlib.metadata.version(name)
        for name in ('numpy', 'scikit-learn', 'joblib', 'pymatgen', 'pymatgen-core')}


def _code():
    root = Path(__file__).resolve().parent
    return {str((root / name).resolve()): sha256(root / name) for name in (
        'advisor_physics_control.py', 'physics_volume_features.py',
        'textedge_router/composition.py', 'textedge_router/split_keys.py',
        'textedge_router/structured_predictor.py')}


def _safe_log(value):
    return math.log(float(value)) if value is not None and np.isfinite(value) and value > 0 else 0.


def control_features(frame, cache_path=None, metadata=None):
    """Return fixed-schema input-only descriptors, optionally checkpointed.

    ``frame`` must have material_id/formula/description/cif_structure and the
    genuine cached ``baseline_volume``. Other columns are never inspected.
    Optional ``metadata`` is an aligned sequence returned by cell_metadata,
    permitting the caller to reuse its already parsed, verified descriptors.
    """
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError('Physics control missing input columns: ' + ', '.join(sorted(missing)))
    inputs = frame.loc[:, list(INPUT_COLUMNS)].copy()
    ids = inputs.material_id.astype(str).to_numpy()
    formula = inputs.formula.astype(str).to_numpy()
    if len(set(ids)) != len(ids) or any(not value for value in ids):
        raise ValueError('Physics control requires unique nonempty material IDs.')
    base = np.asarray(inputs.baseline_volume, float)
    if not np.all(np.isfinite(base) & (base > 0)):
        raise ValueError('Physics control needs finite positive genuine LLM-Prop baselines.')
    input_records = [[str(mid), str(f), str(d), str(cif), float(b)]
        for mid, f, d, cif, b in inputs.itertuples(index=False, name=None)]
    signature = _digest({'version': VERSION, 'inputs': input_records,
        'input_schema': INPUT_SCHEMA, 'source_code': _code(),
        'packages': _packages()})
    cache = None if cache_path is None else Path(cache_path)
    if cache is not None and cache.exists():
        sidecar = Path(str(cache) + '.json')
        if sidecar.exists():
            if read_json(sidecar).get('sha256') != sha256(cache):
                raise ValueError('Physics-control feature cache changed: ' + str(cache))
            with np.load(cache, allow_pickle=False) as saved:
                result = {name: saved[name] for name in saved.files}
            if str(result['signature'].item()) != signature:
                raise ValueError('Physics-control cached inputs/schema changed: ' + str(cache))
            if result['ids'].astype(str).tolist() != ids.tolist():
                raise ValueError('Physics-control cached material order changed.')
            return result
        # The atomic data write can complete just before an interruption of
        # its commit sidecar. No committed cache is discarded; recompute this
        # one unfinished input-only stage and atomically replace its own file.
        print('[resume] Uncommitted no-RAG feature cache; rebuilding this stage.', flush=True)
    if metadata is not None and len(metadata) != len(inputs):
        raise ValueError('Physics-control metadata length differs from input rows.')
    names = ['log_baseline', 'log_baseline_per_occupied_atom', 'log_occupied_atoms',
        'cell_atoms_available', 'log_covalent_basis', 'log_covalent_basis_per_atom',
        'log_baseline_per_covalent_basis', 'covalent_available',
        'log_ionic_basis_per_atom', 'log_baseline_per_ionic_basis', 'ionic_available',
        'element_count', 'composition_entropy', 'largest_atomic_fraction']
    names += ['symmetry_' + str(i) for i in range(24)]
    names += ['fraction_' + symbol for symbol in ELEMENTS]
    # Same atom/composition information budget, with explicit size interactions.
    # This is a composition/physics calibration baseline, never a donor model.
    names += ['fraction_times_log_atoms_' + symbol for symbol in ELEMENTS]
    X, atoms, available = [], [], []
    radii = radius_snapshot()
    for index, (_, f, description, cif, b) in enumerate(tqdm(input_records,
            desc='No-RAG physics input descriptors', unit='crystal')):
        meta = (cell_metadata(f, cif, description) if metadata is None else metadata[index])
        if meta.get('schema') != INPUT_SCHEMA:
            raise ValueError('Physics-control metadata schema differs from verified input schema.')
        n = meta.get('n_atoms')
        valid = bool(meta.get('valid') and n is not None and np.isfinite(n) and n > 0)
        cov = meta.get('covalent_basis')
        ion = meta.get('ionic_basis')
        cov_valid = bool(valid and meta.get('covalent_available') and cov is not None and np.isfinite(cov) and cov > 0)
        ion_valid = bool(valid and meta.get('ionic_available') and ion is not None and np.isfinite(ion) and ion > 0)
        fractions = composition_fractions(f).astype(float)
        sym, _ = symmetry_features(description)
        nonzero = fractions[fractions > 0]
        log_atoms = _safe_log(n) if valid else 0.
        row = [_safe_log(b), _safe_log(b / n) if valid else 0., log_atoms, float(valid),
            _safe_log(cov) if cov_valid else 0., _safe_log(cov / n) if cov_valid else 0.,
            _safe_log(b / cov) if cov_valid else 0., float(cov_valid),
            _safe_log(ion / n) if ion_valid else 0., _safe_log(b / ion) if ion_valid else 0.,
            float(ion_valid), float(len(nonzero)), float(-np.sum(nonzero * np.log(nonzero))),
            float(fractions.max())]
        X.append(np.concatenate((row, sym, fractions, fractions * log_atoms)))
        atoms.append(float(n) if valid else 0.)
        available.append(valid)
    X = np.asarray(X, dtype=float)
    if X.shape != (len(ids), len(names)) or not np.isfinite(X).all():
        raise ValueError('Nonfinite or wrong-shaped no-RAG physics descriptors.')
    result = {'X': X, 'ids': ids.astype(str), 'formula': formula.astype(str),
        'base': base, 'n_atoms': np.asarray(atoms), 'physics_valid': np.asarray(available, bool),
        'names': np.asarray(names, str), 'signature': np.asarray(signature),
        'radius_snapshot_sha256': np.asarray(_digest(radii))}
    if cache is not None:
        _npz(cache, **result)
        _save(str(cache) + '.json', {'version': VERSION, 'input_signature': signature,
            'sha256': sha256(cache), 'rows': len(ids), 'source_columns': list(INPUT_COLUMNS),
            'forbidden_features': list(FORBIDDEN_FEATURES), 'no_evaluation_labels_read': True})
    return result


def _features_signature(features):
    return {'input_signature': str(np.asarray(features['signature']).item()),
        'ids': features['ids'].astype(str).tolist(),
        'names': features['names'].astype(str).tolist(),
        'X_sha256': hashlib.sha256(np.ascontiguousarray(features['X'], dtype=np.float64).tobytes()).hexdigest(),
        'baseline': np.asarray(features['base'], float).tolist()}


def verify_control(output_path, policy=None):
    output = Path(output_path)
    if policy is None:
        policy = read_json(output / 'control_policy_frozen.json')
    if policy.get('version') != VERSION:
        raise ValueError('Unsupported no-RAG physics-control policy schema.')
    for filename, expected in policy['artifacts'].items():
        path = Path(filename)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('Frozen no-RAG control artifact changed: ' + filename)
    if policy['packages'] != _packages():
        raise ValueError('Frozen no-RAG control runtime packages changed.')
    return policy


def fit_control(validation_features, validation_y, guard_features, guard_y, output_path):
    """Validation-only grouped fitting, then guard-only baseline mixture.

    Guard is development selection and is never presented as an independent
    test. One global guard blend is chosen by MAE; no retrieval-dependent gate
    is available. All evaluation predictions require this policy to exist.
    """
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    v, g = validation_features, guard_features
    y, gy = np.asarray(validation_y, float), np.asarray(guard_y, float)
    if len(y) != len(v['ids']) or len(gy) != len(g['ids']):
        raise ValueError('Control development target/input lengths differ.')
    if np.intersect1d(v['ids'], g['ids']).size:
        raise ValueError('Control validation/guard IDs overlap.')
    if v['names'].tolist() != g['names'].tolist():
        raise ValueError('Control validation/guard feature schemas differ.')
    development = {'version': VERSION, 'validation': _features_signature(v),
        'guard': _features_signature(g), 'validation_y': [float(a) if np.isfinite(a) else None for a in y],
        'guard_y': [float(a) if np.isfinite(a) else None for a in gy], 'code': _code(), 'packages': _packages()}
    signature = _digest(development)
    frozen_path = output / 'control_policy_frozen.json'
    if frozen_path.exists():
        policy = verify_control(output)
        if policy['development_signature'] != signature:
            raise ValueError('No-RAG control development inputs changed after freezing.')
        print('[cache] No-RAG physics control already frozen; no refit.', flush=True)
        return policy
    if (output / 'evaluation_started.json').exists():
        raise ValueError('Cannot fit control after its evaluation phase started.')
    usable = np.isfinite(y) & (y > 0) & np.isfinite(v['base']) & (v['base'] > 0)
    groups = np.array([composition_key(f) for f in v['formula']])
    if usable.sum() < 30 or len(np.unique(groups[usable])) < 5:
        raise ValueError('Control needs 30 positive validation labels and 5 composition groups.')
    indices = np.flatnonzero(usable)
    folds = list(GroupKFold(5).split(v['X'][usable], y[usable], groups[usable]))
    trials = []
    print('[control] Validation-only no-RAG log-residual fitting; guard chooses mixture.', flush=True)
    for alpha in tqdm(ALPHAS, desc='No-RAG control grouped CV'):
        checkpoint = output / ('oof_alpha_' + str(alpha) + '.npz')
        completed, correction = 0, np.full(len(y), np.nan)
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as old:
                if str(old['development_signature'].item()) != signature:
                    raise ValueError('Control OOF development checkpoint differs.')
                completed, correction = int(old['completed'].item()), old['correction']
        for fold, (train, heldout) in enumerate(folds):
            if fold < completed:
                continue
            tr, va = indices[train], indices[heldout]
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(v['X'][tr], np.log(y[tr] / v['base'][tr]))
            correction[va] = model.predict(v['X'][va])
            _npz(checkpoint, correction=correction, completed=np.asarray(fold + 1),
                development_signature=np.asarray(signature))
        for limit in LOG_LIMITS:
            prediction = v['base'][usable] * np.exp(np.clip(correction[usable], -limit, limit))
            trials.append({'alpha': alpha, 'log_limit': limit,
                'validation_oof_mae': float(np.mean(np.abs(y[usable] - prediction)))})
    trials.sort(key=lambda row: (row['validation_oof_mae'], -row['alpha'], row['log_limit']))
    selected = trials[0]
    model = make_pipeline(StandardScaler(), Ridge(alpha=selected['alpha']))
    model.fit(v['X'][usable], np.log(y[usable] / v['base'][usable]))
    guard_valid = np.isfinite(gy) & (gy > 0)
    if not guard_valid.any():
        raise ValueError('No positive real guard labels for control selection.')
    gc = np.clip(model.predict(g['X']), -selected['log_limit'], selected['log_limit'])
    guard_trials = []
    for weight in WEIGHTS:
        prediction = g['base'] * np.exp(weight * gc)
        guard_trials.append({'weight': weight,
            'guard_mae': float(np.mean(np.abs(gy[guard_valid] - prediction[guard_valid])))})
    guard_trials.sort(key=lambda row: (row['guard_mae'], row['weight']))
    chosen = guard_trials[0]
    model_path = output / 'control_model.joblib'
    temporary = Path(str(model_path) + '.tmp')
    joblib.dump(model, temporary)
    temporary.replace(model_path)
    _save(output / 'development_snapshot.json', development)
    _save(output / 'development_trials.json', {'validation': trials, 'guard': guard_trials})
    paths = [model_path, output / 'development_snapshot.json', output / 'development_trials.json']
    artifacts = {str(p.resolve()): sha256(p) for p in paths}
    artifacts.update(_code())
    policy = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'development_signature': signature, 'feature_names': v['names'].astype(str).tolist(),
        'model_path': str(model_path.resolve()), 'validation_selection': selected,
        'guard_selection': chosen, 'fit_rows': int(usable.sum()),
        'fit_composition_groups': int(len(np.unique(groups[usable]))),
        'validation_ids': v['ids'].astype(str).tolist(), 'guard_ids': g['ids'].astype(str).tolist(),
        'fitting': 'validation-only composition-grouped Ridge log residual',
        'selection': 'validation grouped OOF MAE; guard development-only global log mixture',
        'no_rag': True, 'no_qwen': True, 'no_hyde': True,
        'excluded_inputs': list(FORBIDDEN_FEATURES),
        'evaluation_targets_used_for_fit_or_selection': False,
        'guard_is_independent_test': False, 'packages': _packages(), 'artifacts': artifacts}
    _save(frozen_path, policy)
    print('[control] Frozen no-RAG physics policy; guard weight', chosen['weight'],
        'guard MAE', chosen['guard_mae'], flush=True)
    return policy


def predict_control(features, output_path, policy=None):
    """Apply a verified frozen control to every row, without labels or refitting."""
    policy = verify_control(output_path, policy)
    if features['names'].astype(str).tolist() != policy['feature_names']:
        raise ValueError('No-RAG control prediction feature schema differs.')
    model = joblib.load(policy['model_path'])
    correction = np.clip(model.predict(features['X']),
        -policy['validation_selection']['log_limit'], policy['validation_selection']['log_limit'])
    prediction = np.asarray(features['base'], float) * np.exp(policy['guard_selection']['weight'] * correction)
    if not np.all(np.isfinite(prediction) & (prediction > 0)):
        raise ValueError('Invalid frozen no-RAG control volume prediction.')
    return prediction
