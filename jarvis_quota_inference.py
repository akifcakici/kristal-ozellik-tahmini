"""Size-aware wrapper for the unchanged frozen four-model inference engine.

There is no fitting, threshold search or target reader in prediction. The
original inference engine is reused verbatim: it is already independent of
the cohort row count. Reference volume is calculated only by labels_quota,
after all four predictions and the selected geometry files have been locked.
Nothing runs on import.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from textedge_router.common import read_json, sha256
from true_lockbox_predict import predict_lockbox


VERSION = 'jarvis-quota-frozen-inference-v1'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
METHODS = ('LLM_Prop', 'llmprop_physics_control', 'V3', 'V4')


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _freeze(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Frozen quota-inference definition changed: ' + str(path))
    else:
        _save(path, value)


def _verify(files):
    for name, expected in files.items():
        path = Path(name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('Frozen quota artifact changed: ' + name)


def _csv(path, columns=None):
    result = pd.read_csv(path, usecols=None if columns is None else list(columns),
        dtype=str, keep_default_na=False, na_filter=False)
    if ('material_id' not in result or result.material_id.eq('').any()
            or result.material_id.duplicated().any()):
        raise ValueError('Invalid quota material identities: ' + str(path))
    return result


def validate_quota_protocol(output, protocol):
    """Verify actual frozen sizes; never equate partial cohorts with N=600."""
    output = Path(output).resolve()
    path = output / 'lockbox_protocol.json'
    if read_json(path) != protocol:
        raise ValueError('The supplied quota protocol differs from the committed protocol.')
    if protocol.get('status') != 'inputs_frozen' or not protocol.get('structure_audit_passed'):
        raise ValueError('Quota inputs and strict structural audit must be complete.')
    if protocol.get('strict_prior_seen_id_overlap') != 0:
        raise ValueError('Previously seen material in the new quota lockbox.')
    if set(protocol.get('cohorts', {})) != set(COHORTS):
        raise ValueError('The three declared quota cohorts are required.')
    _verify(protocol['artifacts'])
    rows, union = {}, set()
    for cohort in COHORTS:
        declared = protocol['cohorts'][cohort]
        n = int(declared['rows'])
        if not 2 <= n <= 200:
            raise ValueError('Each quota cohort needs 2..200 genuine rows; do not invent or silently pad rows.')
        directory = output / 'cohorts' / cohort
        blind = _csv(directory / (cohort + '_blind.csv'), ('material_id', 'formula', 'description'))
        audit = _csv(directory / 'structure_audit_inputs.csv', ('material_id', 'formula', 'description', 'cif_structure'))
        if len(blind) != n or blind.material_id.tolist() != audit.material_id.tolist():
            raise ValueError('Quota cohort count/order differs from frozen structural inputs: ' + cohort)
        if (blind.formula.tolist() != audit.formula.tolist() or
                blind.description.tolist() != audit.description.tolist()):
            raise ValueError('Quota scientific input text differs from its structural audit.')
        ids = set(blind.material_id)
        if union & ids:
            raise ValueError('Quota cohorts must be disjoint.')
        union.update(ids)
        rows[cohort] = n
    inputs = _csv(output / 'inputs.csv')
    if len(inputs) != sum(rows.values()) or set(inputs.material_id) != union:
        raise ValueError('Combined quota input inventory is incomplete.')
    return rows


def validate_quota_predictions(output, protocol):
    """Require every four-model row before permitting target calculation."""
    output = Path(output).resolve()
    rows = validate_quota_protocol(output, protocol)
    lock_path = output / 'all_predictions_frozen.json'
    lock = read_json(lock_path)
    _verify(lock['artifacts'])
    if (lock.get('all_four_models_frozen_before_labels') is not True or
            lock.get('lockbox_labels_read') is not False):
        raise ValueError('Quota prediction lock does not certify blindness.')
    for path in (output / 'lockbox_protocol.json', output / 'inputs.csv'):
        if lock['artifacts'].get(str(path.resolve())) != sha256(path):
            raise ValueError('The prediction lock must bind every input and the quota protocol.')
    for cohort, n in rows.items():
        directory = output / 'cohorts' / cohort
        path = directory / 'predictions.csv'
        entry = lock.get('cohorts', {}).get(cohort, {})
        if (int(entry.get('rows', -1)) != n or
                Path(entry.get('predictions', '')).resolve() != path.resolve() or
                lock['artifacts'].get(str(path.resolve())) != sha256(path)):
            raise ValueError('Committed quota prediction count/path changed: ' + cohort)
        pred = _csv(path)
        blind = _csv(directory / (cohort + '_blind.csv'))
        columns = [method + '::volume' for method in METHODS]
        if (len(pred) != n or pred.material_id.tolist() != blind.material_id.tolist()
                or not set(columns).issubset(pred)):
            raise ValueError('Incomplete four-model quota predictions: ' + cohort)
        values = pred[columns].apply(pd.to_numeric, errors='raise').to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite quota predictions; never drop evaluation rows.')
    return rows, lock


def predict_quota(output: Path, protocol: dict, frozen: dict):
    """Run exact old inference numerics on the new frozen, size-aware inputs."""
    output = Path(output).resolve()
    rows = validate_quota_protocol(output, protocol)
    own_path = Path(__file__).resolve()
    if frozen['artifacts'].get(str(own_path)) != sha256(own_path):
        raise ValueError('Quota inference code must be frozen before selection.')
    _verify(frozen['artifacts'])
    definition = {'version': VERSION, 'rows': rows, 'total_rows': sum(rows.values()),
        'input_protocol_sha256': sha256(output / 'lockbox_protocol.json'),
        'frozen_models_sha256': sha256(output / 'frozen_models.json'),
        'adapter_sha256': sha256(own_path),
        'engine': 'unchanged true_lockbox_predict.predict_lockbox',
        'model_refit_or_threshold_search': False}
    definition_path = output / 'quota_inference_definition.json'
    _freeze(definition_path, definition)
    # No fixed 100/300 validation exists in this original engine. Reusing it
    # preserves V3/V4 feature extraction, cached real Qwen calls and inference.
    lock_path = predict_lockbox(output, protocol, frozen)
    validate_quota_predictions(output, protocol)
    lock = read_json(lock_path)
    binding = {'definition_sha256': sha256(definition_path), 'rows': rows,
               'total_rows': sum(rows.values()), 'requested_total': 600}
    if 'quota_inference' in lock:
        if lock['quota_inference'] != binding:
            raise ValueError('Frozen quota inference binding changed.')
        return lock_path
    if any((output / name).exists() for name in ('labels_requested.json', 'labels.csv', 'labels_manifest.json')):
        raise ValueError('Cannot add quota provenance after target access.')
    lock['quota_inference'] = binding
    lock['artifacts'][str(definition_path.resolve())] = sha256(definition_path)
    lock['artifacts'][str(own_path)] = sha256(own_path)
    _save(lock_path, lock)
    print('[quota prediction lock]', sum(rows.values()), 'real rows; targets still unopened.', flush=True)
    return lock_path


def labels_quota(output: Path, protocol: dict, frozen: dict):
    """Compute reference relaxed-cell volumes only after ALL model locks.

    The bulk original source contains other properties, but selection receives
    only its ID/geometry projection. Here the reference is the determinant of
    the unmodified, SHA-bound JARVIS relaxed lattice; it is not an experimental
    volume measurement and is never a model input feature.
    """
    output = Path(output).resolve()
    _verify(frozen['artifacts'])
    rows, lock = validate_quota_predictions(output, protocol)
    lock_path = output / 'all_predictions_frozen.json'
    if not lock.get('quota_inference'):
        raise ValueError('The size-aware four-model prediction binding is missing.')
    marker = {'version': VERSION, 'prediction_lock_sha256': sha256(lock_path),
        'input_protocol_sha256': sha256(output / 'lockbox_protocol.json'),
        'rows': rows, 'total_rows': sum(rows.values()), 'release': protocol['release'],
        'reference': 'absolute determinant of unchanged source relaxed input-cell lattice in angstrom^3',
        'after_all_four_model_predictions': True}
    _freeze(output / 'labels_requested.json', marker)
    target = output / 'labels.csv'
    manifest = output / 'labels_manifest.json'
    if target.exists() and manifest.exists():
        old = read_json(manifest)
        if (old['sha256'] != sha256(target) or old['prediction_lock_sha256'] != sha256(lock_path)
                or old['rows'] != sum(rows.values()) or old['release'] != protocol['release']):
            raise ValueError('Frozen quota reference labels changed.')
        print('[cache] Quota reference volumes already committed.', flush=True)
        return target
    records = []
    for row in _csv(output / 'inputs.csv').itertuples(index=False):
        path = output / 'descriptions' / (str(row.material_id) + '.atoms.json')
        expected = protocol['artifacts'].get(str(path.resolve()))
        if expected is None or sha256(path) != expected:
            raise ValueError('Reference geometry was not frozen before predictions: ' + str(row.material_id))
        atoms = read_json(path)
        matrix = np.asarray(atoms['lattice_mat'], float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError('Invalid frozen source geometry; do not replace the selected crystal.')
        volume = float(abs(np.linalg.det(matrix)))
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError('Invalid reference volume; retain fixed cohort and stop.')
        records.append({'material_id': str(row.material_id), 'volume': volume})
    temporary = target.with_name(target.name + '.tmp')
    pd.DataFrame(records, columns=['material_id', 'volume']).to_csv(temporary, index=False)
    temporary.replace(target)
    _save(manifest, {'version': VERSION, 'sha256': sha256(target),
        'prediction_lock_sha256': sha256(lock_path), 'input_protocol_sha256': marker['input_protocol_sha256'],
        'rows': sum(rows.values()), 'cohorts': rows, 'release': protocol['release'],
        'reference_definition': marker['reference'], 'fetched_after_all_predictions_frozen': False,
        'calculated_after_all_predictions_frozen': True})
    print('[quota labels]', sum(rows.values()), 'reference volumes computed after all prediction locks.', flush=True)
    return target
