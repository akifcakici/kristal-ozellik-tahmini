"""Inference-only four-model volume comparison on a newly frozen lockbox.

This module never fits, tunes, reads lockbox labels or modifies old experiment
caches. Fresh Qwen responses, query embeddings, retrieval features and official
LLM-Prop raw inference are checkpointed inside the NEW lockbox directory.
Importing this file performs no inference. Only predict_lockbox runs the work.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from advisor_physics_control import control_features, predict_control, verify_control
from physics_volume_runtime import (Sources, DEV, V3, TRAIN, INPUTS, ARMS,
    digest as physics_digest, frame as physics_frame)
from physics_volume_router import verify_policy, physics_prediction, blend
from textedge_router.common import ROOT, read_json, sha256, write_csv


VERSION = 'true-lockbox-four-volume-models-1'
COHORTS = ('standard', 'composition_ood', 'structural_stress')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, default=str).encode('utf-8')).hexdigest()


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        allow_nan=False, default=str), encoding='utf-8')
    temporary.replace(path)
    return value


def _npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _csv(path, columns=None):
    rows = pd.read_csv(path, usecols=None if columns is None else list(columns),
        dtype=str, keep_default_na=False, na_filter=False)
    if rows.material_id.eq('').any() or rows.material_id.duplicated().any():
        raise ValueError('Empty/duplicate lockbox IDs: ' + str(path))
    return rows


def _verify(files):
    for name, expected in files.items():
        path = Path(name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('Frozen lockbox input/model changed: ' + name)


def _required(files, path):
    path = Path(path).resolve()
    expected = files.get(str(path))
    if expected is None:
        raise ValueError('Required inference artifact was not frozen before selection: ' + str(path))
    if sha256(path) != expected:
        raise ValueError('Required frozen inference artifact changed: ' + str(path))
    return path


def _copy(source, target, hardlink=False):
    """Create a private new input or a read-only-use link to fixed train data."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise ValueError('Lockbox working input differs from its frozen source: ' + str(target))
        return
    temporary = Path(str(target) + '.tmp')
    if temporary.exists():
        if sha256(source) == sha256(temporary):
            temporary.replace(target)
            return
        # This name is only the uncommitted NEW working copy, never an old
        # cache or model path. Removing a partial hardlink name leaves its
        # original immutable source inode intact.
        temporary.unlink()
    if hardlink:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
    else:
        shutil.copyfile(source, temporary)
    temporary.replace(target)


def _frozen_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Interrupted lockbox inference definition changed: ' + str(path))
    else:
        _save(path, value)


@contextmanager
def _fresh_queries(directory, qwen_db):
    """Temporarily redirect only query outputs; old modules/files stay fixed."""
    import semantic_volume_experiment as source
    import qwen_research_cache as qwen
    previous = source.OUT, qwen.DB
    source.OUT, qwen.DB = Path(directory), Path(qwen_db)
    try:
        yield source
    finally:
        source.OUT, qwen.DB = previous


def _baseline(split, directory, frozen_files):
    """Official volume checkpoint and old frozen normalization, volume only."""
    from textedge_router.official_llmprop import infer
    inputs = directory / f'{split}_blind.csv'
    checkpoint = ROOT / 'external/LLM-Prop/official_artifacts/paper_release/checkpoints/llmprop_volume_prediction_best_checkpoint.pt'
    normalization = ROOT / 'results/real_research/textedge_public/normalization_frozen.json'
    _required(frozen_files, checkpoint)
    _required(frozen_files, normalization)
    signature = {'version': VERSION, 'input_sha256': sha256(inputs),
        'checkpoint_sha256': sha256(checkpoint), 'normalization_sha256': sha256(normalization),
        'property': 'volume', 'official_max_length': 888, 'batch_size': 8}
    _frozen_json(directory / 'volume_baseline_definition.json', signature)
    target = directory / f'llmprop_{split}.csv'
    receipt = Path(str(target) + '.manifest.json')
    if target.exists() and receipt.exists():
        manifest = read_json(receipt)
        if manifest.get('sha256') != sha256(target) or manifest.get('definition_sha256') != _digest(signature):
            raise ValueError('Committed lockbox LLM-Prop baseline changed.')
        result = _csv(target, ('material_id', 'prediction_volume'))
    else:
        raw_path = directory / f'llmprop_{split}_volume_raw.csv'
        raw_receipt = Path(str(raw_path) + '.manifest.json')
        if raw_path.exists() and raw_receipt.exists():
            if read_json(raw_receipt).get('sha256') != sha256(raw_path):
                raise ValueError('Committed real LLM-Prop raw file has no valid checksum.')
            raw = _csv(raw_path, ('material_id', 'raw_prediction_volume'))
        else:
            raw = infer(inputs, 'volume', raw_path, batch_size=8, max_length=888,
                        checkpoint=checkpoint)
        norm = read_json(normalization)['normalizers']['volume']
        raw_values = pd.to_numeric(raw['raw_prediction_volume'], errors='raise').to_numpy(float)
        values = raw_values * norm['scale'] + norm['offset']
        result = pd.DataFrame({'material_id': raw.material_id.astype(str), 'prediction_volume': values})
        write_csv(result, target, synthetic=False, role='real frozen-checkpoint volume inference',
                  definition_sha256=_digest(signature))
    if result.material_id.tolist() != _csv(inputs).material_id.tolist():
        raise ValueError('Lockbox baseline IDs/order do not match frozen inputs.')
    values = pd.to_numeric(result.prediction_volume, errors='raise').to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite real LLM-Prop baseline; no synthetic replacement allowed.')
    return values


def _residual_models():
    names = []
    for semantic in (False, True):
        for loss in ('absolute_error', 'squared_error'):
            for leaf in (15, 31):
                names.append(f'residual_semantic{semantic}_{loss}_leaf{leaf}')
        for alpha in (10., 100., 1000.):
            names.append(f'residual_ridge_semantic{semantic}_a{alpha}')
    return names


def _residual_inference(split, directory, frozen_files):
    """Exact old feature designs and saved estimators, with no .fit fallback."""
    import semantic_volume_experiment as source
    paths = {name: _required(frozen_files, DEV / (name + '.joblib')) for name in _residual_models()}
    signature = {'models': {name: sha256(path) for name, path in paths.items()},
        'input_sha256': sha256(directory / f'{split}_blind.csv'),
        'baseline_sha256': sha256(directory / f'llmprop_{split}.csv'),
        'first254_vectors_sha256': sha256(directory / f'{split}_dense.npy')}
    target = directory / f'{split}_residual.npz'
    receipt = Path(str(target) + '.json')
    if target.exists() and receipt.exists():
        manifest = read_json(receipt)
        if manifest['definition'] != signature or manifest['sha256'] != sha256(target):
            raise ValueError('Lockbox frozen residual-prediction cache changed.')
        return
    rows = _csv(directory / f'{split}_blind.csv')
    base = pd.to_numeric(_csv(directory / f'llmprop_{split}.csv').prediction_volume, errors='raise').to_numpy(float)
    structural = source.structural(rows, base)
    dense = np.load(directory / f'{split}_dense.npy', allow_pickle=False)
    result = {}
    for name, path in tqdm(paths.items(), desc=split + ' frozen residual estimators'):
        design = np.column_stack((structural, dense)) if 'semanticTrue' in name else structural
        model = joblib.load(path)
        result[name] = base + model.predict(design)
    if any(not np.isfinite(values).all() for values in result.values()):
        raise ValueError('Frozen train-residual estimators returned nonfinite values.')
    _npz(target, **result)
    _save(receipt, {'definition': signature, 'sha256': sha256(target), 'refit': False})


def _retrieval_keys():
    return {'nearest', 'qwen_allowed'} | {
        f'g{gw}_h{hw}_k{k}_t{temperature}'
        for gw in (0., .25, .5, .75, 1.) for hw in (0., .25, .5)
        for k in (1, 4, 8, 16, 32) for temperature in (.02, .1)}


def _validate_retrieval(path, rows, checkpoint=False):
    """Validate every array, not only an NPZ directory that could be partial."""
    expected = _retrieval_keys()
    with np.load(path, allow_pickle=False) as saved:
        fields = set(saved.files)
        completed = int(saved['completed'].item()) if checkpoint else rows
        if not 0 <= completed <= rows:
            raise ValueError('Invalid retrieval checkpoint completed-row count.')
        if checkpoint:
            fields.discard('completed')
        if fields != expected:
            raise ValueError('Incomplete retrieval candidate-family schema.')
        for name in fields:
            values = saved[name]
            if values.shape != (rows,):
                raise ValueError('Retrieval candidate row count changed.')
            prefix = values if name in ('nearest', 'qwen_allowed') else values[:completed]
            if not np.isfinite(prefix).all():
                raise ValueError('Incomplete real retrieval candidate values.')


def _quarantine_uncommitted(path):
    """Preserve an unfinished NEW file rather than overwriting its evidence."""
    path = Path(path)
    if not path.exists():
        return
    tag = sha256(path)[:16]
    target = path.with_name(path.name + '.uncommitted-' + tag)
    if target.exists():
        target = path.with_name(path.name + '.uncommitted-' + tag + '-' +
            datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f'))
    path.replace(target)
    print('[resume] Retained incomplete new retrieval file:', target.name, flush=True)


def _new_query_features(split, directory, output, frozen_files, qwen_digest):
    import publication_benchmark as publication
    import stacked_volume_router as stack
    import qwen_research_cache as qwen
    from semantic_encoder import cached_encode, MODEL_ID, REVISION, MODEL_PATH
    rows = _csv(directory / f'{split}_blind.csv')
    publication.strict_model_inputs(rows)
    _required(frozen_files, MODEL_PATH / 'model.safetensors')
    _required(frozen_files, MODEL_PATH / 'onnx/model_O3.onnx')
    train_manifest = read_json(DEV / 'train_dense.npy.json')
    if (train_manifest.get('model') != MODEL_ID or train_manifest.get('revision') != REVISION or
            train_manifest.get('backend') != 'onnx_O3_fp32' or not train_manifest.get('complete')):
        raise ValueError('Embedding representation differs from the frozen training corpus.')
    _copy(_required(frozen_files, DEV / 'train_dense.npy'), directory / 'train_dense.npy', hardlink=True)
    _copy(_required(frozen_files, DEV / 'hyde_trigger.json'), directory / 'hyde_trigger.json')
    text = (rows.formula + ' ' + rows.description).tolist()
    cached_encode(text, directory / f'{split}_dense.npy', max_tokens=254)
    definition = {'version': VERSION, 'inputs_sha256': sha256(directory / f'{split}_blind.csv'),
        'qwen_model_digest': qwen_digest, 'embedding_model': MODEL_ID, 'embedding_revision': REVISION,
        'train_dense_sha256': frozen_files[str((DEV / 'train_dense.npy').resolve())],
        'hyde_trigger_sha256': frozen_files[str((DEV / 'hyde_trigger.json').resolve())],
        'frozen_artifacts_sha256': _digest(frozen_files)}
    _frozen_json(directory / 'query_definition.json', definition)
    receipt_path = directory / 'retrieval_stage_committed.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt['definition'] != definition:
            raise ValueError('Committed retrieval definition differs on resume.')
        _verify(receipt['artifacts'])
        _validate_retrieval(directory / f'{split}_retrieval.npz', len(rows))
        print('[cache]', split, 'committed real query/retrieval stage reused.', flush=True)
    else:
        target = directory / f'{split}_retrieval.npz'
        checkpoint = directory / f'{split}_retrieval.checkpoint.npz'
        for path, is_checkpoint in ((target, False), (checkpoint, True)):
            if path.exists():
                try:
                    _validate_retrieval(path, len(rows), is_checkpoint)
                    if not is_checkpoint and any(not p.exists() for p in (
                            directory / f'{split}_retrieval_dense.npy',
                            directory / f'{split}_retrieval_dense.npy.json',
                            directory / f'qwen_{split}_decisions.json')):
                        raise ValueError('Retrieval finished without complete genuine query caches.')
                except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
                    _quarantine_uncommitted(path)
        with _fresh_queries(directory, output / 'inference/qwen_responses.sqlite3') as source:
            # Contains retrieval and genuine Qwen calls only. No model fitting
            # or policy selection functions are invoked, even on resume.
            source.retrieval_candidates(split)
        _validate_retrieval(target, len(rows))
    decisions_path = directory / f'qwen_{split}_decisions.json'
    decisions = read_json(decisions_path)
    if set(decisions) != set(rows.material_id) or any(
            d.get('synthetic') is not False or d.get('model') != 'qwen3:4b' or
            d.get('model_digest') != qwen_digest for d in decisions.values()):
        raise ValueError('Fresh Qwen decisions do not match the frozen model/IDs.')
    hyde_count = sum(bool(decisions[mid].get('hypothesis', '').strip()) for mid in rows.material_id)
    hyde_path = directory / f'{split}_hyde_dense.npy'
    if hyde_count == 0 and not hyde_path.exists():
        # An empty array records zero actual HyDE requests, never a fabricated
        # hypothesis or a substitute embedding for an unavailable real answer.
        temporary = Path(str(hyde_path) + '.tmp')
        with temporary.open('wb') as stream:
            np.save(stream, np.empty((0, 384), dtype=np.float32))
        temporary.replace(hyde_path)
    if np.load(hyde_path, mmap_mode='r').shape != (hyde_count, 384):
        raise ValueError('Real HyDE cache coverage/shape differs from Qwen decisions.')
    if hyde_count:
        manifest = read_json(Path(str(hyde_path) + '.json'))
        hypotheses = [decisions[mid]['hypothesis'] for mid in rows.material_id
                      if decisions[mid].get('hypothesis', '').strip()]
        text_sha = hashlib.sha256(json.dumps(hypotheses, ensure_ascii=False).encode()).hexdigest()
        if (not manifest.get('complete') or manifest.get('sha256') != sha256(hyde_path) or
                manifest.get('text_sha256') != text_sha or manifest.get('model') != MODEL_ID or
                manifest.get('revision') != REVISION or manifest.get('backend') != 'onnx_O3_fp32'):
            raise ValueError('Real HyDE vectors do not match frozen embedding/hypothesis provenance.')
    if not receipt_path.exists():
        files = [directory / f'{split}_retrieval.npz', decisions_path, hyde_path,
                 directory / f'{split}_retrieval_dense.npy',
                 directory / f'{split}_retrieval_dense.npy.json', directory / 'query_definition.json']
        if hyde_count:
            files.append(Path(str(hyde_path) + '.json'))
        _save(receipt_path, {'definition': definition,
            'artifacts': {str(path.resolve()): sha256(path) for path in files},
            'no_target_labels_loaded': True, 'train_only_donors': True})
    _residual_inference(split, directory, frozen_files)
    # This pure-neighbor arm reads the original train matrix, not an expanded
    # test-inclusive corpus. source.OUT has already been restored to DEV.
    publication.arm_neighbors(split, directory)
    previous = stack.OUT
    stack.OUT = directory / 'stack_features'
    stack.OUT.mkdir(parents=True, exist_ok=True)
    try:
        X, nearest, names, ids = stack.meta_features(split, directory)
    finally:
        stack.OUT = previous
    return X, nearest, names, ids


class _FrozenPhysicsSources(Sources):
    """Apply the unmodified v4 extractor to NEW inputs and old train metadata."""
    def __init__(self, output, v4, frozen_files, cohorts_manifest, frozen_manifest):
        self.publication = output / 'inference'
        self.output = output / 'inference/v4_features'
        self.output.mkdir(parents=True, exist_ok=True)
        self.candidates = output / 'inputs.csv'
        self.base_protocol = {'qwen_model_digest': frozen_manifest['qwen_model_digest']}
        self.v4, self.files = v4, frozen_files
        self._train, self._candidate_frame = None, None
        generated = []
        for split in COHORTS:
            directory = self.publication / 'cohorts' / split
            generated += [directory / f'{split}_blind.csv', directory / 'predictions.csv',
                directory / f'{split}_retrieval_dense.npy', directory / f'{split}_retrieval_dense.npy.json',
                directory / f'{split}_hyde_dense.npy', directory / f'qwen_{split}_decisions.json',
                directory / f'{split}_retrieval.npz', directory / 'publication_neighbor_arms.npz']
        self.config = {'adapter_version': VERSION, 'sources': dict(frozen_files),
            'cohorts_manifest_sha256': _digest(cohorts_manifest),
            'frozen_models_sha256': _digest(frozen_manifest), 'qwen_model_digest': frozen_manifest['qwen_model_digest']}
        self.config['sources'].update({str(path.resolve()): sha256(path) for path in generated})
        self.signature = physics_digest(self.config)
        _frozen_json(self.output / 'inference_sources.json', self.config)

    def corpus(self):
        if self._train is not None:
            return self._train
        path = _required(self.files, self.v4 / 'train_physics.npz')
        manifest_path = _required(self.files, Path(str(path) + '.json'))
        manifest = read_json(manifest_path)
        policy = read_json(self.v4 / 'router_policy_frozen.json')
        if manifest.get('sha256') != sha256(path) or manifest.get('signature') != policy['source_signature']:
            raise ValueError('Existing v4 train-physics metadata provenance changed.')
        with np.load(path, allow_pickle=False) as saved:
            data = {name: saved[name] for name in saved.files}
        self.train_index = {str(mid): i for i, mid in enumerate(data['ids'])}
        self.embeddings = np.load(_required(self.files, DEV / 'train_dense.npy'), mmap_mode='r')
        if self.embeddings.shape != (len(self.train_index), 384):
            raise ValueError('Old train vectors and frozen physics metadata are misaligned.')
        donor = physics_frame(_required(self.files, DEV / 'llmprop_residual_train.csv'),
                              ('material_id', 'prediction_volume'))
        if donor.material_id.duplicated().any() or not set(donor.material_id).issubset(self.train_index):
            raise ValueError('Real residual donors are not unique training IDs.')
        residual = np.full(len(data['ids']), np.nan)
        for mid, value in zip(donor.material_id, pd.to_numeric(donor.prediction_volume, errors='coerce')):
            i = self.train_index[mid]
            if np.isfinite(value) and value > 0 and np.isfinite(data['volume'][i]) and data['volume'][i] > 0:
                residual[i] = np.log(data['volume'][i] / value)
        data['donor_log_residual'] = residual
        self._train = data
        return data


def predict_lockbox(output: Path, cohorts_manifest: dict, frozen_manifest: dict):
    """Freeze all four volume predictions before the acquisition label phase.

    Required frozen_manifest keys: artifacts (absolute filename -> SHA256),
    v4_output, control_output, qwen_model_digest. Acquisition must already have
    committed output/inputs.csv plus three cohort blind/audit CSV pairs. Return
    the Path of all_predictions_frozen.json. No held-out labels are read here.
    """
    output = Path(output).resolve()
    v4 = Path(frozen_manifest['v4_output']).resolve()
    control_dir = Path(frozen_manifest['control_output']).resolve()
    if output == v4 or v4 in output.parents or output in v4.parents:
        raise ValueError('Lockbox outputs must not overlap frozen v4 caches.')
    if output == control_dir or control_dir in output.parents or output in control_dir.parents:
        raise ValueError('Lockbox outputs must not overlap frozen control caches.')
    files = frozen_manifest['artifacts']
    _verify(files)
    _required(files, Path(__file__))
    policy = verify_policy(v4)
    control_policy = verify_control(control_dir)
    for path in (v4 / 'router_policy_frozen.json', v4 / 'log_volume_expert.joblib',
                 v4 / 'train_physics.npz', v4 / 'train_physics.npz.json',
                 control_dir / 'control_policy_frozen.json', control_dir / 'control_model.joblib',
                 V3 / 'router_policy_frozen.json', V3 / 'stacked_model.joblib',
                 DEV / 'train_dense.npy.json', TRAIN):
        _required(files, path)
    lock_path = output / 'all_predictions_frozen.json'
    definition = {'version': VERSION, 'cohorts_manifest_sha256': _digest(cohorts_manifest),
        'frozen_manifest_sha256': _digest(frozen_manifest), 'inputs_sha256': sha256(output / 'inputs.csv'),
        'properties': ['volume'], 'other_targets': 'not reevaluated in this volume-only lockbox',
        'refitting_or_policy_changes': False}
    _frozen_json(output / 'inference_protocol.json', definition)
    if lock_path.exists():
        saved = read_json(lock_path)
        if saved['definition'] != definition:
            raise ValueError('Committed lockbox predictions have different frozen definitions.')
        _verify(saved['artifacts'])
        print('[cache] Four-model volume lockbox predictions already frozen.', flush=True)
        return lock_path
    if any((output / name).exists() for name in ('labels.csv', 'labels_manifest.json',
                                                'labels_requested.json', 'labels_opened.json')):
        raise ValueError('Cannot create lockbox predictions after held-out labels were opened.')
    import publication_benchmark as publication
    import stacked_volume_router as stack
    from qwen_research_cache import model_digest
    expected_qwen = frozen_manifest['qwen_model_digest']
    if model_digest() != expected_qwen:
        raise ValueError('Ollama qwen3:4b weights differ from the frozen v3/v4 model digest.')
    train = _csv(TRAIN, ('material_id', 'formula'))
    all_ids, input_paths = set(), []
    for split in COHORTS:
        src = output / 'cohorts' / split
        blind = _csv(src / f'{split}_blind.csv', INPUTS[:3])
        audit = _csv(src / 'structure_audit_inputs.csv', INPUTS)
        if (blind.material_id.tolist() != audit.material_id.tolist() or
                blind.formula.tolist() != audit.formula.tolist() or
                blind.description.tolist() != audit.description.tolist()):
            raise ValueError('Lockbox blind and structure-audit rows differ: ' + split)
        ids = set(blind.material_id)
        if all_ids & ids or ids & set(train.material_id):
            raise ValueError('Lockbox cohorts/train overlap by material identity.')
        all_ids.update(ids)
        input_paths += [src / f'{split}_blind.csv', src / 'structure_audit_inputs.csv']
        directory = output / 'inference/cohorts' / split
        directory.mkdir(parents=True, exist_ok=True)
        _copy(src / f'{split}_blind.csv', directory / f'{split}_blind.csv')
    frozen_input_sha = {str(path.resolve()): sha256(path) for path in input_paths}
    _frozen_json(output / 'inference_input_checksums.json', frozen_input_sha)
    v3_policy = read_json(V3 / 'router_policy_frozen.json')
    stack.verify(v3_policy)
    v3_model = joblib.load(V3 / 'stacked_model.joblib')
    print('[predict] Volume only: genuine LLM-Prop, frozen V3, frozen V4, frozen no-RAG control.', flush=True)
    for split in COHORTS:
        directory = output / 'inference/cohorts' / split
        _baseline(split, directory, files)
        X, nearest, names, ids = _new_query_features(split, directory, output, files, expected_qwen)
        if names != v3_policy['feature_names']:
            raise ValueError('Frozen V3 feature schema differs on new lockbox inputs.')
        correction = stack._predict(v3_model, X)
        v3_values, changed = stack._route(X[:, 0], correction, nearest, v3_policy['rule'])
        stage = pd.DataFrame({'material_id': ids, 'LLM_Prop::volume': X[:, 0], 'V3::volume': v3_values})
        stage_path = directory / 'predictions.csv'
        if stage_path.exists():
            previous = _csv(stage_path)
            if previous.material_id.tolist() != list(ids) or not np.allclose(
                    previous[['LLM_Prop::volume', 'V3::volume']].astype(float),
                    stage[['LLM_Prop::volume', 'V3::volume']], rtol=0, atol=1e-12):
                raise ValueError('Frozen old-model inference changed during lockbox resume.')
        else:
            write_csv(stage, stage_path, synthetic=False, frozen_models=True)
    physics = _FrozenPhysicsSources(output, v4, files, cohorts_manifest, frozen_manifest)
    physics_model = joblib.load(v4 / 'log_volume_expert.joblib')
    prediction_paths = []
    for split in COHORTS:
        directory = output / 'inference/cohorts' / split
        final_path = output / 'cohorts' / split / 'predictions.csv'
        final_manifest = Path(str(final_path) + '.manifest.json')
        if final_path.exists() and final_manifest.exists():
            record = read_json(final_manifest)
            if (record.get('sha256') != sha256(final_path) or
                    record.get('inference_definition_sha256') != _digest(definition)):
                raise ValueError('Committed final lockbox prediction changed.')
            prediction_paths += [final_path, final_manifest]
            continue
        features = physics.features(split)
        if features['names'].tolist() != policy['feature_names']:
            raise ValueError('Frozen V4 physical feature schema differs on lockbox.')
        stage = _csv(directory / 'predictions.csv').set_index('material_id').loc[features['ids']]
        baseline = pd.to_numeric(stage['LLM_Prop::volume'], errors='raise').to_numpy(float)
        v3_values = pd.to_numeric(stage['V3::volume'], errors='raise').to_numpy(float)
        proposal, _ = physics_prediction(physics_model, features, policy['validation_selection']['log_limit'])
        v4_values, active = blend(v3_values, proposal, features, policy['rule'])
        rows = _csv(output / 'cohorts' / split / 'structure_audit_inputs.csv', INPUTS)
        if rows.material_id.tolist() != features['ids'].tolist():
            raise ValueError('Control and V4 query material orders differ.')
        rows['baseline_volume'] = baseline
        control_feature = control_features(rows, output / 'inference/control_features' / (split + '.npz'))
        control_values = predict_control(control_feature, control_dir, control_policy)
        result = stage.reset_index()
        result['V4::volume'] = v4_values
        result['llmprop_physics_control::volume'] = control_values
        result['physics_available'] = features['physics_valid']
        result['v4_gate_selected'] = active
        result['v4_changed_vs_v3'] = np.abs(v4_values - v3_values) > 1e-8
        result['occupied_atoms'] = features['n_atoms']
        if not np.isfinite(result[['LLM_Prop::volume', 'V3::volume', 'V4::volume',
                                   'llmprop_physics_control::volume']].astype(float)).all().all():
            raise ValueError('Incomplete four-model volume prediction; no row dropping allowed.')
        write_csv(result, final_path, synthetic=False, inference_definition_sha256=_digest(definition),
            properties=['volume'], policy_refit=False, labels_loaded=False,
            v4_policy_sha256=sha256(v4 / 'router_policy_frozen.json'),
            control_policy_sha256=sha256(control_dir / 'control_policy_frozen.json'))
        prediction_paths += [final_path, final_manifest]
        print('[freeze]', split, len(result), 'four-model volume rows; V4 changed',
              int(result.v4_changed_vs_v3.sum()), flush=True)
    _verify(files)
    _verify(frozen_input_sha)
    if model_digest() != expected_qwen:
        raise ValueError('Qwen model changed during lockbox inference; refusing prediction lock.')
    provenance_paths = [output / name for name in ('inputs.csv', 'frozen_models.json',
        'acquisition_protocol.json', 'seen_ids.json', 'lockbox_protocol.json',
        'inference_protocol.json', 'inference_input_checksums.json')]
    artifacts = {str(path.resolve()): sha256(path) for path in prediction_paths + input_paths + provenance_paths}
    _save(lock_path, {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'definition': definition, 'artifacts': artifacts, 'cohorts': {
            split: {'predictions': str((output / 'cohorts' / split / 'predictions.csv').resolve()),
                    'rows': len(_csv(output / 'cohorts' / split / 'predictions.csv'))} for split in COHORTS},
        'all_four_models_frozen_before_labels': True, 'lockbox_labels_read': False,
        'properties': ['volume'], 'band_gap_and_auc': 'not reevaluated; old results remain separate',
        'refitting': False, 'old_caches_modified': False,
        'new_query_qwen_and_embedding_cache': str((output / 'inference').resolve())})
    print('[predict] ALL lockbox volume predictions frozen; labels may now be acquired.', flush=True)
    return lock_path
