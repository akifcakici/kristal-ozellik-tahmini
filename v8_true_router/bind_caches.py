"""Stage 2: input-only, identity-checked adapters for existing development caches.

No historical engine is imported. No target column or prediction is loaded.
No network, inference, fitting, structure matching or embedding generation.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from filelock import FileLock
from tqdm import tqdm
from .prepare import ROOT, HERE, OUT, digest, save

RESEARCH = ROOT / 'results/real_research'
V6 = RESEARCH / 'fair_router_v6'
SEM = RESEARCH / 'semantic_v2'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identity(frame, name):
    values = frame.material_id.astype(str).tolist()
    if len(values) != len(set(values)) or any(not v.strip() for v in values):
        raise ValueError('Duplicate/empty material IDs: ' + name)
    return values


def positions(source_ids, ids):
    index = {str(mid): i for i, mid in enumerate(source_ids)}
    if len(index) != len(source_ids) or not set(ids).issubset(index):
        raise ValueError('Cache identity mapping is incomplete or ambiguous.')
    return np.array([index[mid] for mid in ids], dtype=int)


def text_hash(texts):
    return hashlib.sha256(json.dumps(list(texts), ensure_ascii=False).encode()).hexdigest()


def atomic_npz(path, **arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            if set(previous.files) != set(arrays):
                raise ValueError('Existing input bundle schema differs: ' + str(path))
            for key, value in arrays.items():
                value = np.asarray(value)
                equal = (np.array_equal(previous[key], value, equal_nan=True)
                         if value.dtype.kind in 'fc' else np.array_equal(previous[key], value))
                if not equal:
                    raise ValueError('Existing input bundle changed; no overwrite: ' + str(path))
        return
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def main():
    directory = OUT / 'cache_bindings'
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'stage2.lock'), timeout=0):
        run(directory)


def run(directory):
    print('[1/5] Verify stage-1 registration and immutable protocol.', flush=True)
    protocol_path = OUT / 'protocol.json'
    first = read(protocol_path)
    previous_receipt = directory / 'bindings.json'
    if previous_receipt.exists():
        previous = read(previous_receipt)
        for name, expected in previous['sources'].items():
            if digest(name) != expected:
                raise ValueError('Completed stage-2 source changed; preserve prior registration: ' + name)
        if previous['stage1_protocol_sha256'] != digest(protocol_path):
            raise ValueError('Stage-1 protocol changed since stage 2.')
    archive = read(OUT / 'v7_archive.json')
    registration = read(HERE / 'v7_registration.json')
    checked = {}

    def check(path, expected=None):
        path = Path(path).resolve()
        key = str(path)
        if key not in checked:
            checked[key] = digest(path)
        if expected is not None and checked[key] != expected:
            raise ValueError('Source/cache hash changed: ' + key)
        return checked[key]

    for relative, expected in registration['sha256'].items():
        check(ROOT / relative, expected)
    for name, expected in first['stage1_sources'].items():
        check(HERE / name, expected)
    archived_protocol = HERE / 'history/v7_snapshot/results/real_research/final_complete_v7/protocol.json'
    check(archived_protocol, archive['sha256']['results/real_research/final_complete_v7/protocol.json'])
    v7 = read(archived_protocol)
    pinned = {str(Path(p).resolve()): h for p, h in v7['sources'].items()}
    v6_path = V6 / 'protocol.json'
    check(v6_path, pinned[str(v6_path.resolve())])
    v6 = read(v6_path)
    for path, value in v6['artifacts'].items():
        key = str(Path(path).resolve())
        if key in pinned and pinned[key] != value:
            raise ValueError('Historical manifests disagree: ' + key)
        pinned[key] = value

    def historical(path):
        path = Path(path).resolve()
        if str(path) not in pinned:
            raise ValueError('No historical hash for critical source: ' + str(path))
        return check(path, pinned[str(path)])

    audit_path = V6 / 'structure_audit.json'
    repair_path = V6 / 'development_label_repair.json'
    historical(audit_path)
    historical(repair_path)
    audit, repair = read(audit_path), read(repair_path)
    if audit['protocol_sha256'] != check(v6_path) or repair['structure_audit_sha256'] != check(audit_path):
        raise ValueError('Structural audit lineage mismatch.')
    if audit['selection_uses_targets_or_predictions']:
        raise ValueError('Outcome-based structural selection prohibited.')

    print('[2/5] Verify train identities, dense provenance and physical metadata.', flush=True)
    train_path = Path(v6['train_source'])
    historical(train_path)
    train = pd.read_csv(train_path, usecols=['material_id', 'formula', 'description'], dtype=str, keep_default_na=False)
    train_ids = identity(train, 'train')
    train_set = set(train_ids)
    train_physics_path = RESEARCH / 'physics_v4/train_physics.npz'
    historical(train_physics_path)
    with np.load(train_physics_path, allow_pickle=False) as cache:
        if cache['ids'].astype(str).tolist() != train_ids or cache['formula'].astype(str).tolist() != train.formula.tolist():
            raise ValueError('Train physical row/formula order differs from dense source.')
        train_atoms = cache['n_atoms'].astype(float)
        fractions = cache['fractions'].astype(float)
    if fractions.shape[0] != len(train_ids) or not np.isfinite(fractions).all() or np.any(fractions < 0) or not np.allclose(fractions.sum(axis=1), 1):
        raise ValueError('Invalid cached training composition fractions.')
    # Invalid real atom metadata is explicit capability information, not imputed.
    train_valid = np.isfinite(train_atoms) & (train_atoms > 0)

    def dense(path, texts):
        path = Path(path)
        if str(path.resolve()) in pinned:
            historical(path)
        meta_path = Path(str(path) + '.json')
        check(meta_path)
        meta = read(meta_path)
        if (meta.get('synthetic') is not False or not meta.get('complete')
                or meta.get('rows') != len(texts) or meta.get('text_sha256') != text_hash(texts)
                or meta.get('model') != 'sentence-transformers/all-MiniLM-L6-v2'
                or meta.get('revision') != 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
                or meta.get('pooling') != 'token-weighted full-text 224-token chunks'):
            raise ValueError('Dense text/model/pooling provenance mismatch: ' + str(path))
        check(path, meta['sha256'])
        matrix = np.load(path, mmap_mode='r', allow_pickle=False)
        if matrix.shape != (len(texts), 384):
            raise ValueError('Dense row/dimension mismatch.')
        for start in range(0, len(matrix), 4096):
            block = np.asarray(matrix[start:start + 4096])
            norms = np.linalg.norm(block, axis=1)
            if not np.isfinite(block).all() or not np.allclose(norms, 1., atol=.01):
                raise ValueError('Nonfinite/non-normalized genuine vector cache.')
        return matrix, meta

    train_dense, train_meta = dense(SEM / 'train_dense.npy', (train.formula + ' ' + train.description).tolist())
    train_bundle = directory / 'train_inputs.npz'
    atomic_npz(train_bundle, ids=np.array(train_ids), formula=train.formula.to_numpy(dtype=str),
               fractions=fractions, n_atoms=train_atoms, atom_metadata_available=train_valid)
    # Do not duplicate the 125k dense matrix. The binding points to a hash-verified mmap.
    datasets, used = {}, train_set.copy()
    print('[3/5] Bind existing 566 validation / 282 guard IDs; do not open labels.', flush=True)
    for split in tqdm(('validation', 'guard'), desc='Development cache bindings'):
        spec = v7['datasets'][split]
        ids = repair['development'][split]['kept_ids']
        if len(ids) != len(set(ids)) or used.intersection(ids):
            raise ValueError('Repeated train/development IDs: ' + split)
        used.update(ids)
        if not set(ids).issubset(audit['datasets'][split]['kept_ids']):
            raise ValueError('Development ID absent from accepted structural audit.')
        feature_path = V6 / 'label_repair_features' / (split + '.npz')
        historical(feature_path)
        with np.load(feature_path, allow_pickle=False) as cache:
            if cache['ids'].astype(str).tolist() != ids:
                raise ValueError('Complete-case identity order differs from registered feature IDs.')
        input_path = Path(spec['inputs'])
        historical(input_path)
        rows = pd.read_csv(input_path, usecols=['material_id', 'formula', 'description'], dtype=str, keep_default_na=False)
        all_ids = identity(rows, split)
        take = positions(all_ids, ids)
        queries, meta = dense(spec['retrieval_query'], (rows.formula + ' ' + rows.description).tolist())
        physical_path = Path(spec['physics'])
        historical(physical_path)
        with np.load(physical_path, allow_pickle=False) as cache:
            physical_take = positions(cache['ids'].astype(str).tolist(), ids)
            atoms = cache['n_atoms'][physical_take].astype(float)
            if cache['formula'][physical_take].astype(str).tolist() != rows.iloc[take].formula.tolist():
                raise ValueError('Query atom metadata/formula mismatch.')
        # Historical `correct` is intentionally ignored; only actual hypothesis text is used.
        qwen_path = SEM / ('qwen_' + split + '_decisions.json')
        check(qwen_path)
        qwen = read(qwen_path)
        if not set(all_ids).issubset(qwen):
            raise ValueError('Qwen decision cache missing original query identities.')
        active = [i for i, mid in enumerate(all_ids) if str(qwen[mid].get('hypothesis', '')).strip()]
        hyde_path = SEM / (split + '_hyde_dense.npy')
        hyde_take, hyde_vectors = {}, np.empty((0, 384), dtype=np.float32)
        if active:
            hypotheses = [qwen[all_ids[i]]['hypothesis'] for i in active]
            for i in active:
                record = qwen[all_ids[i]]
                if record.get('synthetic') is not False or record.get('model') != 'qwen3:4b' or not record.get('response_key') or not record.get('model_digest'):
                    raise ValueError('Unverifiable genuine HyDE response.')
            hyde_vectors, _ = dense(hyde_path, hypotheses)
            hyde_take = {all_ids[i]: j for j, i in enumerate(active)}
        available = np.array([mid in hyde_take for mid in ids], dtype=bool)
        selected_hyde_ids = [mid for mid in ids if mid in hyde_take]
        selected_hyde = np.array([hyde_vectors[hyde_take[mid]] for mid in selected_hyde_ids], dtype=np.float32).reshape(-1, 384)
        bundle = directory / (split + '_inputs.npz')
        atomic_npz(bundle, ids=np.array(ids), formula=rows.iloc[take].formula.to_numpy(dtype=str),
                   description=rows.iloc[take].description.to_numpy(dtype=str), dense=np.asarray(queries[take]),
                   n_atoms=atoms, atom_metadata_available=np.isfinite(atoms) & (atoms > 0),
                   hyde_available=available, hyde_ids=np.array(selected_hyde_ids, dtype=str), hyde_dense=selected_hyde)
        missing = [mid for mid in ids if mid not in hyde_take]
        save(directory / (split + '_missing_hyde.json'), {'role': split, 'ids': missing,
             'selection': 'input-only cache availability, not errors/targets',
             'action': 'future real Qwen+embedding completion in a NEW V8 cache; do not overwrite old cache'})
        datasets[split] = {'rows': len(ids), 'input_bundle': str(bundle), 'sha256': digest(bundle),
                           'hyde_available': int(available.sum()), 'hyde_missing': len(missing),
                           'valid_atom_metadata': int((np.isfinite(atoms) & (atoms > 0)).sum()),
                           'label_path_registered_not_read': spec['labels'],
                           'baseline_path_registered_not_read': spec['baseline']}
        print(f'  {split}: {len(ids)} rows, cached genuine HyDE {available.sum()}/{len(ids)}', flush=True)

    print('[4/5] Freeze bindings; old caches remain unchanged.', flush=True)
    for path, expected in tqdm(list(checked.items()), desc='Verify unchanged sources'):
        if digest(path) != expected:
            raise ValueError('Concurrent modification while binding: ' + path)
    sources = {str(p): digest(p) for p in (Path(__file__), HERE / 'run_v8_stage2.ps1')}
    receipt = {'schema': 'v8-cache-bindings-1', 'stage1_protocol_sha256': check(protocol_path),
               'sources': sources, 'input_sha256': checked,
               'train': {'rows': len(train_ids), 'inputs_path': str(train_bundle), 'sha256': digest(train_bundle),
                         'dense_path': str(SEM / 'train_dense.npy'), 'dense_sha256': check(SEM / 'train_dense.npy'),
                         'valid_atom_metadata': int(train_valid.sum()), 'train_csv': str(train_path)},
               'development': datasets, 'query_target_values_read': False, 'new_model_calls': 0,
               'status': 'verified_inputs_only_not_predictions',
               'independent_confirmation_claimed': False,
               'historical_audit_reused_not_rerun': True,
               'next_stage': 'real expert artifact generation; complete missing HyDE without substitutions'}
    path = directory / 'bindings.json'
    # A completed registration cannot silently migrate to changed caches or source code.
    if path.exists() and read(path) != receipt:
        raise ValueError('Existing completed binding differs; preserved without overwrite.')
    save(path, receipt)
    print('[5/5] COMPLETE: identities and inputs bound. No predictions/training/scoring performed.', flush=True)
    print(path, flush=True)


if __name__ == '__main__':
    main()
