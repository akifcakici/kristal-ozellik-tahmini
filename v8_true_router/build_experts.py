"""Stage 3: separate genuine expert predictions on development inputs ONLY.

Only TRAIN labels are opened. Development targets stay closed. Router fitting
is a separate later stage. No imports from V3/V4/V6/V7 model engines.
"""
import ast
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from filelock import FileLock
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from .prepare import ROOT, HERE, OUT, digest, save
from .bind_caches import read, positions, atomic_npz
from .experts import EXPERTS, TARGETS, unit
from .live_hyde import HyDECache, model_digest, key


def vocab():
    # Literal vocabulary extraction, no import/execution of old expert code.
    source = ast.parse((ROOT / 'textedge_router/structured_predictor.py').read_text(encoding='utf-8'))
    for node in source.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ELEMENTS' for t in node.targets):
            return ast.literal_eval(node.value.func.value).split()
    raise ValueError('Historical element schema missing.')


def composition(formulas, elements):
    from textedge_router.composition import fractional_composition
    index = set(elements)
    values = []
    for formula in formulas:
        parts = fractional_composition(formula)
        if not set(parts).issubset(index):
            raise ValueError('Formula has unsupported element; no zero substitution: ' + formula)
        values.append([parts.get(e, 0) for e in elements])
    return np.array(values, float)


def features(fractions, dense, descriptions):
    # Exact same feature family in train and queries; no own/neighbor prediction.
    # No lattice, total volume, atom count or radius-cube input in electronic models.
    systems = ('cubic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'triclinic', 'hexagonal')
    symmetry = np.array([[float(s in str(d).lower()) for s in systems] for d in descriptions])
    return np.column_stack((fractions, dense, symmetry))


def numeric(series):
    return pd.to_numeric(series.astype(str).str.lower().replace({'true': '1', 'false': '0'}), errors='coerce').to_numpy(float)


def top_order(scores, ids):
    return np.lexsort((ids, -scores))


def retrieval_row(mid, query, fraction, hypothesis, atoms, train, vectors, targets):
    q = np.asarray(query, dtype=np.float32)
    q = q / np.linalg.norm(q)
    sim = vectors @ q
    graph = np.minimum(train['fractions'], fraction).sum(axis=1) / np.maximum(train['fractions'], fraction).sum(axis=1)
    hs = vectors @ hypothesis
    rank_v, rank_g = top_order(sim, train['ids']), top_order(graph, train['ids'])
    fusion = np.zeros(len(sim))
    for order in (rank_v, rank_g):
        fusion[order] += 1 / (60 + np.arange(1, len(order) + 1))
    scores = {'vector': sim, 'graph': graph, 'hyde': hs, 'hybrid': fusion}
    orders = {'vector': rank_v, 'graph': rank_g, 'hyde': top_order(hs, train['ids']),
              'hybrid': top_order(fusion, train['ids'])}
    result = {}
    for prop in TARGETS:
        result[prop] = {}
        for method, order in orders.items():
            valid = np.isfinite(targets[prop][order])
            if prop == 'volume':
                valid &= np.isfinite(train['n_atoms'][order]) & (train['n_atoms'][order] > 0)
            if method == 'graph':
                valid &= graph[order] > 0
            donors = order[valid][:8]  # predeclared; no test-based top_k choice
            if not len(donors):
                raise ValueError('No genuine train donors: ' + mid + '/' + prop + '/' + method)
            y = targets[prop][donors].copy()
            if prop == 'volume':
                if not np.isfinite(atoms) or atoms <= 0:
                    raise ValueError('Missing genuine query cell atom metadata: ' + mid)
                y = y / train['n_atoms'][donors] * atoms
            if prop == 'is_gap_direct' and not np.isin(y, [0., 1.]).all():
                raise ValueError('Nonbinary genuine training labels.')
            weight = np.exp((scores[method][donors] - scores[method][donors[0]]) / .1)
            result[prop][method] = {'prediction': float(np.average(y, weights=weight)),
                'diagnostics': [float(sim[donors].mean()), float(graph[donors].mean()), float(y.std()), float(len(donors))],
                'neighbor_ids': train['ids'][donors].tolist()}
    return result


def main():
    directory = OUT / 'expert_predictions'
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'stage3.lock'), timeout=0), threadpool_limits(limits=4):
        run(directory)


def run(directory):
    binding_path = OUT / 'cache_bindings/bindings.json'
    binding = read(binding_path)
    print('[1/6] Verify registered stage-2 caches and genuine model sources.', flush=True)
    expected = {**binding['sources'], **binding['input_sha256']}
    expected[str(OUT / 'protocol.json')] = binding['stage1_protocol_sha256']
    expected[binding['train']['inputs_path']] = binding['train']['sha256']
    for spec in binding['development'].values():
        expected[spec['input_bundle']] = spec['sha256']
    for path, h in tqdm(expected.items(), desc='Stage 3 input checks'):
        if digest(path) != h:
            raise ValueError('Registered input changed: ' + path)
    bundles = {}
    for split, spec in binding['development'].items():
        with np.load(spec['input_bundle'], allow_pickle=False) as z:
            bundles[split] = {name: z[name] for name in z.files}
        if not bundles[split]['atom_metadata_available'].all():
            raise ValueError('Real cell atom metadata unavailable; no row dropping/substitution: ' + split)
    with np.load(binding['train']['inputs_path'], allow_pickle=False) as z:
        train = {name: z[name] for name in z.files}
    vector_path = Path(binding['train']['dense_path'])
    vectors = np.load(vector_path, mmap_mode='r', allow_pickle=False)
    elements = vocab()
    # Formula parser and vocabulary code were fingerprinted in stage 2.
    if not np.allclose(composition(train['formula'], elements), train['fractions']):
        raise ValueError('TRAIN composition vocabulary differs from physical cache.')
    model_path = ROOT / 'external/semantic_models/all-MiniLM-L6-v2'
    embedding_sources = {}
    for name in ('onnx/model_O3.onnx', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
                 'config.json', 'modules.json', '1_Pooling/config.json', 'sentence_bert_config.json'):
        path = model_path / name
        if not path.is_file():
            raise ValueError('Existing local embedding model incomplete; no automatic download: ' + str(path))
        embedding_sources[name] = digest(path)
    needs_live = any(not data['hyde_available'].all() for data in bundles.values())
    config = {'version': 'v8-independent-development-experts-1', 'binding_sha256': digest(binding_path),
              'sources': {str(p): digest(p) for p in (Path(__file__), HERE / 'live_hyde.py', HERE / 'run_v8_stage3.ps1')},
              'experts': list(EXPERTS), 'targets': list(TARGETS), 'seed': 82026, 'top_k': 8,
              'retrieval_temperature': .1, 'hybrid': 'vector+composition RRF with c=60',
              'structured': 'train-only standardized Ridge alpha100 / logistic C1; chemistry+dense+text crystal system',
              'volume': 'train per-atom target then multiply query occupied-cell atom count',
              'electronic_cell_size_scaling': False, 'embedding_path': str(model_path),
              'embedding_sources': embedding_sources, 'qwen_digest': model_digest() if needs_live else None,
              'query_labels_opened': False, 'router_fitted': False, 'test_cohorts_accessed': False}
    config_path = directory / 'protocol.json'
    if config_path.exists():
        if read(config_path) != config:
            raise ValueError('Frozen stage-3 configuration/model/code changed; checkpoints preserved.')
    else:
        save(config_path, config)
    context = digest(config_path)
    if (directory / 'complete.json').exists():
        receipt = read(directory / 'complete.json')
        if receipt['protocol_sha256'] != context:
            raise ValueError('Expert completion belongs to a different protocol.')
        for path, h in receipt['outputs'].items():
            if digest(path) != h:
                raise ValueError('Completed expert output changed: ' + path)
        print('[cache] All independent expert predictions already complete.', flush=True)
        return

    print('[2/6] Open TRAIN targets only; query validation/guard labels stay closed.', flush=True)
    source = pd.read_csv(binding['train']['train_csv'], usecols=['material_id', 'description', *TARGETS],
                         dtype=str, keep_default_na=False)
    if source.material_id.tolist() != train['ids'].tolist():
        raise ValueError('TRAIN target row identities differ.')
    targets = {prop: numeric(source[prop]) for prop in TARGETS}
    if np.any(targets['volume'][np.isfinite(targets['volume'])] <= 0):
        raise ValueError('Nonpositive real TRAIN volume labels.')
    if np.any(targets['band_gap'][np.isfinite(targets['band_gap'])] < 0):
        raise ValueError('Negative real TRAIN band-gap labels.')
    if not np.isin(targets['is_gap_direct'][np.isfinite(targets['is_gap_direct'])], [0, 1]).all():
        raise ValueError('Invalid genuine TRAIN binary labels.')
    xtrain = features(train['fractions'], vectors, source.description)
    structured = {}
    for prop in tqdm(TARGETS, desc='Independent TRAIN-only Structured models'):
        path = directory / ('structured_' + prop + '.joblib')
        meta_path = Path(str(path) + '.json')
        if path.exists() and meta_path.exists():
            meta = read(meta_path)
            if meta['protocol_sha256'] != context or meta['sha256'] != digest(path):
                raise ValueError('Structured checkpoint changed.')
            structured[prop] = joblib.load(path)
            continue
        y = targets[prop].copy()
        valid = np.isfinite(y)
        if prop == 'volume':
            valid &= train['atom_metadata_available']
            y[valid] /= train['n_atoms'][valid]
        estimator = (LogisticRegression(C=1., max_iter=2000, random_state=82026, solver='lbfgs')
                     if prop == 'is_gap_direct' else Ridge(alpha=100., solver='lsqr', tol=1e-5))
        if prop == 'is_gap_direct' and len(np.unique(y[valid])) != 2:
            raise ValueError('Structured classifier requires both real training classes.')
        model = make_pipeline(StandardScaler(), estimator)
        print(f'[TRAIN fit] {prop}: {valid.sum()} real labelled training rows', flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(xtrain[valid], y[valid])
        tmp = path.with_suffix('.tmp')
        joblib.dump(model, tmp)
        tmp.replace(path)
        save(meta_path, {'protocol_sha256': context, 'sha256': digest(path), 'train_rows': int(valid.sum())})
        structured[prop] = model
    del xtrain

    print('[3/6] Reuse genuine cached LLM-Prop predictions, no new LLM-Prop inference.', flush=True)
    baseline = {}
    research = ROOT / 'results/real_research/fair_router_v6'
    for split, data in bundles.items():
        path = research / 'label_repair_features' / (split + '.npz')
        if str(path) not in expected or digest(path) != expected[str(path)]:
            raise ValueError('Baseline feature cache lacks stage-2 historical hash.')
        with np.load(path, allow_pickle=False) as z:
            if z['ids'].astype(str).tolist() != data['ids'].tolist():
                raise ValueError('Cached real baseline identity mismatch.')
            baseline[split] = {prop: z['base_' + prop].astype(float) for prop in TARGETS}
        if any(not np.isfinite(v).all() for v in baseline[split].values()):
            raise ValueError('Missing genuine LLM-Prop predictions; no substitutions.')

    print('[4/6] Complete only missing REAL HyDE; checkpoint every response/vector.', flush=True)
    hyde = HyDECache(directory, config)
    outputs = {}
    try:
        for split, data in bundles.items():
            old_hyde = dict(zip(data['hyde_ids'].astype(str), data['hyde_dense']))
            qfractions = composition(data['formula'], elements)
            xquery = features(qfractions, data['dense'], data['description'])
            spred = {}
            for prop, model in structured.items():
                values = (model.predict_proba(xquery)[:, 1] if prop == 'is_gap_direct' else np.maximum(0, model.predict(xquery)))
                if prop == 'volume':
                    values *= data['n_atoms']
                spred[prop] = values
            rows = []
            row_directory = directory / 'rows' / split
            row_directory.mkdir(parents=True, exist_ok=True)
            for i in tqdm(range(len(data['ids'])), desc=split + ' six independent experts', unit='crystal'):
                mid = str(data['ids'][i])
                row_path = row_directory / (key(mid) + '.json')
                if row_path.exists():
                    envelope = read(row_path)
                    row = envelope['payload']
                    if envelope['sha256'] != key(row) or row['protocol_sha256'] != context or row['material_id'] != mid:
                        raise ValueError('Expert row checkpoint changed: ' + mid)
                else:
                    if mid in old_hyde:
                        h = old_hyde[mid]
                        provenance = 'stage2_verified_real_hypothesis_and_embedding'
                    else:
                        text = hyde.hypothesis(mid, str(data['formula'][i]), str(data['description'][i]))
                        h = hyde.encode_one(text)
                        provenance = 'new_v8_real_Qwen_hypothesis_and_local_MiniLM'
                    arms = retrieval_row(mid, data['dense'][i], qfractions[i], h, data['n_atoms'][i], train, vectors, targets)
                    for prop in TARGETS:
                        for method, value in (('llmprop', baseline[split][prop][i]), ('structured', spred[prop][i])):
                            arms[prop][method] = {'prediction': float(value), 'diagnostics': [0., 0., 0., 0.], 'neighbor_ids': []}
                    row = {'protocol_sha256': context, 'material_id': mid, 'role': split,
                           'hyde_provenance': provenance, 'experts': arms}
                    save(row_path, {'payload': row, 'sha256': key(row)})
                rows.append(row)
            print('[5/6] Lock independent expert outputs: ' + split, flush=True)
            arrays = {'ids': data['ids'], 'experts': np.array(EXPERTS), 'targets': np.array(TARGETS)}
            for prop in TARGETS:
                p = np.array([[r['experts'][prop][e]['prediction'] for e in EXPERTS] for r in rows])
                d = np.array([[r['experts'][prop][e]['diagnostics'] for e in EXPERTS] for r in rows])
                if not np.isfinite(p).all() or not np.isfinite(d).all():
                    raise ValueError('Invalid independent prediction output.')
                if prop == 'is_gap_direct' and np.any((p < 0) | (p > 1)):
                    raise ValueError('Invalid direct probability output.')
                arrays[prop + '_predictions'], arrays[prop + '_diagnostics'] = p, d
            destination = directory / (split + '_experts.npz')
            atomic_npz(destination, **arrays)
            outputs[str(destination)] = digest(destination)
            for row_path in sorted(row_directory.glob('*.json')):
                outputs[str(row_path)] = digest(row_path)
    finally:
        hyde.close()
    if needs_live and model_digest() != config['qwen_digest']:
        raise ValueError('Qwen model identity changed during the run; predictions not committed.')
    for name, h in config['embedding_sources'].items():
        if digest(model_path / name) != h:
            raise ValueError('Local embedding model changed during the run.')
    outputs[str(directory / 'hyde_v8.sqlite3')] = digest(directory / 'hyde_v8.sqlite3')
    for path in sorted(directory.glob('structured_*')):
        outputs[str(path)] = digest(path)
    for path, h in tqdm(expected.items(), desc='Verify old sources remained unchanged'):
        if digest(path) != h:
            raise ValueError('Historical input changed during expert generation: ' + path)
    save(directory / 'complete.json', {'protocol_sha256': context, 'outputs': outputs,
         'rows': {s: len(d['ids']) for s, d in bundles.items()}, 'query_labels_opened': False,
         'router_fitted': False, 'test_cohorts_accessed': False, 'new_llmprop_inference': 0,
         'next': 'validation/guard-only hard selection against fixed experts and fixed ensemble'})
    print('[6/6] COMPLETE: six separate expert predictions locked. No V8 success score claimed.', flush=True)
    print(directory / 'complete.json', flush=True)


if __name__ == '__main__':
    main()
