"""Process-separated experiment phases; the PowerShell launcher calls each once."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from .common import ROOT, HOME, OUT, EXPERTS, TARGETS, read, save, sha, key, verify, numeric, checked_npz, commit_npz
from .inputs import prepare as prepare_inputs, Canonicalizer, train_targets, baseline, tabular, assert_packet
from .embedding import Embedder
from .engine import PureExperts, CrystalRouter
from . import hyde


def runtime_repair_info():
    """Expose the reviewed recovery alongside, never inside, the old protocol."""
    path = OUT / 'recovery/hyde_geometry_retry_20261103/repair.json'
    return {'path': str(path), 'sha256': sha(path)} if path.exists() else None


def verify_runtime_sources(c, current=None):
    """Keep all existing cache contexts and policies frozen during this repair.

    Only these three reviewed source changes are allowed. The receipt retains
    exact pre/post source hashes and original copies, and pins the existing
    development artifacts. No generic checksum bypass or protocol rewrite.
    """
    expected = dict(c['sources'])
    info = runtime_repair_info()
    if info:
        repair = read(info['path'])
        originals = {
            'hyde.py': '7edd1c1949c8d74eccccee4ce87533f1735ef7f249e6face228aed74904e5bc0',
            'pipeline.py': '22799cc1785a4d92657a28aab781a26ab3ce16a31384e82f8c514289d8b80a60',
            'scoring.py': 'afd0340c83e7d883cca25e8bac4b4ee254164853ed36babf1d10a3754c2c1316'}
        if repair['original_protocol_sha256'] != sha(OUT / 'protocol.json') or set(repair['source_changes']) != set(originals):
            raise ValueError('HyDE repair does not belong to this frozen experiment.')
        for name, original in originals.items():
            source = str((HOME / name).resolve())
            change = repair['source_changes'][name]
            if expected.get(source) != original or change['before_sha256'] != original or sha(change['original_copy']) != original:
                raise ValueError('Unregistered pre-repair source: ' + name)
            expected[source] = change['after_sha256']
        verify(repair['protected_artifacts'])
    if current is not None and current != expected:
        raise ValueError('Frozen V9 source code changed beyond the registered HyDE repair.')
    verify(expected)


def config():
    path = OUT / 'protocol.json'
    c = read(path)
    verify_runtime_sources(c)
    if sha(HOME / 'historical_registration.json') != c['historical_registration_sha256']:
        raise ValueError('Historical registration changed.')
    if {p: version(p) for p in c['packages']} != c['packages']:
        raise ValueError('Registered model runtime versions changed; no mixed caches.')
    verify(read(HOME / 'historical_registration.json')['sha256'])
    return c, sha(path)


def manifest():
    m = read(OUT / 'inputs/manifest.json')
    verify(m['source_sha256'])
    return m['datasets']


def packets(spec):
    if sha(spec['packet_path']) != spec['packet_sha256']:
        raise ValueError('Canonical packet file changed.')
    result = [json.loads(line) for line in Path(spec['packet_path']).read_text(encoding='utf-8').splitlines()]
    for r in result:
        assert_packet(r)
    return result


def prepare(args):
    registration = read(HOME / 'historical_registration.json')
    verify(registration['sha256'], progress=True)
    sources = {str(p.resolve()): sha(p) for p in HOME.glob('*.py') if p.name != 'report.py'}
    for p in [HOME / 'run_v9_pure_equal.ps1', ROOT / 'textedge_router/official_llmprop.py',
              ROOT / 'textedge_router/composition.py', ROOT / 'final_v7_statistics.py', ROOT / 'publication_metrics.py']:
        sources[str(p)] = sha(p)
    tok = ROOT / 'external/LLM-Prop/upstream/tokenizers/t5_tokenizer_trained_on_modified_part_of_C4_and_textedge'
    for p in sorted(tok.rglob('*')):
        if p.is_file() and p.suffix in ('.json', '.txt', '.model'):
            sources[str(p)] = sha(p)
    for p in sorted((ROOT / 'external/LLM-Prop/upstream/stopwords/en').glob('*.txt')):
        sources[str(p)] = sha(p)
    protocol_path = OUT / 'protocol.json'
    if protocol_path.exists():
        c = read(protocol_path)
        verify_runtime_sources(c, sources)
        if runtime_repair_info():
            print('[recovery] HyDE unit/retry repair registered; original protocol, vectors and fitted policies unchanged.', flush=True)
        if {p: version(p) for p in c['packages']} != c['packages']:
            raise ValueError('Registered runtime versions changed.')
    else:
        c = {'version': 'v9-pure-equal-masked-2-mask-order-fix', 'sources': sources,
             'historical_registration_sha256': sha(HOME / 'historical_registration.json'),
             'packages': {p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'sentence-transformers', 'transformers', 'torch', 'onnxruntime')},
             'qwen_digest': hyde.digest(), 'embedding_batch': args.embedding_batch, 'hyde_batch': args.hyde_batch,
             'seed': 92026, 'query_contract': 'official measurement patterns protected BEFORE stopwords; actual 888-token visible window; legacy baseline cache only after exact input-token equality',
             'expert_order': list(EXPERTS), 'targets': list(TARGETS),
             'hybrid': 'genuine token BM25(k1=1.5,b=.75)+masked dense RRF(c=60, top128)',
             'graph': 'explicit Element-Motif bipartite graph, no CIF or geometric edges',
             'hyde': 'fresh short real Qwen, independently prompted masked queries with batched scheduling; no cross-query attention or old raw-geometry hypotheses',
             'expert_prediction': 'direct TRAIN target weighted mean k8, no query/neighbor physical scaling',
             'structured': 'direct-target standardized Ridge alpha100 / logistic C1, masked embedding+visible reduced fractions+text symmetry',
             'main_router': 'target-specific query-aware hard selection per crystal; guard tunes learned leaf8/24 only',
             'controls': ['LLM-Prop', 'each of five experts', 'validation-best fixed expert', 'static uniform ensemble'],
             'legacy': 'V7/V8 structure-scaled references; NOT mathematical upper bounds or equal-input controls',
             'evaluation_design': 'retrospective MP/JARVIS', 'independent_confirmation_claimed': False}
        save(protocol_path, c)
    all_records, definitions, canonicalizer = prepare_inputs(c)
    # Validate every existing official baseline BEFORE expensive embeddings/HyDE.
    for name, spec in tqdm(definitions.items(), desc='Official baseline preflight'):
        if spec['role'] == 'train':
            continue
        ids = [r['material_id'] for r in all_records[name]]
        baseline_sources = {}
        values = baseline(name, spec, ids, baseline_sources, all_records[name])
        cache_path = OUT / 'baselines' / (name + '.npz')
        stamp = key({'context': sha(protocol_path), 'sources': baseline_sources, 'ids': ids})
        arrays = {'ids': np.array(ids), **{'base_' + p: v for p,v in values.items()}}
        if cache_path.exists() and Path(str(cache_path)+'.json').exists():
            old = checked_npz(cache_path, stamp)
            if set(old) != set(arrays) or any(not np.array_equal(old[p], v) for p,v in arrays.items()):
                raise ValueError('Existing genuine baseline changed; no overwrite.')
        else:
            commit_npz(cache_path, stamp, **arrays)
        save(str(cache_path)+'.sources.json', {'stamp':stamp,'sources':baseline_sources})
    print('[prepare] Common masked packets and genuine baselines verified; no query labels opened.', flush=True)


def train(args):
    c, context = config()
    d = manifest()
    path = OUT / 'models/pure_train_experts.joblib'
    receipt = Path(str(path) + '.json')
    if path.exists() and receipt.exists():
        m = read(receipt)
        if m['context'] != context or m['sha256'] != sha(path):
            raise ValueError('TRAIN model checkpoint changed.')
        print('[cache] Pure TRAIN experts already fitted; no refit.', flush=True)
        return
    rows = packets(d['train'])
    embedder = Embedder(c['embedding_batch'])
    dense = embedder.cached('train', [r['masked_description'] for r in rows], context)
    targets = train_targets(d['train'], [r['material_id'] for r in rows])
    model = PureExperts().fit(rows, dense, targets)
    for name, expected in embedder.sources.items():
        if sha(embedder.path / name) != expected:
            raise ValueError('Local embedding source changed during TRAIN preparation.')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    joblib.dump(model, tmp)
    tmp.replace(path)
    save(receipt, {'context': context, 'sha256': sha(path), 'graph': model.graph_receipt,
                   'embedding_sources': embedder.sources, 'train_rows': len(rows), 'query_labels_opened': False})


def load_model(context):
    path = OUT / 'models/pure_train_experts.joblib'
    m = read(str(path) + '.json')
    if m['context'] != context or m['sha256'] != sha(path):
        raise ValueError('Frozen TRAIN model differs.')
    return joblib.load(path)


def experts(args, role):
    c, context = config()
    datasets = manifest()
    model = load_model(context)
    embedder = Embedder(c['embedding_batch'])
    trained_embedding_sources = read(OUT / 'models/pure_train_experts.joblib.json')['embedding_sources']
    if trained_embedding_sources != embedder.sources:
        raise ValueError('Local embedding weights differ from the frozen masked TRAIN representation.')
    canonical = None
    for name, spec in datasets.items():
        if spec['role'] != role:
            continue
        path = OUT / 'experts' / (name + '.npz')
        if path.exists() and Path(str(path) + '.json').exists():
            checked_npz(path, context)
            print('[cache] Independent pure expert outputs: ' + name, flush=True)
            continue
        if role == 'evaluation':
            policy = read(OUT / 'policy_frozen.json')
            verify(policy['artifacts'])
            if (OUT / 'all_predictions_frozen.json').exists() or (OUT / 'evaluation_labels_opened.json').exists():
                raise ValueError('No generation after evaluation lock or label access.')
        rows = packets(spec)
        base_path = OUT / 'baselines' / (name + '.npz')
        base_receipt = read(str(base_path)+'.sources.json')
        verify(base_receipt['sources'])
        base_cache = checked_npz(base_path, base_receipt['stamp'])
        if base_cache['ids'].astype(str).tolist() != [r['material_id'] for r in rows]:
            raise ValueError('Genuine baseline/query identities differ.')
        base = {p:base_cache['base_'+p] for p in spec['properties']}
        if canonical is None:
            canonical = Canonicalizer()
        if hyde.digest() != c['qwen_digest']:
            raise ValueError('Qwen differs from the registered strict masked model.')
        texts = [r['masked_description'] for r in rows]
        dense = embedder.cached(name + '_query', texts, context)
        # Preflight graph evidence BEFORE potentially costly HyDE generation.
        graph_query = model.graph_encoder.transform(texts)
        if np.any(np.asarray(graph_query.getnnz(axis=1)).ravel() == 0):
            raise ValueError('A query has no shared graph nodes; no placeholder Graph prediction will be generated: ' + name)
        hypotheses = hyde.generate(rows, canonical, c['qwen_digest'], c['hyde_batch'])
        hypothesis_vectors = embedder.cached(name + '_STRICT_hyde', hypotheses, context)
        baseline_sources = base_receipt['sources']
        values = []
        row_dir = OUT / 'expert_rows' / name
        row_dir.mkdir(parents=True, exist_ok=True)
        for begin in tqdm(range(0, len(rows), 32), desc=name + ' PURE experts', unit='batch'):
            end = min(begin + 32, len(rows))
            missing = []
            batch_records = {}
            for i in range(begin, end):
                row_path = row_dir / (key(rows[i]['material_id']) + '.json')
                if row_path.exists():
                    envelope = read(row_path)
                    record = envelope['record']
                    if envelope['sha256'] != key(record) or record['context'] != context or record['payload_sha256'] != rows[i]['payload_sha256']:
                        raise ValueError('Independent pure expert row changed.')
                    batch_records[i] = record
                else:
                    missing.append(i)
            if missing:
                results = model.batch([rows[i] for i in missing], np.asarray(dense[missing]), np.asarray(hypothesis_vectors[missing]),
                                      {p: v[missing] for p, v in base.items()}, spec['properties'])
                for i, result in zip(missing, results):
                    record = {'context': context, 'material_id': rows[i]['material_id'], 'payload_sha256': rows[i]['payload_sha256'],
                              'experts': result, 'input_contract': 'common_masked_query_only'}
                    save(row_dir / (key(rows[i]['material_id']) + '.json'), {'record': record, 'sha256': key(record)})
                    batch_records[i] = record
            values.extend(batch_records[i] for i in range(begin, end))
        arrays = {'ids': np.array([r['material_id'] for r in rows]), 'payloads': np.array([r['payload_sha256'] for r in rows]),
                  'groups': np.array([r['composition_group'] for r in rows]), 'experts': np.array(EXPERTS),
                  'targets': np.array(spec['properties']), 'query': tabular(rows, dense)}
        for prop in spec['properties']:
            arrays[prop + '_predictions'] = np.array([[r['experts'][prop][e]['prediction'] for e in EXPERTS] for r in values])
            arrays[prop + '_confidence'] = np.array([[r['experts'][prop][e]['confidence'] for e in EXPERTS] for r in values])
            if not np.isfinite(arrays[prop + '_predictions']).all():
                raise ValueError('Missing pure expert prediction, no silent fallback.')
        commit_npz(path, context, **arrays)
        save(str(path) + '.baseline_sources.json', baseline_sources)
        if hyde.digest() != c['qwen_digest']:
            raise ValueError('Qwen changed during masked generation.')
        verify(baseline_sources)
        print('[expert checkpoint] ' + name, flush=True)


def labels(spec, ids, properties):
    # Called ONLY by development fitting or post-lock scoring, never by experts.
    frame = pd.read_csv(spec['labels'], usecols=['material_id', *properties], dtype=str, keep_default_na=False)
    if frame.material_id.duplicated().any() or not set(ids).issubset(set(frame.material_id)):
        raise ValueError('Missing/duplicate real target identities.')
    frame = frame.set_index('material_id').loc[ids]
    result = {p: numeric(frame[p]) for p in properties}
    if any(not np.isfinite(y).all() for y in result.values()):
        raise ValueError('Missing real target; row dropping/imputation is forbidden.')
    if 'is_gap_direct' in result and not np.isin(result['is_gap_direct'], [0, 1]).all():
        raise ValueError('Invalid binary target.')
    return result


def fit(args):
    c, context = config()
    d = manifest()
    lock = OUT / 'policy_frozen.json'
    if lock.exists():
        old = read(lock)
        if old['context'] != context:
            raise ValueError('Policy context differs.')
        verify(old['artifacts'])
        print('[cache] Pure per-crystal policies frozen; no refit.', flush=True)
        return
    packets_by_role = {s: checked_npz(OUT / 'experts' / (s + '.npz'), context) for s in ('validation', 'guard')}
    save(OUT / 'development_labels_opened.json', {'context': context, 'roles': ['validation', 'guard'], 'evaluation_labels_opened': False})
    truth = {s: labels(d[s], packets_by_role[s]['ids'].tolist(), list(TARGETS)) for s in packets_by_role}
    artifacts, policies = {}, {}
    for prop in tqdm(TARGETS, desc='Three TRUE crystal routers'):
        path = OUT / 'models' / ('router_' + prop + '.joblib')
        checkpoint = Path(str(path) + '.json')
        if path.exists() and checkpoint.exists():
            previous = read(checkpoint)
            if previous['context'] != context or previous['sha256'] != sha(path):
                raise ValueError('Partial router checkpoint changed.')
            policies[prop] = previous['policy']
        else:
            def bundle(s):
                b = packets_by_role[s]
                return {'ids': b['ids'].tolist(), 'query': b['query'], 'groups': b['groups'],
                        'predictions': b[prop + '_predictions'], 'confidence': b[prop + '_confidence'], 'labels': truth[s][prop]}
            model = CrystalRouter().fit(bundle('validation'), bundle('guard'), prop)
            tmp = path.with_suffix('.tmp')
            joblib.dump(model, tmp)
            tmp.replace(path)
            policies[prop] = model.receipt
            save(checkpoint, {'context': context, 'sha256': sha(path), 'policy': model.receipt})
        artifacts[str(path)], artifacts[str(checkpoint)] = sha(path), sha(checkpoint)
        print(f'[{prop}] per-crystal router frozen; fixed control={policies[prop]["best_fixed_control"]}', flush=True)
    for s in ('validation', 'guard'):
        p = OUT / 'experts' / (s + '.npz')
        artifacts[str(p)] = sha(p)
    save(lock, {'context': context, 'policies': policies, 'artifacts': artifacts,
                'development_rows': {s: len(packets_by_role[s]['ids']) for s in packets_by_role},
                'evaluation_labels_used': False, 'main_is_always_crystal_selection': True})


def predict(args):
    c, context = config()
    policy_path = OUT / 'policy_frozen.json'
    policy = read(policy_path)
    verify(policy['artifacts'])
    lock_path = OUT / 'all_predictions_frozen.json'
    if lock_path.exists():
        lock = read(lock_path)
        if lock['context'] != context or lock['policy_sha256'] != sha(policy_path):
            raise ValueError('Prediction lock context changed.')
        verify(lock['artifacts'])
        return
    if (OUT / 'evaluation_labels_opened.json').exists():
        raise ValueError('No prediction generation after evaluation label access.')
    artifacts, cohorts = {}, {}
    for name, spec in manifest().items():
        if spec['role'] != 'evaluation':
            continue
        source = OUT / 'experts' / (name + '.npz')
        p = checked_npz(source, context)
        arrays = {'ids': p['ids'], 'groups': p['groups'], 'targets': p['targets'], 'experts': p['experts']}
        decisions = {}
        for prop in spec['properties']:
            model = joblib.load(OUT / 'models' / ('router_' + prop + '.joblib'))
            bundle = {'predictions': p[prop + '_predictions'], 'confidence': p[prop + '_confidence']}
            selected, routes = model.predict(bundle, p['query'], p['ids'].tolist())
            arrays[prop + '_experts'] = p[prop + '_predictions']
            arrays[prop + '_router'] = selected
            arrays[prop + '_routes'] = routes
            arrays[prop + '_best_fixed'] = p[prop + '_predictions'][:, model.fixed]
            arrays[prop + '_static'] = p[prop + '_predictions'].mean(axis=1)
            from collections import Counter
            decisions[prop] = dict(Counter(routes.tolist()))
        destination = OUT / 'predictions' / (name + '.npz')
        commit_npz(destination, context, **arrays)
        artifacts[str(source)] = sha(source)
        artifacts[str(destination)] = sha(destination)
        cohorts[name] = {'rows': len(p['ids']), 'properties': spec['properties'], 'routing': decisions,
                         'labels': spec['labels'], 'label_sha256_before_access': sha(spec['labels'])}
    save(lock_path, {'context': context, 'policy_sha256': sha(policy_path), 'artifacts': artifacts,
                     'cohorts': cohorts, 'query_labels_opened': False, 'evaluation_design': 'retrospective',
                      'independent_confirmation_claimed': False, 'pure_equal_query_contract': True,
                      'runtime_repair': runtime_repair_info()})
    print('[prediction lock] All pure expert/router outputs locked before scoring.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['prepare', 'train', 'dev-experts', 'fit', 'eval-experts', 'predict', 'score'], required=True)
    parser.add_argument('--embedding-batch', type=int, default=128)
    parser.add_argument('--hyde-batch', type=int, default=8)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.embedding_batch < 1 or not 1 <= args.hyde_batch <= 8 or args.bootstrap < 1000:
        parser.error('Invalid batch sizes or insufficient bootstrap count.')
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'pipeline.lock'), timeout=0), threadpool_limits(limits=4):
        if args.phase == 'dev-experts':
            experts(args, 'development')
        elif args.phase == 'eval-experts':
            experts(args, 'evaluation')
        elif args.phase == 'score':
            from .scoring import score
            score(args)
        else:
            globals()[args.phase](args)


if __name__ == '__main__':
    main()
