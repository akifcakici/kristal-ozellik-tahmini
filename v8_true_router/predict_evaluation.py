"""Stage 5: frozen V8 prediction on previously audited evaluation inputs.

Retrospective, NOT untouched confirmation. Query targets are never loaded.
Policy and expert training are forbidden here. Each row is checkpointed.
"""
from collections import Counter
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
from filelock import FileLock
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from .prepare import ROOT, HERE, OUT, digest, save
from .bind_caches import read, positions, text_hash, atomic_npz
from .build_experts import vocab, composition, features as structured_features, numeric, retrieval_row
from .experts import EXPERTS, TARGETS
from .selector import features as routing_features
from .live_hyde import HyDECache, model_digest, key

RESEARCH = ROOT / 'results/real_research'


def main():
    directory = OUT / 'evaluation_predictions'
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'stage5.lock'), timeout=0), threadpool_limits(limits=4):
        run(directory)


def run(directory):
    print('[1/6] Verify frozen development policies and expert artifacts; no refitting.', flush=True)
    binding_path = OUT / 'cache_bindings/bindings.json'
    dev_path = OUT / 'expert_predictions/protocol.json'
    policy_path = OUT / 'router_development/policy_frozen.json'
    dev = read(dev_path)
    binding = read(binding_path)
    policy = read(policy_path)
    fit_protocol_path = OUT / 'router_development/protocol.json'
    fit_protocol = read(fit_protocol_path)
    complete_path = OUT / 'expert_predictions/complete.json'
    complete = read(complete_path)
    if (digest(binding_path) != dev['binding_sha256'] or digest(dev_path) != complete['protocol_sha256']
            or digest(fit_protocol_path) != policy['protocol_sha256']
            or digest(complete_path) != fit_protocol['expert_complete_sha256']):
        raise ValueError('Expert/fit/binding lineage mismatch.')
    if {p: version(p) for p in fit_protocol['packages']} != fit_protocol['packages']:
        raise ValueError('Frozen selector runtime versions changed.')
    expected = {**binding['sources'], **binding['input_sha256'], **dev['sources'],
                **complete['outputs'], **fit_protocol['sources'], **policy['artifacts']}
    expected[str(binding_path)] = digest(binding_path)
    expected[str(dev_path)] = digest(dev_path)
    expected[str(policy_path)] = digest(policy_path)
    expected[str(fit_protocol_path)] = digest(fit_protocol_path)
    expected[binding['train']['inputs_path']] = binding['train']['sha256']
    for path, h in tqdm(expected.items(), desc='Frozen V8 inputs'):
        if digest(path) != h:
            raise ValueError('Frozen V8 source/output changed: ' + path)
    first = read(OUT / 'protocol.json')
    for name, h in first['stage1_sources'].items():
        if digest(HERE / name) != h:
            raise ValueError('Registered V8 contract changed: ' + name)

    archive = HERE / 'history/v7_snapshot/results/real_research/final_complete_v7/protocol.json'
    archive_receipt = read(OUT / 'v7_archive.json')
    if digest(archive) != archive_receipt['sha256']['results/real_research/final_complete_v7/protocol.json']:
        raise ValueError('Archived V7 dataset manifest changed.')
    historical = read(archive)
    pins = {str(Path(p).resolve()): h for p, h in historical['sources'].items()}
    v6_path = RESEARCH / 'fair_router_v6/protocol.json'
    if digest(v6_path) != pins[str(v6_path.resolve())]:
        raise ValueError('Historical V6 manifest changed.')
    for path, h in read(v6_path)['artifacts'].items():
        normalized = str(Path(path).resolve())
        if normalized in pins and pins[normalized] != h:
            raise ValueError('Historical manifests disagree: ' + normalized)
        pins[normalized] = h

    def historical_check(path):
        path = Path(path).resolve()
        if str(path) not in pins or digest(path) != pins[str(path)]:
            raise ValueError('Missing/mismatched historical fingerprint: ' + str(path))
        expected[str(path)] = pins[str(path)]

    def cache_check(path, texts):
        path = Path(path)
        meta_path = Path(str(path) + '.json')
        meta = read(meta_path)
        if (not meta.get('complete') or meta.get('synthetic') is not False
                or meta.get('model') != 'sentence-transformers/all-MiniLM-L6-v2'
                or meta.get('revision') != 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
                or meta.get('pooling') != 'token-weighted full-text 224-token chunks'
                or meta.get('text_sha256') != text_hash(texts) or meta.get('rows') != len(texts)):
            raise ValueError('Real dense cache text/model alignment failed: ' + str(path))
        if digest(path) != meta['sha256']:
            raise ValueError('Real dense cache checksum failed: ' + str(path))
        expected[str(path)] = meta['sha256']
        expected[str(meta_path)] = digest(meta_path)
        matrix = np.load(path, mmap_mode='r', allow_pickle=False)
        if matrix.shape != (len(texts), 384) or not np.isfinite(matrix).all():
            raise ValueError('Invalid dense shape/values.')
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=.01):
            raise ValueError('Dense cache not normalized.')
        return matrix

    audit_path = RESEARCH / 'fair_router_v6/structure_audit.json'
    historical_check(audit_path)
    audit = read(audit_path)
    if audit['protocol_sha256'] != digest(v6_path) or audit['selection_uses_targets_or_predictions']:
        raise ValueError('Structural audit provenance invalid.')
    with np.load(binding['train']['inputs_path'], allow_pickle=False) as z:
        train = {name: z[name] for name in z.files}
    used_ids = set(train['ids'].astype(str))
    for split, spec in binding['development'].items():
        if digest(spec['input_bundle']) != spec['sha256']:
            raise ValueError('Development identity bundle changed.')
        expected[spec['input_bundle']] = spec['sha256']
        with np.load(spec['input_bundle'], allow_pickle=False) as z:
            used_ids.update(z['ids'].astype(str))

    print('[2/6] Bind six historical cohorts from inputs and cached structural audit ONLY.', flush=True)
    plans, datasets = {}, {}
    for name, spec in historical['datasets'].items():
        if spec['domain'] == 'development':
            continue
        ids = audit['datasets'][name]['kept_ids']
        if len(set(ids)) != len(ids) or used_ids.intersection(ids):
            raise ValueError('Evaluation/train/development identity overlap: ' + name)
        used_ids.update(ids)
        historical_check(spec['inputs'])
        historical_check(spec['retrieval_query'])
        historical_check(spec['physics'])
        rows = pd.read_csv(spec['inputs'], usecols=['material_id', 'formula', 'description'], dtype=str, keep_default_na=False)
        all_ids = rows.material_id.tolist()
        take = positions(all_ids, ids)
        query = cache_check(spec['retrieval_query'], (rows.formula + ' ' + rows.description).tolist())
        with np.load(spec['physics'], allow_pickle=False) as z:
            pp = positions(z['ids'].astype(str).tolist(), ids)
            atoms = z['n_atoms'][pp].astype(float)
            if z['formula'][pp].astype(str).tolist() != rows.iloc[take].formula.tolist():
                raise ValueError('Physical metadata/formula alignment failed: ' + name)
        if not np.isfinite(atoms).all() or np.any(atoms <= 0):
            raise ValueError('Real query atom metadata missing; no dropping rows: ' + name)
        feature_path = RESEARCH / 'fair_router_v6/features' / (name + '.npz')
        historical_check(feature_path)
        baseline = {}
        with np.load(feature_path, allow_pickle=False) as z:
            bp = positions(z['ids'].astype(str).tolist(), ids)
            for prop in spec['properties']:
                baseline[prop] = z['base_' + prop][bp].astype(float)
                if not np.isfinite(baseline[prop]).all():
                    raise ValueError('Missing genuine baseline predictions: ' + name + '/' + prop)
        cohort = spec['cohort']
        original_dir = Path(spec['retrieval_query']).parent
        qwen_path = original_dir / ('qwen_' + cohort + '_decisions.json')
        # Reuse existing hypotheses only when their text-to-vector mapping verifies.
        old_hyde = {}
        if qwen_path.exists():
            qwen = read(qwen_path)
            expected[str(qwen_path)] = digest(qwen_path)
            active = [mid for mid in all_ids if str(qwen.get(mid, {}).get('hypothesis', '')).strip()]
            hyde_path = original_dir / (cohort + '_hyde_dense.npy')
            if active:
                hv = cache_check(hyde_path, [qwen[mid]['hypothesis'] for mid in active])
                for i, mid in enumerate(active):
                    record = qwen[mid]
                    if (record.get('synthetic') is not False or record.get('model') != 'qwen3:4b'
                            or record.get('model_digest') != dev['qwen_digest'] or not record.get('response_key')):
                        raise ValueError('Unverifiable historical Qwen hypothesis: ' + mid)
                    old_hyde[mid] = np.asarray(hv[i])
        have = sum(mid in old_hyde for mid in ids)
        plans[name] = {'rows': len(ids), 'properties': spec['properties'], 'existing_real_hyde': have,
                       'missing_real_hyde': len(ids) - have, 'label_path_not_opened': spec['labels'],
                       'historical_label_sha256_not_read': pins.get(str(Path(spec['labels']).resolve())),
                       'cohort_selection': 'previously audited fixed IDs; no new outcome-based exclusions'}
        datasets[name] = {'ids': np.array(ids), 'formula': rows.iloc[take].formula.to_numpy(str),
                          'description': rows.iloc[take].description.to_numpy(str), 'dense': np.asarray(query[take]),
                          'n_atoms': atoms, 'baseline': baseline, 'old_hyde': old_hyde, 'properties': spec['properties']}
        print(f'[plan] {name}: {len(ids)} rows; existing real HyDE {have}; missing {len(ids) - have}', flush=True)
    if sum(len(d['ids']) for d in datasets.values()) != 2599:
        raise ValueError('Registered evaluation count differs from 2599; no automatic cohort substitution.')
    missing = sum(p['missing_real_hyde'] for p in plans.values())
    print(f'[plan] {missing} missing HyDE requests at most; new V8 cache resumes each response.', flush=True)
    if missing and model_digest() != dev['qwen_digest']:
        raise ValueError('Local Qwen digest differs from frozen development model.')
    for name, h in dev['embedding_sources'].items():
        path = Path(dev['embedding_path']) / name
        if digest(path) != h:
            raise ValueError('Frozen local embedding model changed.')
        expected[str(path)] = h
    config = {'version': 'v8-frozen-retrospective-prediction-1', 'policy_sha256': digest(policy_path),
              'expert_protocol_sha256': digest(dev_path), 'cohorts': plans,
              'sources': {str(p): digest(p) for p in (Path(__file__), HERE / 'run_v8_stage5.ps1')},
              'input_sha256': expected, 'query_labels_opened': False, 'refitting_allowed': False,
              'independent_confirmation_claimed': False,
              'status': 'retrospective_inputs_prediction_only',
              'frozen_strategy': {p: rule['strategy'] for p, rule in policy['policies'].items()}}
    config_path = directory / 'protocol.json'
    if config_path.exists():
        if read(config_path) != config:
            raise ValueError('Stage-5 code/input/plan changed; existing checkpoints preserved.')
    else:
        save(config_path, config)
    context = digest(config_path)
    lock_path = directory / 'all_predictions_frozen.json'
    if lock_path.exists():
        lock = read(lock_path)
        if lock['protocol_sha256'] != context:
            raise ValueError('Prediction lock context differs.')
        for path, h in lock['artifacts'].items():
            if digest(path) != h:
                raise ValueError('Committed prediction artifact changed: ' + path)
        print('[cache] All evaluation predictions already locked. No inference repeated.', flush=True)
        print(lock_path, flush=True)
        return
    if (directory / 'evaluation_labels_opened.json').exists():
        raise ValueError('Prediction generation forbidden after evaluation label access.')

    print('[3/6] Restore frozen train experts and routers. Open TRAIN targets only.', flush=True)
    vectors = np.load(binding['train']['dense_path'], mmap_mode='r', allow_pickle=False)
    source = pd.read_csv(binding['train']['train_csv'], usecols=['material_id', *TARGETS], dtype=str, keep_default_na=False)
    if source.material_id.tolist() != train['ids'].tolist():
        raise ValueError('TRAIN target identity mismatch.')
    targets = {p: numeric(source[p]) for p in TARGETS}
    structured, routers = {}, {}
    for prop in TARGETS:
        structured[prop] = joblib.load(OUT / 'expert_predictions' / ('structured_' + prop + '.joblib'))
        routers[prop] = joblib.load(OUT / 'router_development' / (prop + '_router.joblib'))
        if routers[prop].receipt != policy['policies'][prop]:
            raise ValueError('Frozen router object differs from policy: ' + prop)
    elements = vocab()
    hyde = HyDECache(directory, dev)
    artifacts, summary = {}, {}
    try:
        for name, data in datasets.items():
            print('[4/6] Independent expert predictions + frozen routing: ' + name, flush=True)
            fractions = composition(data['formula'], elements)
            x = structured_features(fractions, data['dense'], data['description'])
            spred = {}
            for prop in data['properties']:
                model = structured[prop]
                value = model.predict_proba(x)[:, 1] if prop == 'is_gap_direct' else np.maximum(0, model.predict(x))
                spred[prop] = value * data['n_atoms'] if prop == 'volume' else value
            row_dir = directory / 'rows' / name
            row_dir.mkdir(parents=True, exist_ok=True)
            packets = []
            for i in tqdm(range(len(data['ids'])), desc=name + ' frozen experts', unit='crystal'):
                mid = str(data['ids'][i])
                row_path = row_dir / (key(mid) + '.json')
                if row_path.exists():
                    envelope = read(row_path)
                    row = envelope['payload']
                    if envelope['sha256'] != key(row) or row['protocol_sha256'] != context or row['material_id'] != mid:
                        raise ValueError('Evaluation row checkpoint changed: ' + mid)
                else:
                    if mid in data['old_hyde']:
                        h, provenance = data['old_hyde'][mid], 'verified_historical_real_hypothesis'
                    else:
                        text = hyde.hypothesis(mid, str(data['formula'][i]), str(data['description'][i]))
                        h, provenance = hyde.encode_one(text), 'new_V8_genuine_Qwen_and_MiniLM'
                    arms = retrieval_row(mid, data['dense'][i], fractions[i], h, data['n_atoms'][i], train, vectors, targets)
                    arms = {prop: arms[prop] for prop in data['properties']}
                    for prop in arms:
                        for method, value in (('llmprop', data['baseline'][prop][i]), ('structured', spred[prop][i])):
                            arms[prop][method] = {'prediction': float(value), 'diagnostics': [0., 0., 0., 0.], 'neighbor_ids': []}
                    row = {'protocol_sha256': context, 'material_id': mid, 'cohort': name,
                           'hyde_provenance': provenance, 'experts': arms}
                    save(row_path, {'payload': row, 'sha256': key(row)})
                packets.append(row)
            arrays = {'ids': data['ids'], 'experts': np.array(EXPERTS), 'targets': np.array(data['properties']),
                      'formula': data['formula']}
            counts = {}
            for prop in data['properties']:
                p = np.array([[r['experts'][prop][e]['prediction'] for e in EXPERTS] for r in packets])
                d = np.array([[r['experts'][prop][e]['diagnostics'] for e in EXPERTS] for r in packets])
                if not np.isfinite(p).all() or (prop == 'is_gap_direct' and np.any((p < 0) | (p > 1))):
                    raise ValueError('Invalid real expert outputs: ' + name + '/' + prop)
                router = routers[prop]
                selected, deployed = router.predict(data['ids'].astype(str).tolist(), p, d)
                hard_routes = router.model.predict(routing_features(p, d)).argmin(axis=1)
                arrays[prop + '_experts'] = p
                arrays[prop + '_diagnostics'] = d
                arrays[prop + '_selected'] = selected
                arrays[prop + '_deployed_route'] = np.array(deployed)
                arrays[prop + '_hard_router'] = p[np.arange(len(p)), hard_routes]
                arrays[prop + '_hard_route'] = np.array([EXPERTS[j] for j in hard_routes])
                arrays[prop + '_best_fixed'] = p[:, router.fixed]
                arrays[prop + '_uniform_mixture'] = p.mean(axis=1)
                counts[prop] = {'selected_strategy': router.strategy, 'deployed_counts': dict(Counter(deployed)),
                                'diagnostic_hard_router_counts': dict(Counter(EXPERTS[j] for j in hard_routes))}
            path = directory / (name + '_predictions.npz')
            atomic_npz(path, **arrays)
            artifacts[str(path)] = digest(path)
            for row_path in sorted(row_dir.glob('*.json')):
                artifacts[str(row_path)] = digest(row_path)
            summary[name] = {'rows': len(data['ids']), 'targets': data['properties'], 'routing': counts}
            print('[checkpoint] Expert and routed predictions locked: ' + name, flush=True)
    finally:
        hyde.close()
    print('[5/6] Verify immutable inputs, model identities and policy before final lock.', flush=True)
    if missing and model_digest() != dev['qwen_digest']:
        raise ValueError('Local Qwen model identity changed during prediction.')
    for path, h in tqdm(expected.items(), desc='Read-only integrity recheck'):
        if digest(path) != h:
            raise ValueError('Frozen input changed during evaluation prediction: ' + path)
    artifacts[str(directory / 'hyde_v8.sqlite3')] = digest(directory / 'hyde_v8.sqlite3')
    summary_path = directory / 'routing_counts.json'
    save(summary_path, {'status': 'prediction_only_no_metrics', 'cohorts': summary})
    artifacts[str(summary_path)] = digest(summary_path)
    save(lock_path, {'protocol_sha256': context, 'policy_sha256': digest(policy_path), 'artifacts': artifacts,
                     'cohorts': summary, 'query_labels_opened': False, 'new_model_fit': False,
                     'independent_confirmation_claimed': False, 'evaluation_design': 'retrospective',
                     'next_stage': 'separate scoring process verifies prediction lock before opening labels'})
    print('[6/6] COMPLETE: 2599 evaluation predictions frozen; no query targets read or scores calculated.', flush=True)
    print(lock_path, flush=True)


if __name__ == '__main__':
    main()
