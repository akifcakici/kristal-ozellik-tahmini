"""Cache-only V10 preparation, policy freeze, predictions and final scoring."""
from collections import Counter
import json
from pathlib import Path
import sqlite3

from filelock import FileLock
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v9_pure_equal_router.common import (ROOT, OUT as V9, EXPERTS, TARGETS, checked_npz,
                                          commit_npz, key, numeric, read, save, sha, verify)
from v9_pure_equal_router.inputs import assert_packet
from .heads import ARMS, MOTIF, OTHER_HEADS, VOLUME_HEADS, VolumeCalibration, element_set, metadata, weights
from .router import counts_by_regime, fit_target, predict
from .scoring import score

HOME = Path(__file__).resolve().parent
OUT = HOME / 'artifacts'
DEV = ('validation', 'guard')
SEM = ROOT / 'results/real_research/semantic_v2'
PUBLIC = ROOT / 'results/real_research/textedge_public'
RAW = SEM / 'llmprop_residual_train_volume_raw.csv'
BLIND = SEM / 'residual_train_blind.csv'
NORMALIZER = PUBLIC / 'normalization_frozen.json'


def require_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError('Source checksum mismatch: ' + str(path))
    return actual


def context():
    files = [*sorted(HOME.glob('*.py')), HOME / 'run_v10_final.ps1', ROOT / 'publication_metrics.py',
             V9 / 'protocol.json', V9 / 'inputs/manifest.json', V9 / 'all_predictions_frozen.json',
             V9 / 'policy_frozen.json', V9 / 'models/pure_train_experts.joblib.json', NORMALIZER,
             Path(str(RAW) + '.manifest.json'), Path(str(RAW) + '.jsonl.manifest.json')]
    return key({str(f): sha(f) for f in files})


def sources():
    protocol = read(V9 / 'protocol.json')
    ctx = sha(V9 / 'protocol.json')
    policy, prediction = (read(V9 / f) for f in ('policy_frozen.json', 'all_predictions_frozen.json'))
    if any(p['context'] != ctx for p in (policy, prediction)):
        raise ValueError('V9 protocol and frozen artifacts do not match.')
    if prediction['policy_sha256'] != sha(V9 / 'policy_frozen.json'):
        raise ValueError('V9 policy fingerprint differs.')
    # Only code actually reused by this run (no V9 embedding/HyDE generation).
    for path, digest in protocol['sources'].items():
        p = Path(path)
        if p.name in ('engine.py', 'common.py', 'inputs.py', 'official_llmprop.py') or (
                'tokenizers' in p.parts or 'stopwords' in p.parts):
            require_hash(p, digest)
    manifest = read(V9 / 'inputs/manifest.json')
    datasets = manifest['datasets']
    if set(datasets) != {'train', *DEV, *prediction['cohorts']}:
        raise ValueError('Unexpected V9 cohort registry.')
    return protocol, ctx, datasets, policy, prediction


def collect_queries(datasets, v9ctx, policy, prediction):
    bundles, required, all_ids = {}, set(), set()
    for name, spec in datasets.items():
        if name == 'train':
            continue
        print('[V9 cache] Read masked inputs and ranked neighbors:', name, flush=True)
        path = V9 / 'experts' / (name + '.npz')
        pins = policy['artifacts'] if name in DEV else prediction['artifacts']
        require_hash(path, pins[str(path)])
        b = checked_npz(path, v9ctx)
        require_hash(spec['packet_path'], spec['packet_sha256'])
        with Path(spec['packet_path']).open(encoding='utf-8') as f:
            rows = [json.loads(line) for line in f]
        ids = [r['material_id'] for r in rows]
        if (len(ids) != spec['rows'] or len(set(ids)) != len(ids) or set(ids) & all_ids or
                ids != b['ids'].tolist() or b['experts'].tolist() != list(EXPERTS) or
                b['targets'].tolist() != spec['properties'] or
                [r['payload_sha256'] for r in rows] != b['payloads'].tolist() or
                [r['composition_group'] for r in rows] != b['groups'].tolist()):
            raise ValueError('V9 frozen input identity/order mismatch: ' + name)
        all_ids.update(ids)
        donors = {p: [] for p in spec['properties']}
        row_hashes = []
        for j, r in enumerate(rows):
            assert_packet(r)
            envelope = read(V9 / 'expert_rows' / name / (key(r['material_id']) + '.json'))
            record = envelope['record']
            if (key(record) != envelope['sha256'] or record['material_id'] != ids[j] or
                    record['context'] != v9ctx or record['payload_sha256'] != r['payload_sha256'] or
                    record['input_contract'] != 'common_masked_query_only'):
                raise ValueError('V9 donor provenance mismatch: ' + ids[j])
            row_hashes.append(envelope['sha256'])
            for p in donors:
                experts = record['experts'][p]
                for i, arm in enumerate(EXPERTS):
                    if (experts[arm]['prediction'] != b[p + '_predictions'][j, i] or
                            not np.array_equal(experts[arm]['confidence'], b[p + '_confidence'][j, i])):
                        raise ValueError('V9 row and frozen expert matrix differ.')
                ids_by_arm = [experts[arm]['neighbor_ids'] for arm in ARMS]
                for d in ids_by_arm:
                    if not d or len(d) > 8 or len(set(d)) != len(d):
                        raise ValueError('Invalid frozen donor list.')
                    required.update(d)
                donors[p].append(ids_by_arm)
        bundles[name] = (b, rows, donors, key(row_hashes))
    return bundles, required, all_ids


def calibration_inputs():
    raw_meta, signature = (read(str(RAW) + s) for s in ('.manifest.json', '.jsonl.manifest.json'))
    require_hash(RAW, raw_meta['sha256'])
    require_hash(BLIND, signature['input_sha256'])
    if (raw_meta['synthetic'] is not False or raw_meta['active_keys_loaded_strictly'] is not True or
            signature['preprocessing'] != 'official_all' or signature['max_length'] != 888 or
            signature['checkpoint_sha256'] != raw_meta['checkpoint_sha256']):
        raise ValueError('Nonofficial or unpinned TRAIN LLM-Prop volume cache.')
    blind = pd.read_csv(BLIND, usecols=['material_id', 'description'], dtype=str, keep_default_na=False)
    raw = pd.read_csv(RAW, usecols=['material_id', 'raw_prediction_volume'], dtype=str, keep_default_na=False)
    if (blind.material_id.duplicated().any() or len(raw) != raw_meta['rows'] or
            blind.material_id.tolist() != raw.material_id.tolist()):
        raise ValueError('TRAIN LLM-Prop source IDs differ.')
    return blind, raw, signature


def load_train(spec, model, wanted, calibration_ids, queries):
    require_hash(spec['packet_path'], spec['packet_sha256'])
    groups, elements, lengths, meta, donor_text = Counter(), Counter(), [], {}, {}
    train_ids = model.ids.tolist()
    if len(train_ids) != spec['rows'] or len(set(train_ids)) != len(train_ids) or set(train_ids) & queries:
        raise ValueError('TRAIN identity overlaps development/evaluation or has duplicates.')
    with Path(spec['packet_path']).open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            mid, group = r['material_id'], r['composition_group']
            if i >= len(train_ids) or mid != train_ids[i]:
                raise ValueError('Frozen TRAIN text and retrieval index differ.')
            lengths.append(len(r['masked_description']))
            if group != 'unknown_formula':
                groups[group] += 1
                elements[element_set(group)] += 1
            if mid in wanted:
                assert_packet(r)
                meta[mid] = metadata(r)
                if mid in calibration_ids:
                    donor_text[mid] = r['masked_description']
    if len(lengths) != len(train_ids) or set(meta) != wanted or set(donor_text) != calibration_ids:
        raise ValueError('Some calibration/retrieval neighbors are not genuine TRAIN members.')
    return {mid: i for i, mid in enumerate(train_ids)}, meta, donor_text, groups, elements, float(np.quantile(lengths, .85))


def compatible_donors(model, blind, raw, donor_text, index, meta):
    # Tokenization only: no encoder, T5 weights, Ollama or embedding runtime.
    from v9_pure_equal_router.inputs import Canonicalizer
    canonical = Canonicalizer()
    same = []
    for start in range(0, len(blind), 128):
        part = blind.iloc[start:start + 128]
        old = [canonical.official_preprocess(s, canonical.words) for s in part.description]
        new = [donor_text[m] for m in part.material_id]
        a, b = (canonical.tokenizer(t, truncation=True, max_length=888, add_special_tokens=True)['input_ids']
                for t in (old, new))
        same.extend(x == y for x, y in zip(a, b))
    indices = np.array([index[m] for m in blind.material_id])
    volume = model.targets['volume'][indices]
    n = read(NORMALIZER)['normalizers']['volume']
    base = numeric(raw.raw_prediction_volume) * n['scale'] + n['offset']
    if not np.isfinite(base).all():
        raise ValueError('Invalid official TRAIN baseline.')
    same = np.asarray(same)
    keep = same & np.isfinite(volume) & (volume > 0) & (base > 1)
    if keep.sum() < 24:
        raise ValueError('Too few genuine token-compatible positive TRAIN volume baselines.')
    report = {'available_raw': len(raw), 'exact_input_token_match': int(same.sum()),
              'usable_positive_pairs': int(keep.sum()), 'training_ids_sha256': key(blind.material_id[keep].tolist()),
              'band_gap_train_llmprop_cache': 'unavailable', 'is_gap_direct_train_llmprop_cache': 'unavailable'}
    return VolumeCalibration(model, indices[keep], volume[keep], base[keep], meta), report


def verify_baseline_checkpoint(name, signature):
    sources = read(V9 / 'experts' / (name + '.npz.baseline_sources.json'))
    hits = [(p, h) for p, h in sources.items() if p.endswith('_volume_raw.csv.jsonl.manifest.json')]
    if len(hits) != 1:
        raise ValueError('Missing original query volume baseline provenance: ' + name)
    p, h = hits[0]
    require_hash(p, h)
    if read(p)['checkpoint_sha256'] != signature['checkpoint_sha256']:
        raise ValueError('TRAIN/query LLM-Prop volume checkpoints differ.')


def cached_hypotheses(db, rows, digest):
    texts = []
    for r in rows:
        k = key({'payload': r['payload_sha256'], 'model': digest,
                 'prompt_version': 'masked-independent-short-1', 'seed': 92026})
        original = db.execute('SELECT payload FROM responses WHERE key=?', (k,)).fetchone()
        if not original:
            raise ValueError('No completed V9 masked HyDE hypothesis for ' + r['material_id'])
        value = json.loads(original[0])
        if (value['input_payload_sha256'] != r['payload_sha256'] or value['model_digest'] != digest or
                value['source_input'] != 'own_common_masked_query_only' or value['synthetic'] is not False or
                value['cross_query_prompt_attention'] is not False):
            raise ValueError('Unsafe/unmatched HyDE cache.')
        normalized = db.execute('SELECT payload FROM normalized_responses WHERE key=?', (k,)).fetchone()
        if normalized:
            extra = json.loads(normalized[0])
            if extra['parent_payload_sha256'] != key(value):
                raise ValueError('HyDE redaction parent differs.')
            value = extra
        texts.append(value['masked_hypothesis'])
    return texts


def vectors(name, texts, ctx, train_receipt):
    directory = V9 / 'masked_vectors' / name
    meta = read(directory / 'complete.json')
    stamp = key({'texts': texts, 'sources': train_receipt['embedding_sources'],
                 'pooling': 'token-weighted224', 'context': ctx})
    if meta['stamp'] != stamp or meta['masked_only'] is not True or meta['rows'] != len(texts):
        raise ValueError('Masked embedding text/cache mismatch: ' + name)
    path = directory / 'vectors.npy'
    require_hash(path, meta['sha256'])
    matrix = np.load(path, allow_pickle=False, mmap_mode='r')
    if matrix.shape != (len(texts), 384) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError('Invalid V9 masked vector array.')
    return matrix


def prepare_block(bundle, pool, model, donor_meta, index, groups, elements, stress_cut, qvec, hvec):
    b, rows, donors, _ = bundle
    n = len(rows)
    block = {k: b[k] for k in ('ids', 'groups')}
    block.update(regimes=np.zeros(n, dtype=int), features=np.empty((n, 5)))
    for p in donors:
        block[p + '_raw'] = b[p + '_predictions']
        block[p + '_confidence'] = b[p + '_confidence']
        width = len(VOLUME_HEADS if p == 'volume' else OTHER_HEADS)
        block[p + '_heads'] = np.empty((n, 4, width))
        block[p + '_support'] = np.empty((n, 8))
    block['global_calibration'] = np.maximum(b['volume_predictions'][:, 0], 1.) * np.exp(pool.global_log)
    for start in range(0, n, 64):
        end = min(start + 64, n)
        batch = rows[start:end]
        matches = pool.retrieve([r['masked_description'] for r in batch], qvec[start:end], hvec[start:end])
        for j, (r, ranked) in enumerate(zip(batch, matches), start):
            q = metadata(r)
            text = r['masked_description']
            exact = groups[q.group]
            stress = len(text) >= stress_cut
            regime = (4 if not q.frac else 0 if exact else 1)
            block['regimes'][j] = regime + (int(stress) if regime == 4 else 2 * int(stress))
            block['features'][j] = [np.log1p(exact), np.log1p(elements[element_set(q.group)]),
                                    np.log1p(len(text)), np.log1p(len(MOTIF.findall(text))), float(bool(q.frac))]
            for p, records in donors.items():
                base = b[p + '_predictions'][j, 0]
                for i, mids in enumerate(records[j]):
                    w, overlap = weights(q, [donor_meta[m] for m in mids])
                    y = model.targets[p][[index[m] for m in mids]]
                    if not np.isfinite(y).all():
                        raise ValueError('V9 donor lacks a genuine TRAIN target.')
                    direct = float(w @ y)
                    if p == 'is_gap_direct':
                        # Weighted binary labels can exceed 1 by one ulp.
                        direct = float(np.clip(direct, 0., 1.))
                    old = b[p + '_predictions'][j, i + 1]
                    if p == 'volume':
                        correction, ess = pool.corrections(base, q, ranked[i], direct)
                        values = (old, direct, *correction)
                        support = ess / 24
                    else:
                        values = (old, direct, .5 * (base + direct), .25 * base + .75 * direct)
                        support = float(1 / (w @ w)) / 8
                    block[p + '_heads'][j, i] = values
                    block[p + '_support'][j, 2*i:2*i+2] = overlap, support
    if any(not np.isfinite(a).all() for a in block.values() if a.dtype.kind in 'fci'):
        raise ValueError('Nonfinite prepared head or gating features.')
    return block


def prepare(ctx, protocol, v9ctx, datasets, policy, prediction):
    directory = OUT / 'prepared'
    lock = directory / 'complete.json'
    if lock.exists():
        old = read(lock)
        if old['context'] != ctx:
            raise ValueError('V10 preparation context changed; old artifacts preserved.')
        verify(old['artifacts'])
        print('[cache] V10 compact heads and regime features reused.', flush=True)
        return old
    bundles, wanted, queries = collect_queries(datasets, v9ctx, policy, prediction)
    blind, raw, signature = calibration_inputs()
    calibration_ids = set(blind.material_id)
    model_path = V9 / 'models/pure_train_experts.joblib'
    receipt = read(str(model_path) + '.json')
    if receipt['context'] != v9ctx:
        raise ValueError('TRAIN expert context differs.')
    require_hash(model_path, receipt['sha256'])
    model = joblib.load(model_path, mmap_mode='r')
    print('[TRAIN] Scan masked text and verify official donor tokens. No encoder inference.', flush=True)
    index, meta, text, groups, elements, stress_cut = load_train(
        datasets['train'], model, wanted | calibration_ids, calibration_ids, queries)
    pool, coverage = compatible_donors(model, blind, raw, text, index, meta)
    print('[TRAIN volume calibration]', coverage, flush=True)
    print('[TRAIN] Masked text stress cut (85th percentile, characters):', stress_cut, flush=True)
    source_db = sqlite3.connect((V9 / 'masked_hyde.sqlite3').as_uri() + '?mode=ro', uri=True)
    artifacts, audited = {}, {}
    try:
        for name, bundle in bundles.items():
            print('[heads] Build V10 head candidates:', name, flush=True)
            verify_baseline_checkpoint(name, signature)
            b, rows, _, row_hash = bundle
            texts = [r['masked_description'] for r in rows]
            qvec = vectors(name + '_query', texts, v9ctx, receipt)
            hvec = vectors(name + '_STRICT_hyde', cached_hypotheses(source_db, rows, protocol['qwen_digest']), v9ctx, receipt)
            if not np.array_equal(qvec, b['query'][:, :384]):
                raise ValueError('Query vector ordering differs from the V9 expert cache.')
            block = prepare_block(bundle, pool, model, meta, index, groups, elements, stress_cut, qvec, hvec)
            path = directory / (name + '.npz')
            commit_npz(path, ctx, **block)
            artifacts[str(path)] = sha(path)
            audited[name] = {'v9_neighbor_rows_sha256': row_hash, 'regimes': counts_by_regime(block),
                             'volume_residual_supported_rows': {
                                 arm: int(np.count_nonzero(block['volume_support'][:, 2*i+1]))
                                 for i, arm in enumerate(ARMS)}}
    finally:
        source_db.close()
    result = {'context': ctx, 'artifacts': artifacts, 'train_volume_calibration': coverage,
              'train_text_stress_cut': stress_cut, 'cohorts': audited, 'evaluation_labels_used': False}
    save(lock, result)
    return result


def targets(path, ids, properties):
    frame = pd.read_csv(path, usecols=['material_id', *properties], dtype=str, keep_default_na=False)
    if frame.material_id.duplicated().any() or not set(ids).issubset(set(frame.material_id)):
        raise ValueError('Missing or duplicate real target identities: ' + str(path))
    selected = frame.set_index('material_id').loc[list(ids)]
    y = {p: numeric(selected[p]) for p in properties}
    if any(not np.isfinite(a).all() for a in y.values()):
        raise ValueError('Incomplete real targets; no dropped rows or imputation.')
    if 'is_gap_direct' in y and not np.isin(y['is_gap_direct'], [0., 1.]).all():
        raise ValueError('Nonbinary classification target.')
    return y


def freeze(ctx, datasets, historical_lock, prep):
    lock = OUT / 'all_predictions_frozen.json'
    if lock.exists():
        old = read(lock)
        if old['context'] != ctx:
            raise ValueError('V10 prediction context changed; existing lock preserved.')
        verify(old['artifacts'])
        return old
    if (OUT / 'evaluation_labels_opened.json').exists():
        raise ValueError('No model fit or prediction updates after V10 scoring started.')
    read_block = lambda name: checked_npz(OUT / 'prepared' / (name + '.npz'), ctx)
    val, guard = map(read_block, DEV)
    train_truth, guard_truth = (targets(datasets[name]['labels'], block['ids'], TARGETS)
                                for name, block in zip(DEV, (val, guard)))
    path = OUT / 'policy_frozen.json'
    development_hashes = {datasets[n]['labels']: sha(datasets[n]['labels']) for n in DEV}
    if path.exists():
        policy = read(path)
        if (policy['context'] != ctx or policy['development_labels'] != development_hashes or
                policy['prepared_sha256'] != sha(OUT / 'prepared/complete.json')):
            raise ValueError('Existing V10 policy sources differ.')
    else:
        print('[fit] Validation heads/risk; guard router selection. Evaluation labels closed.', flush=True)
        fitted = {p: fit_target(val, guard, train_truth[p], guard_truth[p], p) for p in TARGETS}
        policy = {'context': ctx, 'targets': fitted, 'development_labels': development_hashes,
                  'prepared_sha256': sha(OUT / 'prepared/complete.json'), 'evaluation_labels_used': False,
                  'gate': 'per-crystal relative ridge risk + shrunk regime prior; guard top-k soft mixture',
                  'best_fixed_selected_on': 'validation_only', 'static': 'uniform six headed experts'}
        save(path, policy)
    for p, q in policy['targets'].items():
        print(f'[policy] {p}: top-k={q["top_k"]}; fixed={q["best_fixed"]}; heads={q["heads"]}', flush=True)
    artifacts = {str(path): sha(path), str(OUT / 'prepared/complete.json'): sha(OUT / 'prepared/complete.json')}
    cohorts = {}
    for name, ref in historical_lock['cohorts'].items():
        spec = datasets[name]
        if ref['labels'] != spec['labels'] or ref['properties'] != spec['properties']:
            raise ValueError('Historical cohort target contract differs.')
        block = read_block(name)
        arrays = {k: block[k] for k in ('ids', 'groups', 'regimes', 'global_calibration')}
        for p in spec['properties']:
            q = policy['targets'][p]
            matrix, router, weights, routes = predict(q, block, p)
            arrays.update({p + '_experts': matrix, p + '_router': router, p + '_weights': weights,
                           p + '_routes': routes, p + '_fixed': matrix[:, q['fixed_index']],
                           p + '_static': matrix.mean(axis=1)})
        dst = OUT / 'predictions' / (name + '.npz')
        commit_npz(dst, ctx, **arrays)
        artifacts[str(dst)] = sha(dst)
        cohorts[name] = {'rows': len(block['ids']), 'properties': spec['properties'], 'labels': spec['labels'],
                         'label_sha256': ref['label_sha256_before_access'], 'regimes': prep['cohorts'][name]['regimes']}
    result = {'context': ctx, 'artifacts': artifacts, 'cohorts': cohorts, 'evaluation_labels_opened': False,
              'design': 'retrospective; V9 cohort results were already public to project development'}
    save(lock, result)
    print('[lock] All V10 policies and predictions committed before reading evaluation labels.', flush=True)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'run.lock'), timeout=0), threadpool_limits(limits=4):
        ctx = context()
        complete = OUT / 'score_commit.json'
        if complete.exists():
            saved = read(complete)
            if saved['context'] != ctx:
                raise ValueError('Completed V10 source context changed; previous results preserved.')
            verify(saved['artifacts'])
            print('[cache] Complete V10 numerical results. No fit/inference.', flush=True)
            print((OUT / 'terminal_table.txt').read_text(encoding='utf-8'))
            return
        # Once scoring starts, do not return to preparation or fitting.
        lock = OUT / 'all_predictions_frozen.json'
        if lock.exists():
            frozen = read(lock)
            if frozen['context'] != ctx:
                raise ValueError('Frozen V10 context differs.')
            verify(frozen['artifacts'])
        else:
            if (OUT / 'evaluation_labels_opened.json').exists():
                raise ValueError('Evaluation access without a valid prediction lock.')
            protocol, v9ctx, datasets, policy, previous = sources()
            prep = prepare(ctx, protocol, v9ctx, datasets, policy, previous)
            frozen = freeze(ctx, datasets, previous, prep)
        score(OUT, ctx, frozen, targets)


if __name__ == '__main__':
    main()
