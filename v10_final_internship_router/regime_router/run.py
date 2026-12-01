from pathlib import Path
from filelock import FileLock
from threadpoolctl import threadpool_limits
from v9_pure_equal_router.common import TARGETS, checked_npz, commit_npz, key, read, save, sha, verify
from ..pipeline import DEV, V9, targets
from .scoring import score
from .policy import fit_target, predict
from .evidence import evidence

SOURCE = Path(__file__).resolve().parents[1] / 'artifacts'
OUT = Path(__file__).resolve().parent / 'artifacts'

def freeze(ctx, datasets, historical_lock, prep, cache_ctx, evidence_map):
    lock = OUT / 'all_predictions_frozen.json'
    if lock.exists():
        old = read(lock)
        if old['context'] != ctx:
            raise ValueError('V10 prediction context changed; existing lock preserved.')
        verify(old['artifacts'])
        return old
    if (OUT / 'evaluation_labels_opened.json').exists():
        raise ValueError('No model fit or prediction updates after V10 scoring started.')
    def read_block(name):
        return {**checked_npz(SOURCE / 'prepared' / (name + '.npz'), cache_ctx), 'calibration_evidence': evidence_map[name]}
    val, guard = map(read_block, DEV)
    train_truth, guard_truth = (targets(datasets[name]['labels'], block['ids'], TARGETS)
                                for name, block in zip(DEV, (val, guard)))
    path = OUT / 'policy_frozen.json'
    development_hashes = {datasets[n]['labels']: sha(datasets[n]['labels']) for n in DEV}
    if path.exists():
        policy = read(path)
        if (policy['context'] != ctx or policy['development_labels'] != development_hashes or
                policy['prepared_sha256'] != sha(SOURCE / 'prepared/complete.json')):
            raise ValueError('Existing V10 policy sources differ.')
    else:
        print('[fit] Validation heads/risk; guard router selection. Evaluation labels closed.', flush=True)
        fitted = {p: fit_target(val, guard, train_truth[p], guard_truth[p], p) for p in TARGETS}
        policy = {'context': ctx, 'targets': fitted, 'development_labels': development_hashes,
                  'prepared_sha256': sha(SOURCE / 'prepared/complete.json'), 'evaluation_labels_used': False,
                  'gate': 'input regimes, neighbor evidence and guard-selected thresholds; no risk regression',
                  'best_fixed_selected_on': 'validation_only', 'static': 'uniform controls; volume excludes Structured'}
        save(path, policy)
    for p, q in policy['targets'].items():
        print(f'[policy] {p}: top-k={q["top_k"]}; fixed={q["best_fixed"]}; heads={q["heads"]}', flush=True)
    artifacts = {str(path): sha(path), str(SOURCE / 'prepared/complete.json'): sha(SOURCE / 'prepared/complete.json')}
    artifacts[str(OUT / 'calibration_evidence.npz')] = sha(OUT / 'calibration_evidence.npz')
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
                           p + '_static': matrix[:, :5].mean(axis=1) if p == 'volume' else matrix.mean(axis=1)})
        dst = OUT / 'predictions' / (name + '.npz')
        commit_npz(dst, ctx, **arrays)
        artifacts[str(dst)] = sha(dst)
        cohorts[name] = {'rows': len(block['ids']), 'properties': spec['properties'], 'labels': spec['labels'],
                         'label_sha256': ref['label_sha256_before_access'], 'regimes': prep['cohorts'][name]['regimes']}
    result = {'context': ctx, 'artifacts': artifacts, 'cohorts': cohorts, 'evaluation_labels_opened': False,
              'design': 'retrospective; V9/V10 cohort results informed architecture; no evaluation labels in fitting'}
    save(lock, result)
    print('[lock] All V10 policies and predictions committed before reading evaluation labels.', flush=True)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / 'run.lock'), timeout=0), threadpool_limits(limits=4):
        prep_path = SOURCE / 'prepared/complete.json'
        prep = read(prep_path)
        verify(prep['artifacts'])
        manifest = V9 / 'inputs/manifest.json'
        historical = V9 / 'all_predictions_frozen.json'
        ctx = key({str(f): sha(f) for f in (prep_path, manifest, historical, Path(__file__), Path(__file__).with_name('policy.py'), Path(__file__).with_name('evidence.py'), Path(__file__).with_name('scoring.py'))})
        complete = OUT / 'score_commit.json'
        if complete.exists():
            saved = read(complete)
            if saved['context'] != ctx:
                raise ValueError('Source context changed; saved results preserved.')
            verify(saved['artifacts'])
            print((OUT / 'terminal_table.txt').read_text(encoding='utf-8'))
            return
        # Scorer expects a local copy of the preparation receipt, not the arrays.
        save(OUT / 'prepared/complete.json', prep)
        frozen = read(OUT / 'all_predictions_frozen.json') if (OUT / 'all_predictions_frozen.json').exists() else freeze(ctx, read(manifest)['datasets'], read(historical), prep, prep['context'], evidence(OUT, ctx, prep))
        score(OUT, ctx, frozen, targets)

if __name__ == '__main__':
    main()
