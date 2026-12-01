"""Supplementary controls: stronger row-trained static weights and constant gating.

Uses the already locked outer folds. No mechanism is reselected after outcomes.
This is a separately registered retrospective analysis, never an independent test.
"""
from pathlib import Path

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from expert_selection import data, policy, scoring
from expert_selection.experiment import OUT as STUDY, METHODS, outer_splits
from aflow_router_mixture_study import fit_weights
from v9_pure_equal_router.common import ROOT, checked_npz, commit_npz, key, read, save, sha, verify

OUT = ROOT/'results/real_research/dynamic_expert_controls'
NAMES = ('selected', 'row_trained_static', 'constant_training_gate')


def score(y, predictions, groups, target):
    _, inverse = np.unique(groups, return_inverse=True)
    ng = int(inverse.max())+1
    sizes = np.bincount(inverse)
    binary = target == 'is_gap_direct'
    observed = [scoring.metrics(y, p, target) for p in predictions.T]
    metric = 'ROC_AUC' if binary else 'MAE'
    utility = np.array([m[metric] if binary else -m[metric] for m in observed])
    error = policy.loss(y[:, None], predictions, target)
    sums = np.column_stack([np.bincount(inverse, weights=error[:, j]) for j in range(3)])
    if binary:
        setups = [scoring.auc_setup(y, p, inverse, ng) for p in predictions.T]
    rng = np.random.default_rng(policy.SEED)
    draws = []
    for start in range(0, 10000, 64):
        counts = rng.multinomial(ng, np.full(ng, 1/ng), size=min(64, 10000-start))
        if binary:
            values = np.column_stack([scoring.bootstrap_auc(s, counts) for s in setups])
        else:
            values = -(counts@sums)/(counts@sizes)[:, None]
        draws.append(values)
    draws = np.concatenate(draws)
    draws = draws[np.isfinite(draws).all(axis=1)]
    if len(draws) < 9500:
        raise ValueError('Insufficient valid cluster draws.')
    signs = rng.choice([-1, 1], size=(2048, ng))
    comparisons = {}
    for j in (1, 2):
        gain = float(utility[0]-utility[j])
        delta = draws[:, 0]-draws[:, j]
        if binary:
            exceed = 0
            a, b = predictions[:, 0], predictions[:, j]
            for sign in signs:
                swap = sign[inverse] > 0
                null = scoring.simple_auc(y, np.where(swap, b, a))-scoring.simple_auc(y, np.where(swap, a, b))
                exceed += null >= gain-1e-14
        else:
            null = signs@(sums[:, j]-sums[:, 0])/len(y)
            exceed = int(np.count_nonzero(null >= gain-1e-14))
        comparisons[NAMES[j]] = {'primary_gain': gain, 'ci95': np.quantile(delta, [.025, .975]).tolist(),
                                 'two_contrast_one_sided_lower_bound': float(np.quantile(delta, .025)),
                                 'paired_cluster_swap_p_one_sided': float((1+exceed)/2049)}
    previous = 0.
    for rank, name in enumerate(sorted(comparisons, key=lambda k: comparisons[k]['paired_cluster_swap_p_one_sided'])):
        previous = min(1., max(previous, (2-rank)*comparisons[name]['paired_cluster_swap_p_one_sided']))
        comparisons[name]['holm_adjusted_p'] = previous
    return {'rows': len(y), 'primary_metric': metric, 'metrics': dict(zip(NAMES, observed)),
            'comparisons': comparisons, 'bootstrap_draws_valid': len(draws),
            'scope': 'Retrospective supplementary controls; two contrasts per panel only.'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        original = read(STUDY/'protocol.json')
        verify(original['pins'])
        verify(read(STUDY/'score_commit.json')['artifacts'])
        blocks, pins = data.load()
        source_locks = sorted(STUDY.glob('folds/*/*/prediction_lock.json'))
        for path in source_locks:
            verify(read(path)['artifacts'])
        protocol = {'evaluation_design': 'retrospective supplementary controls after primary development study',
                    'question': 'Is the benefit due to query dependence, or can constant weights explain it?',
                    'control_definitions': {'row_trained_static': 'MAE/Brier simplex, uniform per training row.',
                                            'constant_training_gate': 'Mean selector weights on OUTER TRAIN rows, applied constantly to outer heldout rows.'},
                    'mechanism_reselection': False, 'bootstrap_draws': 10000, 'permutations': 2048,
                    'pins': {**pins, **{str(p): sha(p) for p in [Path(__file__).resolve(), STUDY/'score_commit.json', *source_locks]},
                             **{str(p): sha(p) for p in Path(policy.__file__).parent.glob('*.py')}}}
        registration = OUT/'protocol.json'
        if registration.exists() and read(registration) != protocol:
            raise ValueError('Supplementary controls already registered under another context.')
        if not registration.exists():
            save(registration, protocol)
        context = key(protocol)
        commit = OUT/'score_commit.json'
        if commit.exists():
            verify(read(commit)['artifacts'])
            print('[controls complete]', OUT/'evaluation.json', flush=True)
            return
        output = {}
        all_artifacts = [registration]
        for target, b in blocks.items():
            folds = {}
            for name, fit, held in outer_splits(b):
                checkpoint = OUT/'predictions'/target/(name+'.npz')
                receipt_file = Path(str(checkpoint)+'.json')
                if checkpoint.exists():
                    a = checked_npz(checkpoint, context)
                else:
                    print('[controls]', target, name, flush=True)
                    directory = STUDY/'folds'/target/name
                    lock = read(directory/'prediction_lock.json')
                    locked = checked_npz(directory/'predictions.npz', lock['context'])
                    if locked['held_indices'].tolist() != held.tolist() or locked['fit_indices'].tolist() != fit.tolist():
                        raise ValueError('Original outer folds changed.')
                    model = joblib.load(directory/'selector.joblib')
                    choice = lock['selection']['selected']
                    fitb = policy.take(b, fit)
                    _, dynamic_weights = model.predict(policy.inputs(fitb))
                    if choice in dynamic_weights:
                        constant = dynamic_weights[choice].mean(axis=0)
                    elif choice == 'best_single':
                        constant = np.eye(6)[model.best]
                    else:
                        constant = model.static
                    y, p = b['y'][fit], b['p'][fit]
                    scale = max(float(np.median(abs(y))), .08) if target != 'is_gap_direct' else 1.
                    weights = fit_weights(p/scale, np.ones((len(y), 1)), y/scale,
                                          np.full(len(y), 1/len(y)), target)[0]
                    predicted = np.column_stack((locked['predictions'][:, METHODS.index('selected')],
                                                  b['p'][held]@weights, b['p'][held]@constant))
                    commit_npz(checkpoint, context, held_indices=held, predictions=predicted,
                               row_static_weights=weights, constant_gate_weights=constant)
                    a = checked_npz(checkpoint, context)
                all_artifacts += [checkpoint, receipt_file]
                folds[name] = a
            lock_path = OUT/target/'all_predictions_frozen.json'
            artifacts = {str(p): sha(p) for p in all_artifacts if p.parent.name == target}
            state = {'context': context, 'artifacts': artifacts}
            if lock_path.exists() and read(lock_path) != state:
                raise ValueError('Supplementary prediction lock changed.')
            if not lock_path.exists():
                save(lock_path, state)
            verify(artifacts)
            all_artifacts.append(lock_path)
            panel_data = {'pooled_group_oof': [v for k, v in folds.items() if k.startswith('group_')]}
            panel_data.update({k: [v] for k, v in folds.items() if k.startswith('source_')})
            output[target] = {}
            for panel, parts in panel_data.items():
                path = OUT/target/(panel+'.json')
                if path.exists():
                    cached = read(path)
                    if cached['prediction_lock_sha256'] != sha(lock_path):
                        raise ValueError('Supplementary score provenance changed.')
                    r = cached['result']
                else:
                    idx = np.concatenate([a['held_indices'] for a in parts])
                    pred = np.concatenate([a['predictions'] for a in parts])
                    print('[controls score]', target, panel, flush=True)
                    r = score(b['y'][idx], pred, b['groups'][idx], target)
                    save(path, {'prediction_lock_sha256': sha(lock_path), 'result': r})
                output[target][panel] = r
                all_artifacts.append(path)
        verify(protocol['pins'])
        evaluation = OUT/'evaluation.json'
        save(evaluation, {'status': 'completed_retrospective', 'protocol_sha256': sha(registration),
                          'targets': output, 'prospective_targets_accessed': False})
        all_artifacts.append(evaluation)
        save(commit, {'context': context, 'artifacts': {str(p): sha(p) for p in all_artifacts}})
        print('[controls complete]', evaluation, flush=True)


if __name__ == '__main__':
    main()
