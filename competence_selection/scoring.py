"""General paired comparison against all experts, strong statics, and prior selector."""
import numpy as np

from expert_selection import policy as shared, scoring as helpers

COMPARATORS = (*shared.EXPERTS, 'best_single', 'row_static', 'source_static', 'equal_mean', 'previous_selected')


def score(y, predictions, groups, target, draws=10000, permutations=2048):
    names = list(predictions)
    p = np.column_stack([predictions[k] for k in names])
    ix = {k: i for i, k in enumerate(names)}
    selected = ix['selected']
    _, inverse = np.unique(groups, return_inverse=True)
    ng = int(inverse.max())+1
    sizes = np.bincount(inverse)
    if ng < 2:
        raise ValueError('Insufficient composition clusters.')
    binary = target == 'is_gap_direct'
    errors = shared.loss(y[:, None], p, target)
    sums = np.column_stack([np.bincount(inverse, weights=errors[:, j]) for j in range(len(names))])
    metrics = {k: helpers.metrics(y, p[:, j], target) for j, k in enumerate(names)}
    metric = 'ROC_AUC' if binary else 'MAE'
    utility = np.array([m[metric] if binary else -m[metric] for m in metrics.values()])
    if binary:
        setups = [helpers.auc_setup(y, p[:, j], inverse, ng) for j in range(len(names))]
    rng = np.random.default_rng(shared.SEED)
    boot = []
    for start in range(0, draws, 64):
        counts = rng.multinomial(ng, np.full(ng, 1/ng), size=min(64, draws-start))
        values = np.column_stack([helpers.bootstrap_auc(s, counts) for s in setups]) if binary else -(counts@sums)/(counts@sizes)[:, None]
        boot.append(values)
    boot = np.concatenate(boot)
    boot = boot[np.isfinite(boot).all(axis=1)]
    if len(boot) < .95*draws:
        raise ValueError('Too many invalid bootstrap samples.')
    signs = rng.choice([-1, 1], size=(permutations, ng))
    comparisons = {}
    for name in COMPARATORS:
        j = ix[name]
        gain = float(utility[selected]-utility[j])
        delta = boot[:, selected]-boot[:, j]
        if binary:
            exceed = 0
            a, b = p[:, selected], p[:, j]
            for sign in signs:
                swap = sign[inverse] > 0
                null = helpers.simple_auc(y, np.where(swap, b, a))-helpers.simple_auc(y, np.where(swap, a, b))
                exceed += null >= gain-1e-14
        else:
            null = signs@(sums[:, j]-sums[:, selected])/len(y)
            exceed = int(np.count_nonzero(null >= gain-1e-14))
        comparisons[name] = {'primary_gain': gain, 'ci95': np.quantile(delta, [.025, .975]).tolist(),
                             'familywise_one_sided_lower_bound': float(np.quantile(delta, .05/len(COMPARATORS))),
                             'paired_cluster_swap_p_one_sided': float((exceed+1)/(permutations+1))}
    previous = 0.
    for rank, name in enumerate(sorted(comparisons, key=lambda k: comparisons[k]['paired_cluster_swap_p_one_sided'])):
        previous = min(1., max(previous, (len(COMPARATORS)-rank)*comparisons[name]['paired_cluster_swap_p_one_sided']))
        comparisons[name]['holm_adjusted_p'] = previous
    best = max(shared.EXPERTS, key=lambda k: metrics[k]['ROC_AUC']) if binary else min(shared.EXPERTS, key=lambda k: metrics[k]['MAE'])
    return {'rows': len(y), 'composition_groups': ng, 'primary_metric': metric,
            'metrics': metrics, 'comparisons': comparisons, 'bootstrap_draws_valid': len(boot),
            'best_expert_diagnostic_only': best,
            'descriptive_support_over_all': all(c['familywise_one_sided_lower_bound'] > 0 and c['holm_adjusted_p'] < .05 for c in comparisons.values()),
            'uncertainty_scope': 'Conditional on fitted folds; 11 comparisons per panel, not corrected across panels or targets; retrospective only.'}
