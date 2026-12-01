"""Paired, composition-cluster uncertainty on locked development forecasts."""
import numpy as np
from scipy import sparse
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score, roc_auc_score

from .policy import EXPERTS, loss

COMPARATORS = (*EXPERTS, 'best_single', 'learned_static', 'equal_mean')


def metrics(y, p, target):
    if target == 'is_gap_direct':
        return {'Brier': float(np.mean((y-p)**2)),
                'ROC_AUC': float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None}
    return {'MAE': float(mean_absolute_error(y, p)),
            'RMSE': float(np.sqrt(mean_squared_error(y, p))),
            'R2': float(r2_score(y, p)), 'MedAE': float(median_absolute_error(y, p))}


def auc_setup(y, p, inverse, groups):
    _, scores = np.unique(p, return_inverse=True)
    shape = (groups, int(scores.max())+1)
    one = np.ones(len(y))
    positive = sparse.csr_matrix((one*y, (inverse, scores)), shape=shape)
    negative = sparse.csr_matrix((one*(1-y), (inverse, scores)), shape=shape)
    return positive, negative


def bootstrap_auc(setup, counts):
    positive, negative = setup
    a = (positive.T@counts.T).T
    b = (negative.T@counts.T).T
    den = a.sum(axis=1)*b.sum(axis=1)
    numerator = (a*(np.cumsum(b, axis=1)-.5*b)).sum(axis=1)
    return np.divide(numerator, den, out=np.full(len(den), np.nan), where=den>0)


def simple_auc(y, p):
    """Tie-aware binary ROC-AUC, used by the paired cluster swap test."""
    order = np.argsort(p, kind='stable')
    values = p[order]
    truth = y[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1])+1, len(y)]
    starts = np.r_[0, ends[:-1]]
    pos = np.add.reduceat(truth, starts)
    neg = ends-starts-pos
    den = pos.sum()*neg.sum()
    if not den:
        return np.nan
    return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/den)


def paired(y, prediction, groups, target, draws=10000, permutations=2048, seed=231126):
    names = list(prediction)
    matrix = np.column_stack([prediction[k] for k in names])
    index = {name: i for i, name in enumerate(names)}
    _, inverse = np.unique(groups, return_inverse=True)
    ng = int(inverse.max())+1
    if ng < 2:
        raise ValueError('Cluster uncertainty requires at least two compositions.')
    n = np.bincount(inverse)
    errors = loss(y[:, None], matrix, target)
    sums = np.column_stack([np.bincount(inverse, weights=errors[:, j]) for j in range(len(names))])
    classification = target == 'is_gap_direct'
    setups = [auc_setup(y, matrix[:, j], inverse, ng) for j in range(len(names))] if classification else None
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, draws, 64):
        counts = rng.multinomial(ng, np.full(ng, 1/ng), size=min(64, draws-start))
        if classification:
            value = np.column_stack([bootstrap_auc(s, counts) for s in setups])
        else:
            value = -(counts@sums)/(counts@n)[:, None]
        boot.append(value)
    boot = np.concatenate(boot)
    good = np.isfinite(boot).all(axis=1)
    boot = boot[good]
    if len(boot) < .95*draws:
        raise ValueError('Too many single-class cluster-bootstrap samples.')
    selected = index['selected']
    raw_metric = {k: metrics(y, matrix[:, j], target) for j, k in enumerate(names)}
    observed = np.array([v['ROC_AUC'] if classification else -v['MAE'] for v in raw_metric.values()])
    comparisons = {}
    alpha = .05/len(COMPARATORS)
    # One set of composition-level signs pairs all comparisons identically.
    signs = rng.choice([-1., 1.], size=(permutations, ng))
    for name in COMPARATORS:
        j = index[name]
        delta = boot[:, selected]-boot[:, j]
        gain = float(observed[selected]-observed[j])
        cluster_delta = sums[:, j]-sums[:, selected]
        secondary_gain = float(cluster_delta.sum()/len(y))
        null_loss = signs@cluster_delta/len(y)
        loss_p = float((1+np.count_nonzero(null_loss >= secondary_gain-1e-14))/(permutations+1))
        if classification:
            # Swap the complete paired prediction vector within each composition.
            exceed = 0
            a, b = matrix[:, selected], matrix[:, j]
            for sign in signs:
                swap = sign[inverse] > 0
                null = simple_auc(y, np.where(swap, b, a))-simple_auc(y, np.where(swap, a, b))
                exceed += null >= gain-1e-14
            primary_p = float((1+exceed)/(permutations+1))
        else:
            primary_p = loss_p
        comparisons[name] = {'primary_gain': gain, 'ci95': np.quantile(delta, [.025, .975]).tolist(),
                             'familywise_one_sided_lower_bound': float(np.quantile(delta, alpha)),
                             'paired_cluster_swap_p_one_sided': primary_p,
                             'mean_loss_reduction': secondary_gain,
                             'loss_cluster_sign_flip_p_one_sided': loss_p}
    # Holm step-down correction across this panel's nine declared contrasts.
    order = sorted(comparisons, key=lambda k: comparisons[k]['paired_cluster_swap_p_one_sided'])
    previous = 0.
    for rank, name in enumerate(order):
        adjusted = min(1., max(previous, (len(order)-rank)*comparisons[name]['paired_cluster_swap_p_one_sided']))
        comparisons[name]['holm_adjusted_p'] = adjusted
        previous = adjusted
    supported = all(c['familywise_one_sided_lower_bound'] > 0 and c['holm_adjusted_p'] < .05
                    for c in comparisons.values())
    winner = min(EXPERTS, key=lambda k: raw_metric[k]['Brier' if classification else 'MAE'])
    if classification:
        winner = max(EXPERTS, key=lambda k: raw_metric[k]['ROC_AUC'])
    oracle = float(np.min(errors[:, :6], axis=1).mean())
    return {'metrics': raw_metric, 'comparisons': comparisons,
            'primary_metric': 'ROC_AUC' if classification else 'MAE',
            'rows': len(y), 'composition_groups': ng, 'bootstrap_draws_valid': len(boot),
            'descriptive_support_against_all_comparators': bool(supported),
            'best_expert_on_heldout_labels_diagnostic_only': winner,
            'oracle_minimum_row_loss_diagnostic_only': oracle,
            'oracle_metric': 'Brier' if classification else 'MAE',
            'uncertainty_scope': 'Retrospective; conditional on fitted folds. Panel-wise nine-contrast correction; not across targets or panels.',
            'randomization_assumption': 'Prediction exchangeability within independent composition clusters under the null.'}
