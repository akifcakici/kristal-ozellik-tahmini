"""Vectorized paired cluster bootstrap/permutation; no computation on import."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from publication_metrics import measures, _paired_tests


def weighted_auc(y, scores, weights):
    order = np.argsort(scores, kind='stable')
    y, s = np.asarray(y)[order], np.asarray(scores)[order]
    w = np.asarray(weights, float)[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    positive = np.add.reduceat(w * y, starts, axis=1)
    negative = np.add.reduceat(w * (1 - y), starts, axis=1)
    numerator = np.sum(positive * (np.cumsum(negative, axis=1) - .5 * negative), axis=1)
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(w), np.nan), where=denominator > 0)


def weighted_median(values, weights):
    order = np.argsort(values, kind='stable')
    v, w = np.asarray(values)[order], weights[:, order]
    total = w.sum(axis=1).astype(int)
    cumulative = np.cumsum(w, axis=1)
    left = np.argmax(cumulative >= ((total - 1) // 2 + 1)[:, None], axis=1)
    right = np.argmax(cumulative >= (total // 2 + 1)[:, None], axis=1)
    return .5 * (v[left] + v[right])


def metric_draws(y, prediction, weights, classification):
    total = weights.sum(axis=1)
    if classification:
        p = np.clip(prediction, 1e-12, 1 - 1e-12)
        return {'ROC_AUC': weighted_auc(y, p, weights),
            'Brier': (weights @ ((y - p) ** 2)) / total,
            'LogLoss': (weights @ (-y * np.log(p) - (1 - y) * np.log1p(-p))) / total}
    error = y - prediction
    sse = weights @ (error ** 2)
    denominator = weights @ (y ** 2) - (weights @ y) ** 2 / total
    return {'MAE': (weights @ np.abs(error)) / total, 'RMSE': np.sqrt(sse / total),
        'R2': 1 - np.divide(sse, denominator, out=np.full(len(total), np.nan), where=denominator > 0),
        'MedAE': weighted_median(np.abs(error), weights)}


def paired(y, baseline, prediction, groups, classification=False, replicates=2000, seed=731):
    y, b, p = map(lambda a: np.asarray(a, float), (y, baseline, prediction))
    if not (np.isfinite(y).all() and np.isfinite(b).all() and np.isfinite(p).all()):
        raise ValueError('Every locked evaluation row needs finite paired predictions/targets.')
    if classification:
        if not set(np.unique(y)).issubset({0., 1.}):
            raise ValueError('Nonbinary electronic classification target.')
        b, p = np.clip(b, 1e-12, 1 - 1e-12), np.clip(p, 1e-12, 1 - 1e-12)
    unique, inverse = np.unique(np.asarray(groups, str), return_inverse=True)
    rng = np.random.default_rng(seed)
    names = measures(y, b, classification)
    bd, pd = {k: [] for k in names}, {k: [] for k in names}
    for start in range(0, replicates, 128):
        size = min(128, replicates - start)
        counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=size)
        weights = counts[:, inverse].astype(float)
        for storage, values in ((bd, metric_draws(y, b, weights, classification)),
                                (pd, metric_draws(y, p, weights, classification))):
            for name, value in values.items():
                storage[name].extend(value.tolist())
    def interval(values):
        finite = np.asarray(values, float)
        finite = finite[np.isfinite(finite)]
        return np.quantile(finite, [.025, .975]).tolist() if len(finite) >= max(100, replicates // 2) else None
    baseline_metrics, challenger = measures(y, b, classification), measures(y, p, classification)
    differences = (y - b) ** 2 - (y - p) ** 2 if classification else np.abs(y - b) - np.abs(y - p)
    cluster_difference = [float(np.mean(differences[inverse == g])) for g in range(len(unique))]
    deltas = {k: np.asarray(pd[k]) - np.asarray(bd[k]) if k in ('ROC_AUC', 'R2')
              else np.asarray(bd[k]) - np.asarray(pd[k]) for k in names}
    gain = None if classification or baseline_metrics['MAE'] == 0 else 100 * (baseline_metrics['MAE'] - challenger['MAE']) / baseline_metrics['MAE']
    result = {'n': len(y), 'clusters': len(unique), 'baseline': baseline_metrics, 'challenger': challenger,
        'bootstrap_replicates': replicates, 'bootstrap_unit': 'reduced composition',
        'baseline_metric_ci95': {k: interval(v) for k, v in bd.items()},
        'metric_ci95': {k: interval(v) for k, v in pd.items()},
        'improvement_ci95': {k: interval(v) for k, v in deltas.items()}, 'gain_percent': gain,
        'gain_percent_ci95': None if classification else interval(np.divide(
            100 * (np.asarray(bd['MAE']) - np.asarray(pd['MAE'])), np.asarray(bd['MAE']),
            out=np.full(replicates, np.nan), where=np.asarray(bd['MAE']) > 0)),
        'primary_cluster_paired_tests': _paired_tests(cluster_difference),
        'paired_loss': 'Brier' if classification else 'absolute error'}
    if classification:
        if len(np.unique(y)) != 2:
            value = None
        elif np.array_equal(b, p):
            value = 1.
        else:
            observed = abs(challenger['ROC_AUC'] - baseline_metrics['ROC_AUC'])
            pooled_y, pooled_scores = np.r_[y, y], np.r_[b, p]
            extreme = 0
            for start in range(0, replicates, 128):
                size = min(128, replicates - start)
                swaps = rng.integers(0, 2, (size, len(unique)))[:, inverse]
                assignment = np.column_stack((1 - swaps, swaps)).astype(float)
                a = weighted_auc(pooled_y, pooled_scores, assignment)
                c = weighted_auc(pooled_y, pooled_scores, 1 - assignment)
                extreme += int(np.sum(np.abs(c - a) >= observed - 1e-12))
            value = (extreme + 1) / (replicates + 1)
        result['auc_paired_cluster_permutation_p'] = value
    return result


def check_math():
    """User-run checks against sklearn and literal replication, including ties."""
    y = np.array([0., 1., 0., 1., 1.])
    scores = np.array([.2, .8, .8, .8, .1])
    weights = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 3, 1], [0, 0, 2, 0, 0]])
    for w, actual in zip(weights, weighted_auc(y, scores, weights)):
        if len(np.unique(np.repeat(y, w))) == 2:
            np.testing.assert_allclose(actual, roc_auc_score(y, scores, sample_weight=w), atol=1e-12)
        elif np.isfinite(actual):
            raise AssertionError('Undefined single-class AUC was invented.')
    for w, actual in zip(weights, weighted_median(scores, weights)):
        np.testing.assert_allclose(actual, np.median(np.repeat(scores, w)), atol=1e-12)
    swaps = np.array([[0, 1, 0, 1, 0], [1, 1, 0, 0, 1]])
    other = scores[::-1]
    assignment = np.column_stack((1 - swaps, swaps))
    actual = weighted_auc(np.r_[y, y], np.r_[scores, other], assignment)
    for s, result in zip(swaps, actual):
        np.testing.assert_allclose(result, roc_auc_score(y, np.where(s, other, scores)), atol=1e-12)
