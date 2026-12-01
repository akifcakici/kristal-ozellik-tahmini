import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, accuracy_score, confusion_matrix

from expert_selection.scoring import auc_setup, bootstrap_auc


def compare(y, forecasts, groups, thresholds, draws=10000, seed=271126):
    y = np.asarray(y, float)
    if np.unique(y).tolist() != [0., 1.] or min((y == 0).sum(), (y == 1).sum()) < 50:
        raise ValueError('At least 50 direct and 50 indirect records are required.')
    names = list(forecasts); matrix = np.column_stack([forecasts[k] for k in names])
    if matrix.shape[0] != len(y) or not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError('Invalid probability population.')
    _, inverse = np.unique(groups, return_inverse=True); ng = int(inverse.max())+1
    if ng < 2: raise ValueError('Composition-cluster uncertainty requires multiple groups.')
    setups = [auc_setup(y, matrix[:, j], inverse, ng) for j in range(len(names))]
    rng = np.random.default_rng(seed); boot = []
    for start in range(0, draws, 64):
        counts = rng.multinomial(ng, np.full(ng, 1/ng), size=min(64, draws-start))
        boot.append(np.column_stack([bootstrap_auc(s, counts) for s in setups]))
    boot = np.concatenate(boot); boot = boot[np.isfinite(boot).all(axis=1)]
    if len(boot) < .99*draws: raise ValueError('Too many single-class bootstrap populations.')
    delta = boot[:, names.index('system')]-boot[:, names.index('llmprop')]
    lo, hi = np.quantile(delta, [.025, .975]); lower = float(np.quantile(delta, .05/3))
    metrics = {}
    for name, probability in forecasts.items():
        decision = probability >= thresholds[name]
        metrics[name] = {'ROC_AUC': float(roc_auc_score(y, probability)), 'Brier': float(np.mean((y-probability)**2)),
                         'Accuracy': float(accuracy_score(y, decision)), 'BalancedAccuracy': float(balanced_accuracy_score(y, decision)),
                         'F1': float(f1_score(y, decision, zero_division=0)),
                         'ConfusionMatrix': confusion_matrix(y, decision, labels=[0, 1]).tolist()}
    return {'rows': len(y), 'composition_groups': ng, 'class_counts': {'direct': int(y.sum()), 'indirect': int((y == 0).sum())},
            'metrics': metrics, 'auc_gain_vs_llmprop': metrics['system']['ROC_AUC']-metrics['llmprop']['ROC_AUC'],
            'ci95': [float(lo), float(hi)], 'three_property_adjusted_one_sided_lower_bound': lower,
            'superiority_supported': lower > 0, 'bootstrap_draws_valid': len(boot),
            'decision_rule': 'One primary directness contrast: system vs official LLM-Prop; one-sided alpha .05/3 composition-cluster bootstrap bound.',
            'uncertainty_scope': 'Conditional on frozen models; equality-of-AUC assessed by cluster-bootstrap difference, not raw-score exchangeability.'}
