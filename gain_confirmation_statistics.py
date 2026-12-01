"""Paired MAE comparisons, conditional on frozen predictions; no model selection."""
import numpy as np
from expert_selection.scoring import metrics


def evaluate(y, predictions, groups, controls, draws=10000, randomizations=10000, seed=231126):
    y = np.asarray(y, float)
    names = list(controls)+['linear_dynamic_control', 'constant_gate_control']
    if len(set(controls)) != len(controls) or len(y) < 2 or not np.isfinite(y).all():
        raise ValueError('Invalid scoring population or controls.')
    matrix = np.column_stack([predictions[k] for k in names])
    candidate = np.asarray(predictions['candidate'], float)
    if matrix.shape != (len(y), len(names)) or candidate.shape != y.shape or not np.isfinite(matrix).all() or not np.isfinite(candidate).all():
        raise ValueError('Invalid frozen predictions.')
    _, inverse = np.unique(groups, return_inverse=True)
    ng = int(inverse.max())+1
    if ng < 2: raise ValueError('At least two independent composition clusters required.')
    sizes = np.bincount(inverse)
    delta = abs(y[:, None]-matrix)-abs(y-candidate)[:, None]
    sums = np.column_stack([np.bincount(inverse, weights=delta[:, j]) for j in range(len(names))])
    observed = delta.mean(axis=0)
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, draws, 128):
        counts = rng.multinomial(ng, np.full(ng, 1/ng), size=min(128, draws-start))
        boot.append((counts@sums)/(counts@sizes)[:, None])
    boot = np.concatenate(boot)
    exceed = np.zeros(len(controls), int)
    for start in range(0, randomizations, 128):
        signs = rng.choice([-1, 1], size=(min(128, randomizations-start), ng))
        null = signs@sums[:, :len(controls)]/len(y)
        exceed += np.sum(null >= observed[:len(controls)]-1e-14, axis=0)
    result = {}
    for j, name in enumerate(controls):
        result[name] = {'mae_reduction': float(observed[j]), 'ci95': np.quantile(boot[:, j], [.025, .975]).tolist(),
                        'familywise_one_sided_lower_bound': float(np.quantile(boot[:, j], .05/len(controls))),
                        'paired_cluster_swap_p_one_sided': float((exceed[j]+1)/(randomizations+1))}
    previous = 0.
    for rank, name in enumerate(sorted(result, key=lambda k: result[k]['paired_cluster_swap_p_one_sided'])):
        previous = min(1., max(previous, (len(controls)-rank)*result[name]['paired_cluster_swap_p_one_sided']))
        result[name]['holm_adjusted_p'] = previous
    secondary = {name: {'mae_reduction': float(observed[j]), 'ci95_descriptive': np.quantile(boot[:, j], [.025, .975]).tolist()}
                 for j, name in enumerate(names) if j >= len(controls)}
    return {'rows': len(y), 'composition_clusters': ng,
            'metrics': {k: metrics(y, np.asarray(p), 'band_gap') for k, p in predictions.items()},
            'primary_comparisons': result, 'secondary_comparisons_descriptive': secondary,
            'primary_success': bool(all(v['familywise_one_sided_lower_bound'] > 0 and v['holm_adjusted_p'] < .05 for v in result.values())),
            'bootstrap_draws': draws, 'randomization_draws': randomizations,
            'uncertainty_scope': 'Composition-cluster bootstrap of row-weighted MAE; conditional on frozen models and predictions.',
            'randomization_assumption': 'Paired predictions are exchangeable within independent composition clusters under the null.'}
