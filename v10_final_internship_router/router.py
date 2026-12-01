"""Fit on validation, choose hyperparameters on guard, then freeze."""
import numpy as np
from sklearn.linear_model import Ridge

from v9_pure_equal_router.common import EXPERTS, TARGETS
from .heads import OTHER_HEADS, VOLUME_HEADS

REGIMES = ('seen', 'unseen', 'seen_stress', 'unseen_stress', 'unknown', 'unknown_stress')


def loss(y, p, target):
    delta = np.asarray(y) - p
    return delta ** 2 if target == 'is_gap_direct' else np.abs(delta)


def balanced_risk(errors, base_errors, regime):
    global_risk = errors.mean() / max(base_errors.mean(), 1e-8)
    pieces = []
    for code in np.unique(regime):
        mask = regime == code
        # Empirical-Bayes shrinkage of small development strata; all rows
        # still contribute to the global term. No evaluation-cohort names.
        support = mask.sum()
        if support:
            prior = 16 * max(base_errors.mean(), 1e-8)
            pieces.append((errors[mask].sum() + prior * global_risk) /
                          (base_errors[mask].sum() + prior))
    return float(.5 * global_risk + .5 * np.mean(pieces))


def headed(block, target, choices):
    p = block[target + '_raw'].copy()
    for arm, col in enumerate(choices):
        p[:, arm + 1] = block[target + '_heads'][:, arm, col]
    return p


def features(block, target, p, floor):
    conf = block[target + '_confidence'][:, 1:5, :].copy()
    conf[:, :, 2] = np.log1p(conf[:, :, 2])
    scale = np.maximum(np.abs(p[:, :1]), floor)
    relative = np.clip((p - p[:, :1]) / scale, -20., 20.)
    return np.column_stack((block['features'], np.eye(len(REGIMES))[block['regimes']],
                            conf.reshape(len(p), -1), block[target + '_support'], relative,
                            relative.std(axis=1), np.ptp(relative, axis=1),
                            np.log1p(np.abs(p[:, 0]))))


def risk_prediction(model, block, target, p, ridge_weight):
    raw = features(block, target, p, model['floor'])
    x = np.clip((raw - model['mean']) / model['std'], -5., 5.)
    regime_prior = model['prior'][block['regimes']]
    # Local regression is shrunk towards a TRAIN-overlap/complexity regime
    # prior. Each score uses this crystal's confidence and disagreement.
    local = x @ model['coef'] + model['intercept']
    return ridge_weight * local + (1 - ridge_weight) * regime_prior


def mixture(risk, p, top_k, temperature):
    order = np.argsort(risk, axis=1, kind='stable')[:, :top_k]
    chosen = np.take_along_axis(risk, order, axis=1)
    w = np.exp(np.clip(-(chosen - chosen[:, :1]) / temperature, -60., 0.))
    w /= w.sum(axis=1, keepdims=True)
    full = np.zeros_like(p)
    np.put_along_axis(full, order, w, axis=1)
    return np.sum(full * p, axis=1), full, order[:, 0]


def fit_target(val, guard, yv, yg, target):
    names = VOLUME_HEADS if target == 'volume' else OTHER_HEADS
    base_v = loss(yv, val[target + '_raw'][:, 0], target)
    choices = []
    for arm in range(4):
        candidates = val[target + '_heads'][:, arm, :]
        risks = [balanced_risk(loss(yv, c, target), base_v, val['regimes']) for c in candidates.T]
        choices.append(int(np.argmin(risks)))
    pv, pg = headed(val, target, choices), headed(guard, target, choices)
    errors = loss(yv[:, None], pv, target)
    fixed = int(errors.mean(axis=0).argmin())
    floor = 1. if target == 'is_gap_direct' else max(.05, float(np.median(np.abs(pv[:, 0])) * .25))
    relative = errors / np.maximum(np.abs(pv[:, :1]), floor)
    relative -= relative.mean(axis=1, keepdims=True)
    relative = np.clip(relative, *np.quantile(relative, [.02, .98], axis=0))
    raw = features(val, target, pv, floor)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-8] = 1.
    x = np.clip((raw - mean) / std, -5., 5.)
    _, indices, counts = np.unique(val['groups'], return_inverse=True, return_counts=True)
    sample_weight = 1 / np.sqrt(counts[indices])
    sample_weight /= sample_weight.mean()
    global_prior = np.average(relative, axis=0, weights=sample_weight)
    prior = []
    for code in range(len(REGIMES)):
        keep = val['regimes'] == code
        w = sample_weight[keep]
        prior.append((w @ relative[keep] + 32 * global_prior) / (w.sum() + 32))
    common = {'floor': floor, 'mean': mean, 'std': std, 'prior': np.array(prior)}
    base_g = loss(yg, pg[:, 0], target)
    best = None
    for alpha in (8., 64.):
        regression = Ridge(alpha=alpha).fit(x, relative, sample_weight=sample_weight)
        model = {**common, 'coef': regression.coef_.T, 'intercept': regression.intercept_}
        for rw in (.5, 1.):
            risk = risk_prediction(model, guard, target, pg, rw)
            for k in (1, 2, 3):
                for temp in ((.05,) if k == 1 else (.02, .08, .25)):
                    p, _, _ = mixture(risk, pg, k, temp)
                    error = loss(yg, p, target)
                    objective = (balanced_risk(error, base_g, guard['regimes']), float(error.mean()))
                    if best is None or objective < best[0]:
                        best = (objective, model, alpha, rw, k, temp)
    (guard_risk, guard_loss), model, alpha, rw, k, temp = best
    return {**{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in model.items()},
            'head_columns': choices, 'heads': dict(zip(EXPERTS[1:5], (names[c] for c in choices))),
            'fixed_index': fixed, 'best_fixed': EXPERTS[fixed], 'alpha': alpha, 'ridge_weight': rw,
            'top_k': k, 'temperature': temp, 'guard_balanced_risk': guard_risk,
            'guard_primary_loss': guard_loss, 'validation_rows': len(yv), 'guard_rows': len(yg),
            'validation_regimes': counts_by_regime(val), 'guard_regimes': counts_by_regime(guard)}


def counts_by_regime(block):
    return {r: int(np.count_nonzero(block['regimes'] == i)) for i, r in enumerate(REGIMES)}


def predict(policy, block, target):
    model = {**policy, **{k: np.asarray(policy[k]) for k in ('mean', 'std', 'prior', 'coef', 'intercept')}}
    p = headed(block, target, policy['head_columns'])
    if target == 'is_gap_direct':
        if np.any(p < -1e-12) or np.any(p > 1 + 1e-12):
            raise ValueError('Expert returned a value outside the probability range.')
        p = np.clip(p, 0., 1.)
    risk = risk_prediction(model, block, target, p, policy['ridge_weight'])
    routed, weights, routes = mixture(risk, p, policy['top_k'], policy['temperature'])
    if target == 'is_gap_direct':
        routed = np.clip(routed, 0., 1.)  # convex combination; remove float roundoff
    if not all(np.isfinite(x).all() for x in (p, routed, weights)):
        raise ValueError('Nonfinite V10 expert or gate output.')
    return p, routed, weights, routes
