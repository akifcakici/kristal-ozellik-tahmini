"""Selectors trained only on development rows; inference accepts no labels."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from aflow_router_mixture_study import fit_weights

EXPERTS = ('llmprop', 'vector', 'hybrid', 'graph', 'hyde', 'structured')
BASELINES = ('best_single', 'learned_static')
DYNAMIC = ('linear_hard', 'linear_soft', 'tree_hard', 'tree_soft')
INFERENCE_KEYS = frozenset(('p', 'f', 'conf', 'support', 'regimes'))
SEED = 231126


def loss(y, p, target):
    return (y-p)**2 if target == 'is_gap_direct' else np.abs(y-p)


def utility(y, p, target):
    if target == 'is_gap_direct':
        if np.unique(y).size != 2:
            raise ValueError('ROC-AUC selection requires both classes.')
        return float(roc_auc_score(y, p))
    return -float(np.mean(np.abs(y-p)))


def inputs(b):
    """Explicit boundary: labels, IDs, source and external composition stay out."""
    return {k: b[k] for k in INFERENCE_KEYS}


def validate_inputs(b):
    if set(b) != INFERENCE_KEYS:
        raise ValueError('Inference accepts only the declared label-free features.')
    n = len(b['p'])
    if b['p'].shape != (n, 6) or b['conf'].shape != (n, 4, 5):
        raise ValueError('Unexpected expert matrix/confidence shape.')
    if b['support'].shape != (n, 4, 2) or b['f'].shape != (n, 5):
        raise ValueError('Unexpected support or text-derived feature shape.')
    if b['regimes'].shape != (n,) or not np.isin(b['regimes'], np.arange(6)).all():
        raise ValueError('Unexpected text-derived regime.')
    if any(not np.isfinite(v).all() for v in b.values()):
        raise ValueError('Nonfinite inference feature.')


def features(b):
    validate_inputs(b)
    p = b['p']
    normal = .08 + np.median(np.abs(p), axis=1)
    relative = np.clip((p-np.median(p, axis=1)[:, None])/normal[:, None], -10, 10)
    c = b['conf']
    # TRAIN-neighbor evidence is retained in each channel's native units.
    evidence = np.column_stack((c[:, :, 0], c[:, :, 1],
                                np.log1p(np.maximum(c[:, :, 2], 0)),
                                np.log1p(np.maximum(c[:, :, 3:], 0)).reshape(len(p), -1),
                                b['support'].reshape(len(p), -1)))
    x = np.column_stack((b['f'], np.eye(6)[b['regimes'].astype(int)],
                         evidence, np.sign(p)*np.log1p(abs(p)), relative, abs(relative)))
    return x, normal


def training_weights(b):
    w = np.zeros(len(b['y']))
    sources = np.unique(b['domain'])
    for source in sources:
        mask = b['domain'] == source
        _, inv, count = np.unique(b['groups'][mask], return_inverse=True, return_counts=True)
        a = 1/np.sqrt(count[inv])
        w[mask] = a/(a.sum()*len(sources))
    return w


@dataclass
class RiskSelector:
    target: str
    best: int
    static: np.ndarray
    scaler: StandardScaler
    linear: Ridge
    trees: ExtraTreesRegressor
    risk_scale: float

    def predict(self, b):
        x, _ = features(b)
        p = b['p']
        x = np.clip(self.scaler.transform(x), -8, 8)
        output = {'best_single': p[:, self.best], 'learned_static': p@self.static}
        weights = {}
        for name, model in (('linear', self.linear), ('tree', self.trees)):
            risk = np.maximum(model.predict(x), 0)
            winner = np.argmin(risk, axis=1)
            hard = np.eye(6)[winner]
            # A fixed, registered temperature avoids optimizing on held-out labels.
            soft = softmax(-risk/max(.15*self.risk_scale, 1e-6), axis=1)
            for kind, w in (('hard', hard), ('soft', soft)):
                key = name+'_'+kind
                output[key] = np.sum(w*p, axis=1)
                weights[key] = w
        if any(not np.isfinite(v).all() for v in output.values()):
            raise ValueError('Nonfinite selector output.')
        return output, weights


def train(b, target):
    x, normal = features(inputs(b))
    y, p = b['y'], b['p']
    w = training_weights(b)
    if target == 'is_gap_direct':
        if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
            raise ValueError('Invalid or single-class training labels.')
        if np.any((p < 0) | (p > 1)):
            raise ValueError('Invalid expert probabilities.')
    best = max(range(6), key=lambda i: (utility(y, p[:, i], target), -i))
    scale = max(float(np.median(abs(y))), .08) if target != 'is_gap_direct' else 1.
    static = fit_weights(p/scale, np.ones((len(y), 1)), y/scale, w, target)[0]
    scaler = StandardScaler().fit(x)
    xx = np.clip(scaler.transform(x), -8, 8)
    risk = loss(y[:, None], p, target)/normal[:, None]
    # TRAIN-only winsorization limits the effect of extreme residuals.
    risk = np.minimum(risk, np.quantile(risk, .99, axis=0))
    linear = Ridge(alpha=100.).fit(xx, risk, sample_weight=w*len(w))
    trees = ExtraTreesRegressor(n_estimators=80, max_depth=6, min_samples_leaf=30,
                                max_features=.8, random_state=SEED, n_jobs=1)
    trees.fit(xx, risk, sample_weight=w*len(w))
    return RiskSelector(target, best, static, scaler, linear, trees,
                        max(float(np.median(risk)), 1e-6))


def take(b, idx):
    return {k: v[idx] for k, v in b.items()}


def choose(b, target, folds=3):
    """Choose the pipeline inside the outer training set, with grouped OOF outputs."""
    predictions = {k: np.full(len(b['y']), np.nan) for k in (*BASELINES, *DYNAMIC)}
    receipts = []
    for fit, valid in GroupKFold(folds).split(b['y'], groups=b['groups']):
        if set(b['groups'][fit]) & set(b['groups'][valid]):
            raise ValueError('Inner composition leakage.')
        q = train(take(b, fit), target)
        pred, _ = q.predict(inputs(take(b, valid)))
        for k in predictions:
            predictions[k][valid] = pred[k]
        receipts.append({'fit_rows': len(fit), 'validation_rows': len(valid),
                         'composition_overlap': 0})
    if any(not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError('Incomplete inner forecasts.')
    scores = {k: utility(b['y'], p, target) for k, p in predictions.items()}
    fallback = max(BASELINES, key=lambda k: (scores[k], -BASELINES.index(k)))
    nominated = max(DYNAMIC, key=lambda k: (scores[k], -DYNAMIC.index(k)))
    # Both comparators must be bettered on the inner primary metric.
    enable = scores[nominated] > max(scores[k] for k in BASELINES)+1e-10
    selected = nominated if enable else fallback
    return selected, {'selected': selected, 'nominated_dynamic': nominated,
                      'dynamic_enabled': bool(enable), 'inner_primary_utility': scores,
                      'inner_folds': receipts, 'selection_uses_outer_labels': False}
