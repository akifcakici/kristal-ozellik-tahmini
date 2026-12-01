"""Local loss improvements, clustered evidence, input support and source guard."""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from expert_selection import policy as shared
from aflow_router_mixture_study import fit_weights

BASELINES = ('best_single', 'row_static', 'source_static')
NEIGHBORS = (32, 96)
MOVES = (.5, 1.)
LOWER_BOUND_MULTIPLIER = 1.96
MIN_COMPOSITIONS = 12
MIN_EFFECTIVE_COMPOSITIONS = 12.
SUPPORT_QUANTILE = .95
MIN_CHANGED_ROWS = 20
SOURCE_RELATIVE_TOLERANCE = .01
SOURCE_AUC_TOLERANCE = .005


def candidate_name(base, k, move):
    return f'{base}_local_{k}_move_{move:g}'


CANDIDATES = tuple(candidate_name(b, k, m) for b in BASELINES for k in NEIGHBORS for m in MOVES)


def baseline_weights(b, target):
    p, y = b['p'], b['y']
    if target == 'is_gap_direct' and (np.unique(y).size != 2 or not np.isin(y, [0, 1]).all()):
        raise ValueError('Both binary classes are required for training.')
    best = max(range(6), key=lambda i: (shared.utility(y, p[:, i], target), -i))
    scale = max(float(np.median(abs(y))), .08) if target != 'is_gap_direct' else 1.
    row = fit_weights(p/scale, np.ones((len(y), 1)), y/scale,
                      np.full(len(y), 1/len(y)), target)[0]
    source = fit_weights(p/scale, np.ones((len(y), 1)), y/scale,
                         shared.training_weights(b), target)[0]
    return {'best_single': np.eye(6)[best], 'row_static': row, 'source_static': source}


def cluster_evidence(benefit, weight, groups):
    """Cluster sandwich SE and group ESS; repeated compositions are not independent."""
    _, inv = np.unique(groups, return_inverse=True)
    g = int(inv.max())+1
    group_weight = np.bincount(inv, weights=weight)
    mean = weight@benefit
    centered = benefit-mean
    totals = np.column_stack([np.bincount(inv, weights=weight*centered[:, j], minlength=g)
                              for j in range(benefit.shape[1])])
    se = np.sqrt(np.sum(totals*totals, axis=0)*g/max(g-1, 1))
    ess = float(1/np.sum(group_weight*group_weight))
    return mean, se, g, ess


@dataclass
class LocalCompetence:
    target: str
    weights: dict
    scaler: StandardScaler
    neighbors: NearestNeighbors
    groups: np.ndarray
    benefit: dict
    support_limit: float

    def predict(self, b):
        x, _ = shared.features(b)
        if self.target == 'is_gap_direct' and np.any((b['p'] < 0) | (b['p'] > 1)):
            raise ValueError('Invalid query probabilities.')
        x = np.clip(self.scaler.transform(x), -8, 8)
        maximum = min(max(NEIGHBORS), len(self.groups))
        distance, neighbor = self.neighbors.kneighbors(x, n_neighbors=maximum)
        supported = distance[:, 0] <= self.support_limit
        p = b['p']
        output = {name: p@w for name, w in self.weights.items()}
        records = {}
        for k in NEIGHBORS:
            kk = min(k, maximum)
            ix = neighbor[:, :kk]
            d = distance[:, :kk]
            w = np.exp(-.5*(d/np.maximum(d[:, -1:], 1e-8))**2)
            w /= w.sum(axis=1, keepdims=True)
            for base in BASELINES:
                for move in MOVES:
                    lower = np.zeros((len(p), 6))
                    group_count = np.zeros(len(p), int)
                    ess = np.zeros(len(p))
                    for i in range(len(p)):
                        mean, se, ng, ne = cluster_evidence(self.benefit[base, move][ix[i]], w[i], self.groups[ix[i]])
                        lower[i] = mean-LOWER_BOUND_MULTIPLIER*se
                        group_count[i], ess[i] = ng, ne
                    winner = np.argmax(lower, axis=1)
                    score = lower[np.arange(len(p)), winner]
                    use = supported & (group_count >= MIN_COMPOSITIONS) & (ess >= MIN_EFFECTIVE_COMPOSITIONS) & (score > 1e-10)
                    mixed = output[base]+move*(p[np.arange(len(p)), winner]-output[base])
                    use &= abs(mixed-output[base]) > 1e-10
                    name = candidate_name(base, k, move)
                    output[name] = np.where(use, mixed, output[base])
                    weights = np.tile(self.weights[base], (len(p), 1))
                    weights[use] *= 1-move
                    weights[np.flatnonzero(use), winner[use]] += move
                    records[name] = {'weights': weights, 'active': use, 'supported': supported,
                                     'local_effective_compositions': ess, 'local_composition_count': group_count,
                                     'estimated_improvement_lower_bound': score}
        if any(not np.isfinite(v).all() for v in output.values()):
            raise ValueError('Nonfinite local competence prediction.')
        return output, records


def train(b, target):
    x, normal = shared.features(shared.inputs(b))
    weights = baseline_weights(b, target)
    scaler = StandardScaler().fit(x)
    xx = np.clip(scaler.transform(x), -8, 8)
    nn = NearestNeighbors(algorithm='brute', metric='euclidean', n_jobs=1).fit(xx)
    # Input-only support calibration excludes all neighbors from the same composition.
    distance, neighbor = nn.kneighbors(xx, n_neighbors=min(128, len(xx)))
    outside = b['groups'][neighbor] != b['groups'][:, None]
    nearest = np.min(np.where(outside, distance, np.inf), axis=1)
    if not np.isfinite(nearest).all():
        raise ValueError('Insufficient different-composition support for distance calibration.')
    limit = float(np.quantile(nearest, SUPPORT_QUANTILE))
    benefit = {}
    p, y = b['p'], b['y']
    for base, w in weights.items():
        baseline = p@w
        baseline_loss = shared.loss(y, baseline, target)
        for move in MOVES:
            moved = baseline[:, None]+move*(p-baseline[:, None])
            gain = (baseline_loss[:, None]-shared.loss(y[:, None], moved, target))/normal[:, None]
            benefit[base, move] = gain
    return LocalCompetence(target, weights, scaler, nn, b['groups'].copy(), benefit, limit)


def source_splits(b):
    for source in sorted(set(b['domain'])):
        valid = np.flatnonzero(b['domain'] == source)
        fit = np.flatnonzero((b['domain'] != source) & ~np.isin(b['groups'], b['groups'][valid]))
        yield str(source), fit, valid


def choose(b, target):
    names = (*BASELINES, *CANDIDATES)
    prediction = {k: np.full(len(b['y']), np.nan) for k in names}
    changed = {k: 0 for k in CANDIDATES}
    receipts = []
    for fit, valid in GroupKFold(3).split(b['y'], groups=b['groups']):
        if set(b['groups'][fit]) & set(b['groups'][valid]):
            raise ValueError('Inner composition leakage.')
        model = train(shared.take(b, fit), target)
        pred, diagnostics = model.predict(shared.inputs(shared.take(b, valid)))
        for k in names:
            prediction[k][valid] = pred[k]
        for k in CANDIDATES:
            changed[k] += int(diagnostics[k]['active'].sum())
        receipts.append({'kind': 'group', 'fit_rows': len(fit), 'valid_rows': len(valid), 'composition_overlap': 0})
    if any(not np.isfinite(v).all() for v in prediction.values()):
        raise ValueError('Incomplete inner grouped predictions.')
    scores = {k: shared.utility(b['y'], p, target) for k, p in prediction.items()}
    fallback = max(BASELINES, key=lambda k: (scores[k], -BASELINES.index(k)))
    source_checks = []
    for source, fit, valid in source_splits(b):
        if len(set(b['domain'])) < 2:
            break
        if len(fit) < 60 or len(set(b['groups'][fit])) < 12:
            source_checks.append({'source': source, 'status': 'insufficient_support'})
            continue
        if target == 'is_gap_direct' and any(np.unique(b['y'][i]).size != 2 for i in (fit, valid)):
            source_checks.append({'source': source, 'status': 'insufficient_class_support'})
            continue
        model = train(shared.take(b, fit), target)
        pred, _ = model.predict(shared.inputs(shared.take(b, valid)))
        values = {k: shared.utility(b['y'][valid], p, target) for k, p in pred.items()}
        strongest = max(values[k] for k in BASELINES)
        tolerance = SOURCE_AUC_TOLERANCE if target == 'is_gap_direct' else SOURCE_RELATIVE_TOLERANCE*max(abs(strongest), 1e-8)
        source_checks.append({'source': source, 'status': 'scored', 'fit_rows': len(fit), 'valid_rows': len(valid),
                              'composition_overlap': 0, 'best_baseline_utility': strongest,
                              'allowed_utility_drop': tolerance, 'utilities': values})
    qualified = [c for c in source_checks if c['status'] == 'scored']
    have_source_evidence = len(qualified) >= 2 and len(qualified) == len(source_checks)
    eligible = []
    for k in CANDIDATES:
        if not have_source_evidence or changed[k] < MIN_CHANGED_ROWS or scores[k] <= scores[fallback]+1e-10:
            continue
        if all(c['utilities'][k] >= c['best_baseline_utility']-c['allowed_utility_drop'] for c in qualified):
            eligible.append(k)
    selected = max(eligible, key=lambda k: (scores[k], -CANDIDATES.index(k))) if eligible else fallback
    return selected, {'selected': selected, 'fallback': fallback, 'dynamic_enabled': bool(eligible),
                      'inner_primary_utility': scores, 'inner_active_rows': changed, 'inner_group_folds': receipts,
                      'source_checks': source_checks, 'sufficient_source_evidence': have_source_evidence,
                      'eligible_candidates': eligible, 'outer_labels_used': False,
                      'abstention_reason': None if eligible else 'No dynamic candidate passed grouped improvement and source guard.'}
