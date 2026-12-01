"""Smooth pairwise ranking loss for static and query-dependent expert weights."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.preprocessing import StandardScaler

from expert_selection import policy

PAIR_BUDGET = 8192
TEMPERATURE = .1
STATIC_REGULARIZATION = .001
DYNAMIC_REGULARIZATION = .1
MAX_ITERATIONS = 200
SEED = 261126


def training_pairs(block, budget=PAIR_BUDGET):
    """Balance sources; never draw an across-source positive/negative pair."""
    if not np.isin(block['y'], [0, 1]).all(): raise ValueError('Expected binary targets.')
    rng = np.random.default_rng(SEED)
    pairs = []
    for source in np.unique(block['domain']):
        positive = np.flatnonzero((block['domain'] == source) & (block['y'] == 1))
        negative = np.flatnonzero((block['domain'] == source) & (block['y'] == 0))
        if not len(positive) or not len(negative): raise ValueError('Each source needs both classes.')
        a = rng.choice(positive, budget); b = rng.choice(negative, budget)
        keep = block['groups'][a] != block['groups'][b]
        if not keep.any(): raise ValueError('No between-composition ranking pairs.')
        pairs.append((a[keep], b[keep]))
    return (np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs]),
            np.concatenate([np.full(len(a), 1/(len(pairs)*len(a))) for a, _ in pairs]))


def objective(parameters, design, predictions, pairs, anchor, penalty, temperature=TEMPERATURE):
    coefficients = parameters.reshape(design.shape[1], predictions.shape[1])
    weights = softmax(design@coefficients, axis=1)
    score = (weights*predictions).sum(axis=1)
    positive, negative, pair_weights = pairs
    margin = (score[positive]-score[negative])/temperature
    residual = coefficients-anchor
    value = np.dot(pair_weights, np.logaddexp(0., -margin)) + .5*penalty*np.square(residual).sum()
    derivative = -pair_weights*expit(-margin)/temperature
    score_gradient = np.bincount(positive, weights=derivative, minlength=len(score))
    score_gradient -= np.bincount(negative, weights=derivative, minlength=len(score))
    gate_gradient = score_gradient[:, None]*weights*(predictions-score[:, None])
    gradient = design.T@gate_gradient+penalty*residual
    return float(value), gradient.ravel()


@dataclass
class RankGate:
    scaler: object
    coefficients: np.ndarray
    receipt: dict

    def weights(self, inputs):
        policy.validate_inputs(inputs)
        n = len(inputs['p'])
        if self.scaler is None:
            design = np.ones((n, 1))
        else:
            features, _ = policy.features(inputs)
            design = np.column_stack((np.ones(n), np.clip(self.scaler.transform(features), -5, 5)))
        return softmax(design@self.coefficients, axis=1)

    def predict(self, inputs):
        return (self.weights(inputs)*inputs['p']).sum(axis=1)


def fit(block, dynamic=False, static=None):
    inputs = policy.inputs(block); policy.validate_inputs(inputs)
    if np.any((inputs['p'] < 0) | (inputs['p'] > 1)): raise ValueError('Expert probabilities outside [0, 1].')
    scaler = None
    if dynamic:
        if static is None or static.scaler is not None: raise ValueError('Dynamic gate needs its matched static model.')
        x, _ = policy.features(inputs)
        scaler = StandardScaler().fit(x)
        design = np.column_stack((np.ones(len(x)), np.clip(scaler.transform(x), -5, 5)))
        anchor = np.zeros((design.shape[1], 6)); anchor[0] = static.coefficients[0]
        penalty = DYNAMIC_REGULARIZATION
    else:
        design = np.ones((len(block['y']), 1)); anchor = np.zeros((1, 6))
        penalty = STATIC_REGULARIZATION
    pairs = training_pairs(block)
    result = minimize(objective, anchor.ravel(), args=(design, inputs['p'], pairs, anchor, penalty),
                      method='L-BFGS-B', jac=True, options={'maxiter': MAX_ITERATIONS, 'ftol': 1e-10, 'gtol': 1e-6})
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun): raise ValueError('Nonfinite ranking optimization.')
    if not result.success and np.max(abs(result.jac)) > 1e-4:
        raise ValueError('Ranking optimizer did not converge; no incomplete model accepted.')
    return RankGate(scaler, result.x.reshape(anchor.shape),
                    {'converged': bool(result.success), 'iterations': int(result.nit), 'loss': float(result.fun),
                     'maximum_gradient': float(np.max(abs(result.jac))), 'training_pairs': len(pairs[0])})


@dataclass
class Calibration:
    slope: float
    intercept: float

    def predict(self, score):
        return expit(self.slope*np.asarray(score)+self.intercept)


def fit_calibration(y, score):
    """Monotone Platt mapping from inner OOF scores; never reverse a ranking."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    if np.unique(y).size != 2 or not np.isfinite(score).all(): raise ValueError('Invalid calibration population.')
    def loss(parameters):
        slope, intercept = parameters
        z = slope*score+intercept; residual = expit(z)-y
        return (float(np.mean(np.logaddexp(0., z)-y*z)+.0005*slope*slope),
                np.array([np.mean(residual*score)+.001*slope, residual.mean()]))
    prior = np.clip(y.mean(), 1e-6, 1-1e-6)
    result = minimize(loss, np.array([1., np.log(prior/(1-prior))]), method='L-BFGS-B', jac=True,
                      bounds=[(0., None), (None, None)], options={'maxiter': 200, 'gtol': 1e-8})
    if not result.success or not np.isfinite(result.x).all(): raise ValueError('Score calibration did not converge.')
    return Calibration(*map(float, result.x))
