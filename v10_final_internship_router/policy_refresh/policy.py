import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from v9_pure_equal_router.common import EXPERTS
from ..router import features as cached_features, loss, balanced_risk, mixture

def features(block, target, p, floor):
    x = cached_features(block, target, p, floor)
    if target == 'volume':
        # Remove Structured's relative prediction and its effect on consensus.
        relative = np.clip((p[:, :5] - p[:, :1]) / np.maximum(abs(p[:, :1]), floor), -20, 20)
        x[:, -4] = 0.
        x[:, -3] = relative.std(axis=1)
        x[:, -2] = np.ptp(relative, axis=1)
    return x

def candidates(b, t):
    h = b[t + '_heads']
    if t == 'band_gap':
        return h[:, :, :2], ('raw_rag', 'matched_neighbor')
    if t != 'volume':
        return h, ('raw_rag', 'matched_neighbor', 'half_matched', 'three_quarters_matched')
    base = b[t + '_raw'][:, :1]
    ratio = h[:, :, 3]
    sim = b[t + '_confidence'][:, 1:5, 0]
    overlap = b[t + '_support'][:, ::2]
    ess = b[t + '_support'][:, 1::2]
    # Cached similarity/overlap describe the original retrieval neighbors,
    # not the calibration subset. ESS measures calibration support.
    strength = np.maximum(np.clip((sim - .45) / .40, 0, 1), overlap**2)
    strength *= np.clip(ess * 3, 0, 1)
    delta = ratio - base
    return np.stack([base + delta * strength, base + delta * strength**2,
                     base + delta * np.sqrt(strength)], axis=2), ('damped_ratio', 'strong_damping', 'light_damping')

def errors(y, p, t):
    e = loss(y[:, None], p, t)
    if t == 'is_gap_direct':
        pos, neg = y == 1, y == 0
        if pos.any() and neg.any():
            delta = p[pos, None, :] - p[None, neg, :]
            rank = (delta < 0) + .5 * (delta == 0)
            e[pos] += .25 * rank.mean(axis=1)
            e[neg] += .25 * rank.mean(axis=0)
    return e

def choose(b, y, t, ix):
    h, _ = candidates(b, t)
    base = loss(y[ix], b[t + '_raw'][ix, 0], t)
    return [int(np.argmin([balanced_risk(errors(y[ix], v[:, None], t)[:, 0], base, b['regimes'][ix])
                           for v in h[ix, arm, :].T])) for arm in range(4)]

def matrix(b, t, cols):
    h, _ = candidates(b, t)
    p = b[t + '_raw'].copy()
    for i, c in enumerate(cols):
        p[:, i+1] = h[:, i, c]
    return p

def fit_target(val, guard, yv, yg, t):
    eligible = list(range(5 if t == 'volume' else 6))
    cols = choose(val, yv, t, np.arange(len(yv)))
    pv, pg = matrix(val, t, cols), matrix(guard, t, cols)
    fixed = eligible[int(errors(yv, pv[:, eligible], t).mean(axis=0).argmin())]
    floor = 1. if t == 'is_gap_direct' else max(.05, float(np.median(abs(pv[:, 0])) * .25))
    folds = list(GroupKFold(5).split(pv, yv, val['groups']))
    po = pv.copy()
    fold_data = []
    for tr, te in folds:
        pf = matrix(val, t, choose(val, yv, t, tr))
        po[te] = pf[te]
        xf = features(val, t, pf, floor)
        rf = errors(yv[tr], pf[tr][:, eligible], t) / np.maximum(abs(pf[tr, :1]), floor)
        rf -= rf.mean(axis=1, keepdims=True)
        fold_data.append((te, xf[tr], xf[te], rf))
    x, xg = features(val, t, po, floor), features(guard, t, pg, floor)
    scale = np.maximum(abs(po[:, :1]), floor)
    risk = errors(yv, po[:, eligible], t) / scale
    risk -= risk.mean(axis=1, keepdims=True)
    best = None
    def train(x_fit, y_fit, alpha):
        mean, std = x_fit.mean(axis=0), x_fit.std(axis=0)
        std[std < 1e-8] = 1.
        model = Ridge(alpha=alpha).fit(np.clip((x_fit-mean)/std,-5,5), y_fit)
        return mean, std, model.coef_.T, model.intercept_
    for alpha in (8., 64., 256.):
        oof = np.empty_like(risk)
        for te, xtr, xte, rtr in fold_data:
            oof[te] = estimate(xte, train(xtr, rtr, alpha))
        m = train(x, risk, alpha)
        g = estimate(xg, m)
        for k, temp in ((1,.05),(2,.02),(2,.1),(3,.05),(3,.2)):
            a = mixture(oof, po[:, eligible], k, temp)[0]
            b = mixture(g, pg[:, eligible], k, temp)[0]
            criterion = .5 * objective(val, yv, a, po[:,0], t) + .5 * objective(guard, yg, b, pg[:,0], t)
            if best is None or criterion < best[0]:
                best = (criterion, m, k, temp)
    _, m, k, temp = best
    return {'model': [v.tolist() for v in m], 'floor': floor, 'eligible': eligible, 'head_columns': cols,
            'heads': dict(zip(EXPERTS[1:5], [candidates(val,t)[1][c] for c in cols])),
            'fixed_index': fixed, 'best_fixed': EXPERTS[fixed], 'top_k': k, 'temperature': temp}

def objective(block, y, p, base, t):
    return balanced_risk(errors(y,p[:,None],t)[:,0], errors(y,base[:,None],t)[:,0], block['regimes'])

def estimate(x, model):
    mean, std, coef, bias = model
    return np.clip((x-mean)/std,-5,5) @ coef + bias

def predict(policy, block, t):
    p = matrix(block, t, policy['head_columns'])
    ix = np.asarray(policy['eligible'])
    r = estimate(features(block,t,p,policy['floor']), list(map(np.asarray, policy['model'])))
    pred, w, top = mixture(r,p[:,ix],policy['top_k'],policy['temperature'])
    weights = np.zeros_like(p)
    weights[:,ix] = w
    if t == 'is_gap_direct':
        pred = np.clip(pred,0,1)
    return p, pred, weights, ix[top]
