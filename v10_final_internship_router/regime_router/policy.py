import itertools
import numpy as np
from v9_pure_equal_router.common import EXPERTS
from ..router import balanced_risk, loss

def matrix(b, t, cols):
    a = b[t+'_raw'].copy()
    for i, c in enumerate(cols):
        a[:, i+1] = b[t+'_heads'][:,i,c]
    if t == 'is_gap_direct':
        a = np.clip(a,0,1)
    return a

def signals(b, t):
    sim = np.clip(b[t+'_confidence'][:,1:5,0],0,1)
    overlap = np.clip(b[t+'_support'][:,::2],0,1)
    return .55*sim+.45*overlap

def predict(q, b, t):
    p = matrix(b,t,q['cols'])
    s = signals(b,t)
    stress = np.isin(b['regimes'],[2,3,5])
    shifted = stress | (b[t+'_support'][:,::2].max(axis=1) < q['overlap_cut'])
    w = np.zeros_like(p)
    for j in range(len(p)):
        if t == 'volume':
            ev = b['calibration_evidence'][j]
            best = int(ev.argmax())
            w[j,best+1 if ev[best] > 0 and ev[best] >= q['cut'] else 0] = 1
            continue
        if t == 'band_gap':
            arms = np.array([3,2,4] if shifted[j] else [2,4,1])
            if not shifted[j] and s[j,arms-1].max() < q['cut']:
                w[j,0] = 1
                continue
            values = s[j,arms-1]
            order = np.argsort(-values,kind='stable')[:q['k']]
            arms, values = arms[order], values[order]
        else:
            arms = np.array([5,3,4] if shifted[j] else [4,2,1,3])
            values = np.array([s[j,a-1] if a != 5 else s[j,2] for a in arms])
        z = np.exp((values-values.max())/q['temp'])
        w[j,arms] = z/z.sum()
    pred = (p*w).sum(axis=1)
    return p, np.clip(pred,0,1) if t=='is_gap_direct' else pred, w, w.argmax(axis=1)

def fit_target(val, guard, yv, yg, t):
    choices = [3]*4 if t=='volume' else [
        min((0,1),key=lambda c: loss(yv,val[t+'_heads'][:,a,c],t).mean()) for a in range(4)]
    eligible = range(5 if t!='is_gap_direct' else 6)
    fixed = min(eligible,key=lambda a: loss(yv,matrix(val,t,choices)[:,a],t).mean())
    names = ['neighbor_log_ratio']*4 if t=='volume' else [('raw_rag','matched_neighbor')[c] for c in choices]
    common = {'cols':choices,'heads':dict(zip(EXPERTS[1:5],names)), 'fixed_index':fixed,
              'best_fixed':EXPERTS[fixed], 'top_k':None}
    if t=='volume':
        support = val['calibration_evidence'].max(axis=1)
        options = [(float(c),0.,1,.1) for c in np.quantile(support,[.25,.5,.7,.85,.95])]
        options.append((1.01,0.,1,.1))
    else:
        cut = np.quantile(signals(val,t).max(axis=1),[.05,.15,.3]) if t=='band_gap' else [0.]
        options = itertools.product(cut,[.5,.7,.85],(1,2,3) if t=='band_gap' else (3,),(.05,.15,.4))
    def risk(block,y,policy):
        p = predict(policy,block,t)[1]
        b = block[t+'_raw'][:,0]
        return balanced_risk(loss(y,p,t),loss(y,b,t),block['regimes'])
    policies = [{**common,'cut':float(c),'overlap_cut':o,'k':k,'temp':temp} for c,o,k,temp in options]
    return min(policies,key=lambda q:(risk(guard,yg,q),risk(val,yv,q)))
