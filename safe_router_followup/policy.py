"""Validation proposes a rule; disjoint-composition guard can only accept or veto."""
import numpy as np
from sklearn.metrics import roc_auc_score

from v9_pure_equal_router.common import EXPERTS

MIN_ROWS = 15
MIN_GROUPS = 12
SEED = 270826


def loss(y, p, target):
    return (y-p)**2 if target == 'is_gap_direct' else np.abs(y-p)


def auc(y, p):
    return float(roc_auc_score(y,p)) if np.unique(y).size == 2 else None


def limits(delta, groups, alpha=.025):
    """Resample composition groups; retain row-weighted mean as estimand."""
    _, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv)
    if len(n) < 2:
        return None
    sums = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(16):
        draw = rng.integers(0,len(n),size=(128,len(n)))
        out.extend((sums[draw].sum(axis=1)/n[draw].sum(axis=1)).tolist())
    return np.quantile(out,[alpha,1-alpha]).tolist()


def matrix(block, target, cols):
    p = block[target+'_raw'].astype(float,copy=True)
    for a,col in enumerate(cols,1):
        p[:,a] = block[target+'_heads'][:,a-1,col]
    if p.shape != (len(block['ids']),len(EXPERTS)) or not np.isfinite(p).all():
        raise ValueError('Invalid expert matrix.')
    if target == 'is_gap_direct':
        if np.any((p < -1e-12) | (p > 1+1e-12)):
            raise ValueError('Expert probabilities outside [0,1].')
        p = np.clip(p,0,1)
    return p


def signals(block, target, p, arm):
    disagreement = np.abs(p[:,arm]-p[:,0])
    if arm == 5:
        return disagreement, np.ones(len(p))
    if target == 'volume':
        support = block['calibration_evidence'][:,arm-1]
    else:
        cosine = np.clip(block[target+'_confidence'][:,arm,0],0,1)
        overlap = np.clip(block[target+'_support'][:,2*(arm-1)],0,1)
        support = .5*(cosine+overlap)
    return disagreement,support


def apply(block,target,rule):
    p = matrix(block,target,rule['columns'])
    arm = rule['expert_index']
    if arm == 0:
        use = np.zeros(len(p),dtype=bool)
    elif rule['kind'] == 'always':
        use = np.ones(len(p),dtype=bool)
    else:
        d,s = signals(block,target,p,arm)
        use = (d > rule['disagreement_min']) & (s >= rule['support_min']) & (s > 0)
    return p,np.where(use,p[:,arm],p[:,0]),np.where(use,arm,0)


def paired_summary(y, base, pred, groups, target, alpha=.025):
    a,b = loss(y,base,target),loss(y,pred,target)
    d=a-b
    changed=abs(pred-base)>1e-10
    return {'rows':len(y), 'baseline_loss':float(a.mean()), 'candidate_loss':float(b.mean()),
            'mean_loss_reduction':float(d.mean()),'interval':limits(d,groups,alpha),
            'changed':int(changed.sum()),'changed_groups':int(np.unique(groups[changed]).size),
            'improved':int((changed & (d>1e-10)).sum()),
            'worsened':int((changed & (d< -1e-10)).sum()),
            'tied_changed':int((changed & (abs(d)<=1e-10)).sum()),
            'baseline_auc':auc(y,base) if target=='is_gap_direct' else None,
            'candidate_auc':auc(y,pred) if target=='is_gap_direct' else None}


def nominate(val,y,target):
    # Preserve the four existing ratio heads for volume. For electronic
    # targets choose raw or matched TRAIN-neighbor predictions on validation.
    if target=='volume':
        cols=[3]*4
    else:
        cols=[min((0,1),key=lambda j: loss(y,val[target+'_heads'][:,i,j],target).mean()) for i in range(4)]
    p=matrix(val,target,cols)
    base=loss(y,p[:,0],target)
    fixed=int(np.argmin(loss(y[:,None],p,target).mean(axis=0)))
    fallback={'columns':cols,'expert_index':0,'kind':'fallback','fixed_index':fixed}
    best=None
    for arm in range(1,len(EXPERTS)):
        d,s=signals(val,target,p,arm)
        qs=[0.,*map(float,np.quantile(d,[.5,.75,.9]))]
        if target=='volume':
            qs.append(80.)  # original disagreement threshold is a candidate, not forced
        for dc in sorted(set(qs)):
            for sc in sorted(set([0.,*map(float,np.quantile(s,[.5,.75]))])):
                rule={**fallback,'expert_index':arm,'kind':'gate','disagreement_min':dc,'support_min':sc}
                best=consider(val,y,target,p,base,rule,best)
        # The original direct/indirect policy permitted a target-wide expert.
        # In regression an always-on expert is a comparator, not a gate.
        if target=='is_gap_direct':
            rule={**fallback,'expert_index':arm,'kind':'always'}
            best=consider(val,y,target,p,base,rule,best)
    return best[1] if best else fallback


def consider(block,y,t,p,base,rule,best):
    _, pred, _=apply(block,t,rule)
    changed=abs(pred-p[:,0])>1e-10
    if changed.sum()<MIN_ROWS or np.unique(block['groups'][changed]).size<MIN_GROUPS:
        return best
    if rule['kind']=='gate' and changed.all():
        return best
    d=base-loss(y,pred,t)
    if d.mean()<=0 or np.count_nonzero(d[changed]<-1e-10)>changed.sum()/2:
        return best
    if rule['kind']=='gate' and np.mean(loss(y,p[:,rule['expert_index']],t))<=np.mean(loss(y,pred,t)):
        return best
    if t=='is_gap_direct':
        a,b=auc(y,p[:,0]),auc(y,pred)
        if a is None or b is None or b<a:
            return best
    # One nomination per target, with deterministic ties favoring lower coverage.
    score=(float(d.mean()),-int(changed.sum()))
    return (score,rule) if best is None or score>best[0] else best


def confirm(rule,guard,y,target):
    p,pred,_=apply(guard,target,rule)
    s=paired_summary(y,p[:,0],pred,guard['groups'],target,alpha=.05/3)
    reasons=[]
    if rule['expert_index']==0: reasons.append('no_validation_nomination')
    if s['changed']<MIN_ROWS or s['changed_groups']<MIN_GROUPS: reasons.append('insufficient_guard_coverage')
    if rule['kind']=='gate' and s['changed']==s['rows']: reasons.append('no_fallback_rows')
    if s['interval'] is None or s['interval'][0]<=0: reasons.append('guard_lower_bound_not_positive')
    if s['worsened']>s['changed']/2: reasons.append('too_many_harmed_interventions')
    if rule['kind']=='gate' and loss(y,pred,target).mean()>=loss(y,p[:,rule['expert_index']],target).mean():
        reasons.append('gate_not_better_than_its_always_on_expert')
    if target=='is_gap_direct' and (s['baseline_auc'] is None or s['candidate_auc']<s['baseline_auc']):
        reasons.append('auc_safety_veto')
    effective=rule if not reasons else {**rule,'expert_index':0,'kind':'fallback'}
    return {'nominated':rule,'effective':effective,'guard':s,'veto':reasons}
