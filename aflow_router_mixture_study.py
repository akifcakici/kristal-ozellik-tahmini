"""Separate development study: can query-dependent weights beat trained static weights?"""
from collections import Counter
from pathlib import Path

import numpy as np
from filelock import FileLock
from scipy import sparse
from scipy.optimize import linprog, minimize
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import aflow_rest_outcome as outcome
import aflow_rest_safe_router as archive
from safe_router_followup import aflow_inference as inference, run
from safe_router_followup.policy import auc, limits, loss, matrix
from v9_pure_equal_router.common import EXPERTS, ROOT, TARGETS, read, save, sha, verify

OUT = archive.OUT / 'contextual_mixture_development'
HISTORICAL_SHARE = .2
SHRINKAGES = (.01, .04, .12)
CONTRASTS = ('llmprop','best_fixed','equal_average','trained_static')
ALPHA = .05/(len(CONTRASTS)*len(TARGETS))


def take(block, indices):
    return {k:v[indices] for k,v in block.items() if isinstance(v,np.ndarray)
            and v.ndim and len(v)==len(block['ids']) and k!='__context__'}


def join(blocks):
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def score(y,p,target):
    return float(loss(y,p,target).mean())


def contextual_coordinates(block,target):
    f = block['features']
    if target=='volume':
        evidence = np.max(block['calibration_evidence'],axis=1)
    else:
        cosine = np.clip(block[target+'_confidence'][:,1:5,0],0,1)
        overlap = np.clip(block[target+'_support'][:,0::2],0,1)
        evidence = np.max(.5*(cosine+overlap),axis=1)
    return np.column_stack((f[:,0]>0, f[:,2]+.25*f[:,3], evidence))


def context_basis(x,cuts):
    lo,hi = cuts
    c = np.clip((x[:,1:]-lo)/np.maximum(hi-lo,1e-8),0,1)
    f = np.column_stack((x[:,0],c))
    return np.column_stack([np.prod(np.where(bits,f,1-f),axis=1)
        for bits in ((a,b,c) for a in (0,1) for b in (0,1) for c in (0,1))])


def fit_weights(p,h,y,w,target,prior=None,penalty=0.):
    n,k = p.shape
    g = h.shape[1]
    design = (h[:,:,None]*p[:,None,:]).reshape(n,g*k)
    simplex = np.repeat(np.eye(g),k,axis=1)
    if target=='is_gap_direct':
        prior = np.tile(np.full(k,1/k) if prior is None else prior,g)
        def f(z):
            e = design@z-y
            diff = z-prior
            return float(w@(e*e)+penalty*np.dot(diff,diff)/g), 2*(
                design.T@(w*e)+penalty*diff/g)
        sol = minimize(f,prior,jac=True,method='SLSQP',bounds=[(0,1)]*(g*k),
                       constraints={'type':'eq','fun':lambda z:simplex@z-1,
                                    'jac':lambda _:simplex},options={'ftol':1e-9,'maxiter':180})
    else:
        d = sparse.csr_matrix(design)
        eye = sparse.eye(n)
        neq = g*k if prior is not None else 0
        cons = sparse.bmat([[d,-eye,sparse.csr_matrix((n,neq))],
                           [-d,-eye,sparse.csr_matrix((n,neq))]],format='csr')
        rhs = np.r_[y,-y]
        obj = np.r_[np.zeros(g*k),w,np.full(neq,penalty/g)]
        if prior is not None:
            i = sparse.eye(neq)
            z = sparse.csr_matrix((neq,n))
            cons = sparse.vstack((cons,sparse.bmat([[i,z,-i],[-i,z,-i]],format='csr')))
            rhs = np.r_[rhs,np.tile(prior,g),-np.tile(prior,g)]
        sol = linprog(obj,A_ub=cons,b_ub=rhs,
                      A_eq=sparse.hstack((simplex,sparse.csr_matrix((g,n+neq)))),
                      b_eq=np.ones(g),bounds=(0,None),method='highs')
    if not sol.success:
        raise ValueError('Convex mixture fit failed: '+sol.message)
    z = np.maximum(sol.x[:g*k].reshape(g,k),0)
    if not np.allclose(z.sum(axis=1),1.,atol=1e-7):
        raise ValueError('Mixture coefficients are not a simplex.')
    return z/z.sum(axis=1)[:,None]


def fit(train, y, historical, yh, target, shrinkage):
    cols = [3]*4 if target=='volume' else [
        min((0,1),key=lambda j:score(y,train[target+'_heads'][:,i,j],target))
        for i in range(4)]
    pt,ph = matrix(train,target,cols),matrix(historical,target,cols)
    p = np.concatenate((pt,ph))
    labels = np.r_[y,yh]
    w = np.r_[np.full(len(y),(1-HISTORICAL_SHARE)/len(y)),
              np.full(len(yh),HISTORICAL_SHARE/len(yh))]
    scale = max(float(np.median(np.abs(y-np.median(y)))),1e-6) if target!='is_gap_direct' else 1.
    xt = contextual_coordinates(train,target)
    cuts = np.quantile(xt[:,1:],[.25,.75],axis=0)
    x = np.vstack((xt,contextual_coordinates(historical,target)))
    static = fit_weights(p/scale,np.ones((len(p),1)),labels/scale,w,target)[0]
    local = fit_weights(p/scale,context_basis(x,cuts),labels/scale,w,target,static,shrinkage)
    fixed = int(np.argmin(w@loss(labels[:,None],p,target)))
    return {'columns':cols,'cuts':cuts.tolist(),'static':static.tolist(),'local':local.tolist(),
            'fixed_expert':fixed,'shrinkage':shrinkage}


def predict(block,target,policy):
    p = matrix(block,target,policy['columns'])
    weight = context_basis(contextual_coordinates(block,target),np.asarray(policy['cuts']))@policy['local']
    return np.column_stack((p[:,0],p[:,policy['fixed_expert']],p.mean(axis=1),
                            p@policy['static'],np.sum(weight*p,axis=1))),weight


def safe_training(history,yh,excluded_groups):
    keep = ~np.isin(history['groups'],excluded_groups) & np.isfinite(yh)
    if keep.sum()<50:
        raise ValueError('Too few historical development rows after exclusions.')
    return take(history,keep),yh[keep]


def study(af,y,h,yh,target):
    n = len(y)
    folds = list(GroupKFold(5).split(y,groups=af['groups']))
    predictions = np.full((n,5),np.nan)
    weights = np.full((n,len(EXPERTS)),np.nan)
    fold_receipts = []
    for train,test in folds:
        valid_losses = {s:[] for s in SHRINKAGES}
        for inner_tr,inner_te in GroupKFold(3).split(y[train],groups=af['groups'][train]):
            tr,te = train[inner_tr],train[inner_te]
            # Outer AND inner held-out compositions are removed from both training sources.
            hh,yy = safe_training(h,yh,np.r_[af['groups'][test],af['groups'][te]])
            for s in SHRINKAGES:
                q = fit(take(af,tr),y[tr],hh,yy,target,s)
                pred,_ = predict(take(af,te),target,q)
                valid_losses[s].extend(loss(y[te],pred[:,-1],target))
        s = min(SHRINKAGES,key=lambda s:(np.mean(valid_losses[s]),-s))
        hh,yy = safe_training(h,yh,af['groups'][test])
        q = fit(take(af,train),y[train],hh,yy,target,s)
        predictions[test],weights[test] = predict(take(af,test),target,q)
        fold_receipts.append({'fit_aflow':len(train),'fit_historical':len(yy),
                              'test_aflow':len(test),'shrinkage':s})
    if not np.isfinite(predictions).all() or not np.isfinite(weights).all():
        raise ValueError('Missing out-of-fold estimate.')
    metrics = {k:score(y,p,target) for k,p in zip((*CONTRASTS,'router'),predictions.T)}
    comparison = {}
    for k,p in zip(CONTRASTS,predictions.T):
        delta = loss(y,p,target)-loss(y,predictions[:,-1],target)
        comparison[k] = {'advantage':float(delta.mean()),
                         'descriptive_group_bootstrap_interval':limits(delta,af['groups'],ALPHA)}
    eligible = (all(x['descriptive_group_bootstrap_interval'] is not None
                    and x['descriptive_group_bootstrap_interval'][0]>0 for x in comparison.values())
                and np.any(np.ptp(weights,axis=0)>.01))
    auc_scores = {k:auc(y,p) for k,p in zip((*CONTRASTS,'router'),predictions.T)} if target=='is_gap_direct' else None
    if auc_scores is not None:
        eligible = eligible and all(auc_scores['router']>=auc_scores[k] for k in CONTRASTS)
    return {'rows':n,'metric':'Brier' if auc_scores is not None else 'MAE','loss':metrics,
            'roc_auc':auc_scores,'folds':fold_receipts,'comparisons':comparison,
            'dominant_expert':{k:int(sum(np.argmax(weights,axis=1)==i)) for i,k in enumerate(EXPERTS)},
            'eligible_to_plan_new_confirmation':bool(eligible)}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (FileLock(str(archive.PRIOR/'study.lock'),timeout=0),
          FileLock(str(archive.OUT/'study.lock'),timeout=0), threadpool_limits(limits=4)):
        if any((archive.OUT/x).exists() for x in outcome.FINAL_MARKERS):
            raise ValueError('Cannot run this as development-only after the AFLOW final set was opened.')
        pins = {**inference.pins(), **{str(p):sha(p) for p in
                (Path(archive.__file__).resolve(),ROOT/'run_aflow_rest_safe_router.ps1')}}
        plan = archive.read_plan(pins)
        frozen = read(archive.OUT/'new_development_policy.json')
        verify(frozen['input_pins'])
        datasets,_,load,hpins = run.source_inputs()
        development_roles = ('validation','guard')
        files = [Path(__file__),Path(outcome.__file__),archive.OUT/'new_development_policy.json',
                 archive.OUT/'development_labels_opened.json']
        for role in development_roles:
            files.extend((Path(datasets[role]['labels']),run.BASE/'prepared'/f'{role}.npz',
                          archive.OUT/'inference'/f'{role}.npz'))
            files.extend(archive.OUT/'sealed_targets'/role/(x['packet']['material_id'].split(':')[1]+'.json')
                         for x in plan['cohorts'][role])
        registered = {'method':'Convex contextual mixture; equal information; AFLOW nested composition-group CV',
                      'historical_development_share':HISTORICAL_SHARE,'shrinkage_candidates':list(SHRINKAGES),
                      'primary_metrics':{'volume':'MAE','band_gap':'MAE','is_gap_direct':'Brier; AUC safety'},
                      'comparators':list(CONTRASTS),'class_requirement':'10 of each per AFLOW development role',
                      'scope':'AFLOW development only; no final labels, no automatic claim of confirmation.',
                      'pins':{**hpins,**{str(p.resolve()):sha(p) for p in files}}}
        receipt = OUT/'protocol.json'
        if receipt.exists() and read(receipt)!=registered:
            raise ValueError('Contextual development protocol changed; do not overwrite.')
        if not receipt.exists():
            save(receipt,registered)
        print('[mixture] Separate protocol recorded; read only development labels.',flush=True)
        dev = {role:outcome.sealed_development(role,plan,pins) for role in development_roles}
        hist = {role:load(role) for role in development_roles}
        af = join([take(dev[r][0],slice(None)) for r in development_roles])
        h = join([take(hist[r],slice(None)) for r in development_roles])
        y_history = {role:run.targets(datasets[role]['labels'],hist[role]['ids'],TARGETS)
                     for role in development_roles}
        results = {}
        for target in TARGETS:
            y = np.concatenate([dev[r][1][target] for r in development_roles])
            yh = np.concatenate([y_history[r][target] for r in development_roles])
            if target=='is_gap_direct':
                counts = {r:Counter(int(a) for a in dev[r][1][target] if np.isfinite(a))
                          for r in development_roles}
                if any(min(c[0],c[1])<10 for c in counts.values()):
                    results[target]={'status':'insufficient_aflow_direct_examples',
                                     'class_counts':{r:{'indirect':c[0],'direct':c[1]} for r,c in counts.items()},
                                     'eligible_to_plan_new_confirmation':False}
                    continue
            use = np.isfinite(y)
            results[target] = study(take(af,use),y[use],h,yh,target)
            print('[mixture]',target,results[target]['loss'],flush=True)
        if any((archive.OUT/x).exists() for x in outcome.FINAL_MARKERS):
            raise ValueError('Unexpected final artifacts appeared during development.')
        save(OUT/'development_evaluation.json',{'protocol_sha256':sha(receipt),
              'aflow_development_rows':len(af['ids']),'historical_development_rows':len(h['ids']),
              'final_targets_opened':False,'targets':results})


if __name__=='__main__':
    main()
