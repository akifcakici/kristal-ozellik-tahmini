"""Offline calibration of channel confidence, using MP development only."""
from itertools import product
from pathlib import Path
import json

from filelock import FileLock
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from safe_router_followup import run
from v9_pure_equal_router.common import ROOT, EXPERTS, TARGETS, checked_npz, commit_npz, key, read, save, sha, verify
from .router import balanced_risk, loss
from .regime_router.policy import matrix

OUT = Path(__file__).resolve().parent/'channel_calibration/artifacts'
OLD = OUT.parents[1]/'volume_fix/artifacts'
AF = ROOT/'safe_router_followup/aflow_rest_study/llmprop_router_confirmation'


def strata(b):
    r = b['regimes']
    if not np.isin(r,np.arange(6)).all():
        raise ValueError('Unknown prepared regime code.')
    return np.where(np.isin(r,[2,3,5]),2,np.where(r==1,1,np.where(r==0,0,3)))


def evidence(b,t,p):
    c = b[t+'_confidence'][:,1:5]
    o = np.clip(b[t+'_support'][:,::2],0,1)
    native, cosine = c[:,:,1],c[:,:,0]
    spread = -np.log1p(c[:,:,2])
    if t=='volume':
        scale=np.maximum(abs(p[:,0,None]),1)
        spread=-np.log1p(c[:,:,2]/scale)
    # Structured has no donor search: agreement with other predictors is its
    # own feature, rather than a duplicate of Graph's confidence.
    consensus=np.median(p[:,1:5],axis=1)
    agree=-np.abs(p[:,5]-consensus)
    return native,cosine,o,spread,agree


def percentile(ref,values):
    ref,values=np.asarray(ref,float),np.asarray(values,float)
    if not len(ref) or not np.isfinite(ref).all() or not np.isfinite(values).all():
        raise ValueError('Invalid empirical confidence distribution.')
    if np.any(np.diff(ref)<0):
        raise ValueError('Empirical confidence reference is not sorted.')
    lo=np.searchsorted(ref,values,'left')
    hi=np.searchsorted(ref,values,'right')
    return (lo+hi+1)/(2*(len(ref)+1))


def refs(x):
    return np.sort(np.asarray(x),axis=0).tolist()


def transform(reference,x):
    s=np.asarray(reference)
    return np.column_stack([percentile(s[:,j],x[:,j]) for j in range(x.shape[1])])


def candidates(b,t,cols):
    p=matrix(b,t,cols)
    if t!='volume':
        return p
    base=p[:,0,None]
    direct=b[t+'_heads'][:,:,1]
    cap=.5*np.maximum(abs(base),1.)
    full=base+.25*np.clip(direct-base,-cap,cap)
    return np.column_stack((p[:,:5],full))


def fit_reference(v,y,t,cols):
    p=matrix(v,t,cols)
    native,cosine,o,spread,a=evidence(v,t,p)
    ev=v['calibration_evidence'] if t=='volume' else None
    pred=candidates(v,t,cols)
    err=loss(y[:,None],pred,t)
    scale=max(float(err[:,0].mean()),1e-8)
    _,ix,counts=np.unique(v['groups'],return_inverse=True,return_counts=True)
    w=1/np.sqrt(counts[ix])
    w=w/w.mean()
    # Express priors in common target loss units; 32 effective development
    # observations shrink small regimes toward the global loss profile.
    err=err/scale
    global_r=np.average(err,axis=0,weights=w)
    prior=[]
    counts_by=[]
    for j in range(4):
        m=strata(v)==j
        prior.append((w[m]@err[m]+32*global_r)/(w[m].sum()+32))
        counts_by.append(int(m.sum()))
    return {'columns':cols,'native':refs(native),'cosine':refs(cosine),'spread':refs(spread),
            'agreement':refs(a),'residual_evidence':None if ev is None else
                [np.sort(x[x>0]).tolist() for x in ev.T],
            'global_loss':global_r.tolist(),'regime_loss':np.asarray(prior).tolist(),
            'validation_regime_counts':counts_by}


def prepared(b,t,q):
    p=matrix(b,t,q['columns'])
    native,cosine,o,spread,a=evidence(b,t,p)
    cs=.55*transform(q['native'],native)+.15*transform(q['cosine'],cosine)+.30*o
    agreement=percentile(q['agreement'],a)
    sc=strata(b)
    prior=np.asarray(q['regime_loss'])[sc]
    if t=='volume':
        spread_pct=transform(q['spread'],spread)
        cs=.80*cs+.20*spread_pct
        ev=b['calibration_evidence']
        er=np.column_stack([percentile(s,x) if len(s) else np.zeros(len(x))
                            for s,x in zip(q['residual_evidence'],ev.T)])
        strength=np.column_stack((.60*cs+.40*er,cs))
        # No empirical percentile can create evidence when raw support is zero.
        support=np.column_stack((ev>0,(o>0)&(cosine>0)&(sc[:,None]!=0)))
        return p,candidates(b,t,q['columns']),strength,support,prior,sc
    return p,cs,agreement,prior,sc


def predict_prepared(z,t,options):
    if t=='volume':
        p,proposal,c,supported,prior,s=z
        cutoff,prior_w,shrink,margin=options
        u=c-prior_w*(prior[:,1:]-prior[:,[0]])
        valid=supported & (c>=cutoff) & (u>=margin)
        if cutoff>1:valid[:]=False
        u=np.where(valid,u,-np.inf)
        j=u.argmax(axis=1)
        rows=np.arange(len(p))
        active=np.isfinite(u[rows,j]) & (abs(proposal[rows,j+1]-p[:,0])>1e-10)
        arm=np.where(active,j%4+1,0)
        out=np.where(active,p[:,0]+shrink*(proposal[rows,j+1]-p[:,0]),p[:,0])
        w=np.eye(len(EXPERTS))[arm]
        return out,w,arm,np.where(active,np.where(j<4,1,2),0)
    p,cs,agr,prior,s=z
    prior_w,temp,k=options
    confidence=np.column_stack((np.full(len(p),.50),cs,.40+.20*agr))
    # The allowed arms follow the original electronic design; cohort names
    # and held-out scores never enter this branch.
    shifted=s!=0
    allowed=np.ones_like(p,dtype=bool)
    allowed[:,0]=False
    if t=='band_gap':
        allowed[:,5]=False
        allowed[:,3]=shifted
        allowed[:,1]=~shifted
    else:
        allowed[:,5]=shifted
        allowed[:,1]=~shifted
        allowed[:,2]=~shifted
    utility=np.where(allowed,confidence-prior_w*prior,-np.inf)
    order=np.argsort(-utility,axis=1,kind='stable')[:,:int(k)]
    best=np.take_along_axis(utility,order,axis=1)
    z=np.exp(np.clip((best-best[:,:1])/temp,-80,0))
    z[~np.isfinite(best)]=0
    w=np.zeros_like(p)
    np.put_along_axis(w,order,z/z.sum(axis=1,keepdims=True),axis=1)
    return (w*p).sum(axis=1),w,order[:,0],None


def fit(v,g,y,yg,t,cols):
    q=fit_reference(v,y,t,cols)
    x=prepared(g,t,q)
    baseline=loss(yg,x[0][:,0],t)
    if t=='volume':
        grid=list(product((.2,.35,.5,.65,.8),(.25,.75,1.5),(.5,1.),(.30,.50,.70)))
        grid.append((1.01,0.,1.,1.01))
    else:
        grid=list(product((.25,.75,1.5,3.),(.07,.16,.32),(1,2,3)))
    def objective(h):
        p,w,_,_=predict_prepared(x,t,h)
        r=balanced_risk(loss(yg,p,t),baseline,strata(g))
        if t=='is_gap_direct':
            a=roc_auc_score(yg,p)
            ra=roc_auc_score(yg,x[0][:,0])
            r+=.5*(ra-a)
        return r,float(loss(yg,p,t).mean())
    opt=min(grid,key=objective)
    q['options']=list(opt)
    pred,_,route,_=predict_prepared(x,t,opt)
    q['guard']={'loss':float(loss(yg,pred,t).mean()),'baseline':float(baseline.mean()),
                'primary_counts':dict(zip(EXPERTS,map(int,np.bincount(route,minlength=len(EXPERTS)))))}
    return q


def summary(y,b,old,p,w,route,mode,t,expert):
    m=np.isfinite(y)
    z=y[m]
    if not len(z):raise ValueError('No usable scored rows.')
    def metrics(x):
        e=z-x[m]
        if t=='is_gap_direct':
            return {'Brier':float(np.mean(e**2)),'AUC':float(roc_auc_score(z,x[m])) if np.unique(z).size==2 else None}
        return {'MAE':float(np.mean(abs(e))),'RMSE':float(np.sqrt(np.mean(e**2)))}
    return {'n':int(m.sum()),'metrics':{**{name:metrics(a) for name,a in zip(EXPERTS,expert.T)},
            'old_router':metrics(old),'calibrated_router':metrics(p)},
            'primary_counts':dict(zip(EXPERTS,map(int,np.bincount(route[m],minlength=len(EXPERTS))))),
            'included_counts':dict(zip(EXPERTS,map(int,(w[m]>0).sum(axis=0)))),
            'mean_weights':dict(zip(EXPERTS,map(float,w[m].mean(axis=0)))),
            'volume_evidence':None if mode is None else dict(zip(('llmprop','ratio','full_index'),
                                                               map(int,np.bincount(mode[m],minlength=3))))}


def show(out):
    print('\nHistorical diagnostic, not independent confirmation. AFLOW old = previously reported AFLOW pipeline.')
    print('Cohort / target                       N        LLM-Prop         Old Router       Calibrated Router')
    def fmt(v):return ' / '.join(f'{k}={x:.5f}' if x is not None else f'{k}=NA' for k,x in v.items())
    for name,ts in out['cohorts'].items():
        for t,item in ts.items():
            a=item['metrics']
            print(f'{name+"/"+t:36} {item["n"]:4}  {fmt(a["llmprop"]):24} {fmt(a["old_router"]):24} {fmt(a["calibrated_router"])}')
            print('  Primary expert per crystal:', ' | '.join(f'{k}={n}' for k,n in item['primary_counts'].items()))
            print('  Included:', ' | '.join(f'{k}={n}' for k,n in item['included_counts'].items()))
            print('  Experts:', ' | '.join(f'{k} {fmt(a[k])}' for k in EXPERTS[1:]))
            if item['volume_evidence']:print('  Volume evidence:',item['volume_evidence'])
    print(OUT/'evaluation.json')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (FileLock(str(OUT/'run.lock'),timeout=0),threadpool_limits(limits=4)):
        datasets,reg,load,pins=run.source_inputs()
        old_lock=read(OLD/'all_predictions_frozen.json')
        af_lock=read(AF/'final_prediction_lock.json')
        verify(old_lock['artifacts']);verify(af_lock['artifacts'])
        af_e=read(AF/'evaluation.json')
        if af_e['prediction_lock_sha256']!=sha(AF/'final_prediction_lock.json'):
            raise ValueError('AFLOW scoring lock mismatch.')
        paths=[Path(__file__),OLD/'all_predictions_frozen.json',AF/'final_prediction_lock.json',
               AF/'evaluation.json',run.REG/'policy_frozen.json',*map(Path,[datasets[r]['labels'] for r in ('validation','guard')])]
        context=key({**pins,**{str(p):sha(p) for p in paths}})
        policy_path=OUT/'policy_frozen.json'; pred_lock_path=OUT/'predictions_frozen.json'
        eval_path=OUT/'evaluation.json'
        if eval_path.exists():
            out=read(eval_path)
            if out['context']!=context or out['prediction_lock_sha256']!=sha(pred_lock_path):
                raise ValueError('Results belong to a different frozen run.')
            verify(read(pred_lock_path)['artifacts'])
            show(out)
            return
        if policy_path.exists():
            policy=read(policy_path)
            if policy['context']!=context:raise ValueError('Frozen calibration context changed.')
        else:
            if (OUT/'labels_opened.json').exists():raise ValueError('Do not refit after scoring.')
            val,guard=load('validation'),load('guard')
            if set(val['ids'])&set(guard['ids']):raise ValueError('Overlapping development IDs.')
            keep=~np.isin(guard['groups'],val['groups'])
            if keep.sum()<30:raise ValueError('Too few composition-disjoint guard rows.')
            guard={k:v[keep] for k,v in guard.items()}
            yv,yg=[run.targets(datasets[n]['labels'],b['ids'],TARGETS)
                   for n,b in [('validation',val),('guard',guard)]]
            orig=read(run.REG/'policy_frozen.json')['targets']
            policy={'context':context,'development_rows':{'validation':len(val['ids']),'guard':int(keep.sum())},
                    'targets':{t:fit(val,guard,yv[t],yg[t],t,[3]*4 if t=='volume' else orig[t]['cols'])
                               for t in TARGETS}}
            save(policy_path,policy)
        print('Validation/guard only:',policy['development_rows'],flush=True)
        print('Guard:',{t:q['guard'] for t,q in policy['targets'].items()},flush=True)
        names=[*reg['cohorts'],'aflow']
        if not pred_lock_path.exists():
            if (OUT/'labels_opened.json').exists():raise ValueError('Cannot regenerate scored predictions.')
            artifacts={str(policy_path):sha(policy_path)}
            for n in names:
                if n=='aflow':
                    f=AF/'inference/final.npz'
                    b=checked_npz(f,read(str(f)+'.json')['context'])
                    old=checked_npz(AF/'final_predictions.npz',af_lock['context'])
                    props=TARGETS
                else:
                    b=load(n)
                    old=checked_npz(OLD/'predictions'/(n+'.npz'),old_lock['context'])
                    props=reg['cohorts'][n]['properties']
                if not np.array_equal(b['ids'],old['ids']):
                    raise ValueError('Prediction ID order differs: '+n)
                for t in props:
                    old_base=old[t+'_llmprop'] if n=='aflow' else old[t+'_experts'][:,0]
                    np.testing.assert_allclose(old_base,b[t+'_raw'][:,0],rtol=0,atol=1e-10)
                result={'ids':b['ids']}
                for t in props:
                    q=policy['targets'][t]
                    a,w,r,m=predict_prepared(prepared(b,t,q),t,q['options'])
                    if not np.isfinite(a).all() or not np.allclose(w.sum(axis=1),1) or not np.array_equal(w.argmax(axis=1),r):
                        raise ValueError('Prediction or routing weights inconsistent.')
                    result.update({t+'_p':a,t+'_old':old[t+'_router'],t+'_w':w,t+'_r':r,
                                   t+'_experts':matrix(b,t,q['columns'])})
                    if m is not None:result[t+'_evidence']=m
                f=OUT/'predictions'/(n+'.npz')
                commit_npz(f,context,**result)
                artifacts[str(f)]=sha(f)
            save(pred_lock_path,{'context':context,'artifacts':artifacts})
        lock=read(pred_lock_path)
        if lock['context']!=context:raise ValueError('Prediction lock context differs.')
        verify(lock['artifacts'])
        mark=OUT/'labels_opened.json'
        expected={'prediction_lock_sha256':sha(pred_lock_path),'fit_after_access':False}
        if mark.exists() and read(mark)!=expected:raise ValueError('Label access lock changed.')
        if not mark.exists():save(mark,expected)
        out={'context':context,'prediction_lock_sha256':sha(pred_lock_path),'cohorts':{}}
        for n in names:
            b=checked_npz(OUT/'predictions'/(n+'.npz'),context)
            if n=='aflow':
                verify(af_e['target_checkpoints'])
                rows=[read(AF/'sealed_targets/final'/(i.split(':',1)[1]+'.json'))['targets'] for i in b['ids']]
                y={t:np.asarray([row[t] for row in rows],float) for t in TARGETS}
            else:
                spec=reg['cohorts'][n]
                verify({spec['labels']:spec['label_sha256']})
                y=run.targets(spec['labels'],b['ids'],spec['properties'])
            out['cohorts'][n]={t:summary(y[t],b[t+'_experts'][:,0],b[t+'_old'],b[t+'_p'],b[t+'_w'],
                                 b[t+'_r'],b.get(t+'_evidence'),t,b[t+'_experts']) for t in y}
        save(eval_path,out)
        show(out)


if __name__=='__main__':
    main()
