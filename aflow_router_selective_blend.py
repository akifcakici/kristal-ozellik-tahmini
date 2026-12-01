"""Development-only challenger: learn when to move away from a static mixture."""
from pathlib import Path

import numpy as np
from filelock import FileLock
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import aflow_rest_outcome as stop
import aflow_rest_safe_router as archive
import aflow_router_mixture_study as mix
from safe_router_followup import aflow_inference as inference, run
from safe_router_followup.policy import limits, loss, matrix
from v9_pure_equal_router.common import ROOT, TARGETS, read, save, sha, verify

OUT = archive.OUT/'selective_blend_development'
SHARE_AFLOW = .65
CONTRASTS = ('llmprop','best_fixed','equal_average','trained_static')
ALPHA = .05/8  # two regression targets, four planned contrasts
MARGIN = .035
MOVE = .5
COMMON_KEYS = ('ids','groups','features','calibration_evidence')


def block_for(b,t):
    return {k:b[k] for k in (*COMMON_KEYS,*(t+s for s in ('_raw','_heads','_confidence','_support')))}


def history(t,datasets,manifest,load):
    blocks, values = [], []
    for role in ('validation','guard',*manifest['cohorts']):
        spec = manifest['cohorts'].get(role)
        if spec is not None and t not in spec['properties']:
            continue
        b = load(role)
        path = spec['labels'] if spec is not None else datasets[role]['labels']
        if spec is not None and sha(path)!=spec['label_sha256']:
            raise ValueError('Historical target file does not match its original lock.')
        blocks.append(block_for(b,t))
        values.append(run.targets(path,b['ids'],[t])[t])
    h = mix.join(blocks)
    if len(set(h['ids'])) != len(h['ids']):
        raise ValueError('Historical development IDs are duplicated.')
    return h,np.concatenate(values)


def heads(a,y,h,yh,t):
    if t=='volume':
        return [3]*4
    return [min((0,1),key=lambda j:SHARE_AFLOW*loss(y,a[t+'_heads'][:,i,j],t).mean()+
               (1-SHARE_AFLOW)*loss(yh,h[t+'_heads'][:,i,j],t).mean()) for i in range(4)]


def confidence(b,p,t,arm,base):
    size = 5. if t=='volume' else .08
    normal = size+np.maximum(np.abs(base),np.median(np.abs(p),axis=1))
    x = [b['features'],np.log1p(np.maximum(p,0)),
         np.clip((p-base[:,None])/normal[:,None],-4,4),b[t+'_confidence'][:,arm,:]]
    if 1<=arm<=4:
        x.extend((b[t+'_support'][:,2*(arm-1):2*arm],b['calibration_evidence'][:,arm-1:arm]))
    return np.column_stack(x),normal


def fit(a,y,h,yh,t):
    c = heads(a,y,h,yh,t)
    ab = matrix(a,t,c)
    hb = matrix(h,t,c)
    p = np.vstack((ab,hb))
    z = np.r_[y,yh]
    w = np.r_[np.full(len(y),SHARE_AFLOW/len(y)),np.full(len(yh),(1-SHARE_AFLOW)/len(yh))]
    scale = max(float(np.median(np.abs(y-np.median(y)))),1e-6)
    static = mix.fit_weights(p/scale,np.ones((len(p),1)),z/scale,w,t)[0]
    fixed = int(np.argmin(w@loss(z[:,None],p,t)))
    b = mix.join([a,h])
    base = p@static
    models = []
    for arm in range(p.shape[1]):
        x,normal = confidence(b,p,t,arm,base)
        moved = base+MOVE*(p[:,arm]-base)
        gain = (loss(z,base,t)-loss(z,moved,t))/normal
        m = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=7,
              min_samples_leaf=25,learning_rate=.05,l2_regularization=.15,random_state=3905)
        m.fit(x,np.clip(gain,-3,3),sample_weight=w*len(w))
        models.append(m)
    return c,static,fixed,models


def predict(block,t,policy):
    c,w,fixed,models = policy
    p = matrix(block,t,c)
    base = p@w
    benefit = np.column_stack([m.predict(confidence(block,p,t,i,base)[0]) for i,m in enumerate(models)])
    arm = np.argmax(benefit,axis=1)
    use = benefit[np.arange(len(p)),arm]>MARGIN
    pred = base+np.where(use,MOVE*(p[np.arange(len(p)),arm]-base),0.)
    return np.column_stack((p[:,0],p[:,fixed],p.mean(axis=1),base,pred)),use


def evaluate(a,y,h,yh,t):
    values = np.full((len(y),5),np.nan)
    changed = np.zeros(len(y),dtype=bool)
    for tr,te in GroupKFold(5).split(y,groups=a['groups']):
        keep = ~np.isin(h['groups'],a['groups'][te]) & ~np.isin(h['ids'],a['ids'][te])
        fit_policy = fit(mix.take(a,tr),y[tr],mix.take(h,keep),yh[keep],t)
        values[te],changed[te] = predict(mix.take(a,te),t,fit_policy)
    if not np.isfinite(values).all():
        raise ValueError('An out-of-fold prediction is missing.')
    losses = loss(y[:,None],values,t)
    contrasts = {}
    for i,name in enumerate(CONTRASTS):
        gain = losses[:,i]-losses[:,-1]
        contrasts[name] = {'gain':float(gain.mean()),'development_interval':limits(gain,a['groups'],ALPHA)}
    return {'n':len(y),'historical_n':len(yh),'changed':int(changed.sum()),
            'loss':{k:float(v) for k,v in zip((*CONTRASTS,'router'),losses.mean(axis=0))},
            'comparisons':contrasts,
            'eligible_to_plan_new_confirmation':bool(changed.sum()>=15 and all(
                q['development_interval'] is not None and q['development_interval'][0]>0
                for q in contrasts.values()))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (FileLock(str(archive.PRIOR/'study.lock'),timeout=0),
          FileLock(str(archive.OUT/'study.lock'),timeout=0),threadpool_limits(limits=4)):
        if any((archive.OUT/x).exists() for x in stop.FINAL_MARKERS):
            raise ValueError('Final study cannot be used for development.')
        pins = {**inference.pins(), **{str(p):sha(p) for p in
                (Path(archive.__file__).resolve(),ROOT/'run_aflow_rest_safe_router.ps1')}}
        plan = archive.read_plan(pins)
        datasets,reg,load,history_pins = run.source_inputs()
        roles = ('validation','guard')
        paths = [Path(__file__),Path(mix.__file__),Path(stop.__file__),
                 archive.OUT/'development_labels_opened.json',archive.OUT/'cohorts_blind.json']
        for r in roles:
            paths.extend((Path(datasets[r]['labels']),archive.OUT/'inference'/f'{r}.npz'))
            paths.extend(archive.OUT/'sealed_targets'/r/(x['packet']['material_id'].split(':')[1]+'.json')
                         for x in plan['cohorts'][r])
        protocol = {'method':'AFLOW development-only, five composition-disjoint held-out folds',
                    'prior_cohorts':'MP/JARVIS outcomes already exposed and are training-only here',
                    'targets':['volume','band_gap'],'comparators':list(CONTRASTS),
                    'historical_share':1-SHARE_AFLOW,'minimum_predicted_relative_advantage':MARGIN,
                    'conditional_move_weight':MOVE,'final_targets_allowed':False,
                    'pins':{**history_pins,**{str(p.resolve()):sha(p) for p in paths}}}
        path = OUT/'protocol.json'
        if path.exists() and read(path)!=protocol:
            raise ValueError('Frozen development diagnostic changed.')
        if not path.exists():
            save(path,protocol)
        print('[blend] Separate protocol saved; no external final targets.',flush=True)
        dev = {r:stop.sealed_development(r,plan,pins) for r in roles}
        result = {}
        for t in ('volume','band_gap'):
            a = mix.join([block_for(dev[r][0],t) for r in roles])
            y = np.concatenate([dev[r][1][t] for r in roles])
            h,yh = history(t,datasets,reg,load)
            result[t] = evaluate(a,y,h,yh,t)
            print('[blend]',t,result[t]['loss'],result[t]['changed'],flush=True)
        save(OUT/'development_evaluation.json',{'protocol_sha256':sha(path),'final_targets_opened':False,
                                               'targets':result})


if __name__=='__main__':
    main()
