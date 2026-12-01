"""Development-only domain transfer of an equal-input, risk-aware RAG Router.

No model inference, external access or changes to existing evaluation artifacts.
All previously published MP/JARVIS/AFLOW labels here are openly development data.
"""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3

from filelock import FileLock
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import aflow_router_mixture_study as static_fit
from safe_router_followup import run
from safe_router_followup.policy import limits, loss, matrix
from v10_final_internship_router.calibrated_channels import percentile
from v9_pure_equal_router.common import ROOT, EXPERTS, TARGETS, checked_npz, commit_npz, key, read, save, sha, verify

OUT = ROOT/'results/real_research/router_transfer_development'
AUDIT = ROOT/'results/real_research/fair_router_v6/selected_structure_audit.sqlite3'
AFROOT = ROOT/'safe_router_followup/aflow_rest_study'
AF = AFROOT/'llmprop_router_confirmation'
COLS = {'volume':[3]*4,'band_gap':[1]*4,'is_gap_direct':[0]*4}
MARGINS = (.0,.02,.05,.10)
ALPHAS = (12.,96.)
METHODS = ('llmprop','best_fixed','equal_mean','learned_static','adaptive_router')
MOVE = .5
ABSOLUTE_TOL = 1e-10


def grouped_reference():
    wal=AUDIT.with_name(AUDIT.name+'-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('Structural reference snapshot has unapplied writes.')
    by={}
    with closing(sqlite3.connect(AUDIT.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        for mid,comp in db.execute("select mid,comp from structures where owner like 'v6_accepted:%'"):
            if not comp or (mid in by and by[mid]!=comp):
                raise ValueError('Ambiguous audited composition: '+mid)
            by[mid]=comp
    return by


def pack(b,t,y,groups,domain,cohort):
    p=matrix(b,t,COLS[t])
    c=b[t+'_confidence'][:,1:5,:]
    support=b[t+'_support'].reshape(len(p),4,2)
    arrays={'ids':b['ids'],'groups':np.asarray(groups),'domain':np.full(len(p),domain),
            'cohort':np.full(len(p),cohort),'p':p,'y':np.asarray(y,float),
            'f':b['features'],'conf':c,'support':support,'regimes':b['regimes'],
            'calibration':b['calibration_evidence'] if t=='volume' else np.zeros((len(p),4))}
    keep=np.isfinite(arrays['y'])
    return sub(arrays,keep)


def sub(b,ix):
    return {k:v[ix] for k,v in b.items()}


def concat(items):
    return {k:np.concatenate([b[k] for b in items]) for k in items[0]}


def take_pins(datasets,reg,af_e):
    mp={s['labels']:s['label_sha256'] for s in reg['cohorts'].values()}
    verify(mp)
    return {**mp,**af_e['target_checkpoints'],
            **{str(p):sha(p) for p in (AUDIT,Path(__file__),AF/'evaluation.json',AF/'final_prediction_lock.json',
                                     Path(run.__file__),
                                     *map(Path,[datasets[r]['labels'] for r in ('validation','guard')]))}}


def build(datasets,reg,load,af_e):
    groups=grouped_reference()
    out={t:[] for t in TARGETS}
    for name in ('validation','guard',*reg['cohorts']):
        b=load(name)
        d=reg['cohorts'].get(name,{'labels':datasets[name]['labels'],'properties':TARGETS}
                            if name in datasets else {})
        domain='jarvis' if name.startswith('jarvis_') else 'mp'
        y=run.targets(d['labels'],b['ids'],d['properties'])
        for t,z in y.items():
            out[t].append(pack(b,t,z,[groups[i] for i in b['ids']],domain,name))
    lock=read(AF/'final_prediction_lock.json')
    verify(lock['artifacts']);verify(af_e['target_checkpoints'])
    f=AF/'inference/final.npz'
    af=checked_npz(f,read(str(f)+'.json')['context'])
    final=read(AF/'cohorts_blind.json')['cohorts']['final']
    ids=[i['packet']['material_id'] for i in final]
    if ids!=af['ids'].tolist():raise ValueError('AFLOW ID mismatch.')
    ys=[read(AF/'sealed_targets/final'/(i.split(':')[1]+'.json'))['targets'] for i in ids]
    for t in TARGETS:
        out[t].append(pack(af,t,[y[t] for y in ys],[i['source_group'] for i in final],'aflow','aflow'))
    result={t:concat(x) for t,x in out.items()}
    for t,b in result.items():
        if len(set(b['ids']))!=len(b['ids']) or not np.isfinite(b['p']).all():
            raise ValueError('Duplicate identity or nonfinite expert output: '+t)
    return result


def sample_weights(b):
    # Give each available data source equal total influence and reduce the
    # weight of repeated composition groups within that source.
    w=np.zeros(len(b['y']))
    domains=np.unique(b['domain'])
    for d in domains:
        m=b['domain']==d
        _,iv,c=np.unique(b['groups'][m],return_inverse=True,return_counts=True)
        a=1/np.sqrt(c[iv]);w[m]=a/(a.sum()*len(domains))
    return w


def raw_features(b):
    c=b['conf']
    # Each column is a specific channel's native score, dense corroboration,
    # target spread, or support. No source name or structure metadata.
    conf=np.column_stack((c[:,:,1],c[:,:,0],-np.log1p(c[:,:,2]),
                          b['support'][:,:,0],b['support'][:,:,1],b['calibration']))
    return conf


def features(b,base,ref,floor):
    p=b['p']
    normal=floor+np.maximum(abs(base),np.median(abs(p),axis=1))
    rel=np.clip((p-base[:,None])/normal[:,None],-8,8)
    raw=raw_features(b)
    ranks=np.column_stack([percentile(ref[:,j],raw[:,j]) for j in range(raw.shape[1])])
    return np.column_stack((b['f'],np.eye(6)[b['regimes']],ranks,rel,
                            abs(rel),np.ptp(rel,axis=1),np.log1p(abs(base)))),normal


def train(b,target):
    y,p=b['y'],b['p'];w=sample_weights(b)
    scale=max(float(np.median(abs(y))),1e-4) if target!='is_gap_direct' else 1.
    weights=static_fit.fit_weights(p/scale,np.ones((len(y),1)),y/scale,w,target)[0]
    base=p@weights
    best=int(np.argmin(w@loss(y[:,None],p,target)))
    floor=1. if target=='is_gap_direct' else max(scale*.15,.08)
    ref=np.sort(raw_features(b),axis=0)
    x,n=features(b,base,ref,floor)
    mean=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-8]=1.
    xx=np.clip((x-mean)/sd,-5,5)
    moved=base[:,None]+MOVE*(p-base[:,None])
    benefit=(loss(y,base,target)[:,None]-loss(y[:,None],moved,target))/n[:,None]
    benefit=np.clip(benefit,*np.quantile(benefit,[.01,.99],axis=0))
    models={}
    for alpha in ALPHAS:
        m=Ridge(alpha=alpha).fit(xx,benefit,sample_weight=w*len(w))
        models[alpha]=(m.coef_,m.intercept_)
    return {'weights':weights,'best':best,'ref':ref,'floor':floor,'mean':mean,'sd':sd,'models':models}


def forecasts(b,q):
    """Compute all preset alternatives without consulting labels or source identity."""
    p=b['p']; base=p@q['weights']; x,_=features(b,base,q['ref'],q['floor'])
    xx=np.clip((x-q['mean'])/q['sd'],-5,5)
    standard=np.column_stack((p[:,0],p[:,q['best']],p.mean(axis=1),base))
    alternatives={}
    for alpha,(coef,offset) in q['models'].items():
        risk=xx@coef.T+offset
        winner=risk.argmax(axis=1)
        best_score=risk[np.arange(len(p)),winner]
        step=MOVE*(p[np.arange(len(p)),winner]-base)
        for margin in MARGINS:
            active=(best_score>margin)&(abs(step)>ABSOLUTE_TOL)
            alternatives[alpha,margin]=(base+np.where(active,step,0.),
                                         np.where(active,winner,-1))
    return standard,alternatives


def guard_choice(b,target):
    n=len(b['y'])
    standard=np.full((n,4),np.nan)
    prediction={(a,m):np.full(n,np.nan) for a in ALPHAS for m in MARGINS}
    routes={k:np.full(n,-2) for k in prediction}
    for tr,va in GroupKFold(4).split(b['y'],groups=b['groups']):
        if set(b['groups'][tr])&set(b['groups'][va]):raise ValueError('Inner composition overlap.')
        q=train(sub(b,tr),target)
        standard[va],all_predictions=forecasts(sub(b,va),q)
        for key,(p,r) in all_predictions.items():prediction[key][va],routes[key][va]=p,r
    if not np.isfinite(standard).all() or any(not np.isfinite(a).all() for a in prediction.values()):
        raise ValueError('Incomplete grouped development forecasts.')
    y=b['y'];w=sample_weights(b)
    es=loss(y,standard[:,3],target)
    checks={}
    for k,p in prediction.items():
        diff=es-loss(y,p,target)
        # Each composition is one cluster. These inner bounds decide whether
        # to enable a challenger; they are not publication significance tests.
        ci=limits(diff,b['groups'],alpha=.10)
        by={d:float(diff[b['domain']==d].mean()) for d in np.unique(b['domain'])}
        auc_ok=True
        if target=='is_gap_direct':
            auc_ok=roc_auc_score(y,p)>=roc_auc_score(y,standard[:,3])-.005
        ok=int((routes[k]>=0).sum())>=20 and ci is not None and ci[0]>0 and auc_ok
        checks[k]={'weighted_gain':float(w@diff),'interval':ci,'per_source_gain':by,
                   'changed':int((routes[k]>=0).sum()),'accepted':bool(ok)}
    preferred=max(checks,key=lambda k:(checks[k]['weighted_gain'],k[1],k[0]))
    allowed=[k for k,v in checks.items() if v['accepted'] and v['weighted_gain']>0]
    selected=max(allowed,key=lambda k:(checks[k]['weighted_gain'],k[1],k[0])) if allowed else None
    return selected,preferred,[{'alpha':a,'margin':m,**v} for (a,m),v in checks.items()]


def split_holdout(b,name):
    if name=='mp':
        test=(b['domain']=='mp')&~np.isin(b['cohort'],['validation','guard'])
        # Entire MP source held out, including MP development rows.
        fit=b['domain']!='mp'
    elif name in ('aflow','jarvis'):
        test=b['domain']==name;fit=~test
    else:
        test=b['cohort']==name;fit=~test
    fit &= ~np.isin(b['groups'],b['groups'][test])
    return sub(b,fit),sub(b,test)


def metrics(b,t,out,route,challenger,challenger_route):
    y=b['y'];err=loss(y[:,None],out,t)
    m='Brier' if t=='is_gap_direct' else 'MAE'
    score={k:{m:float(v)} for k,v in zip(METHODS,err.mean(axis=0))}
    if t=='is_gap_direct' and np.unique(y).size==2:
        for k,p in zip(METHODS,out.T):score[k]['ROC_AUC']=float(roc_auc_score(y,p))
    i=METHODS.index('learned_static')
    return {'rows':len(y),'groups':len(set(b['groups'])),'metric':m,'metrics':score,
            'static_minus_router':float((err[:,i]-err[:,-1]).mean()),
            'descriptive_group_ci95':limits(err[:,i]-err[:,-1],b['groups']),
            'router_improvement_over_llmprop':float((err[:,0]-err[:,-1]).mean()),
            'adjustments':{e:int((route==i).sum()) for i,e in enumerate(EXPERTS)},
            'unchanged_static':int((route==-1).sum()),
            'unvetted_challenger':{m:float(loss(y,challenger,t).mean()),
                                   'adjusted_rows':int((challenger_route>=0).sum())}}


def work(b,t,name):
    fit,held=split_holdout(b,name)
    if len(held['y'])<20 or len(fit['y'])<65 or len(set(fit['groups']))<8:
        return {'status':'insufficient_support','train':len(fit['y']),'held':len(held['y'])},None
    if t=='is_gap_direct':
        if any(min(Counter(a['y']).get(0.,0),Counter(a['y']).get(1.,0))<10 for a in (fit,held)):
            return {'status':'insufficient_class_support','train':len(fit['y']),'held':len(held['y'])},None
    if set(fit['ids'])&set(held['ids']) or set(fit['groups'])&set(held['groups']):
        raise ValueError('Outer overlap.')
    q=train(fit,t)
    selected,preferred,diagnostics=guard_choice(fit,t)
    # The held-out truth is not an argument to forecasts.
    inputs={k:v for k,v in held.items() if k not in ('y','domain','cohort')}
    standard,options=forecasts(inputs,q)
    challenger,cr=options[preferred]
    if selected is None:
        pred=standard[:,3].copy();route=np.full(len(pred),-1)
    else:
        pred,route=options[selected]
    out=np.column_stack((standard,pred))
    result={'status':'scored','fit_rows':len(fit['y']),'fit_source_counts':dict(Counter(fit['domain'].tolist())),
            'selected':selected,'best_unguarded_development_option':preferred,'guard':diagnostics,
            'static_weights':dict(zip(EXPERTS,map(float,q['weights']))),
            **metrics(held,t,out,route,challenger,cr)}
    return result,{'ids':held['ids'],'groups':held['groups'],'predictions':out,'route':route}


def report(result):
    lines=['# Eşit girdili RAG-Router: kaynak ve bileşim aktarım deneyi','',
           'Bu çalışma daha önce etiketleri görülmüş MP, JARVIS ve AFLOW kayıtlarını açıkça geliştirme verisi olarak kullanır. '
           'Her satır, ilgili kaynak veya küme ve aynı gerçek bileşime sahip bütün satırlar fit dışarıda bırakılarak ölçülür. '
           'Bu sonuçlar yeni bağımsız doğrulama değildir.','',
           '| Hedef / tutulan küme | N | LLM-Prop | Öğrenilmiş sabit karışım | Güven kontrollü Router | Değişen |',
           '|---|---:|---:|---:|---:|---:|']
    for t,checks in result['targets'].items():
        for n,r in checks.items():
            if r['status']!='scored':
                lines.append(f"| {t} / {n} | {r['held']} | — | — | — | yetersiz destek |")
                continue
            m=r['metric'];s=r['metrics'];n0=r['rows']
            lines.append(f"| {t} / {n} | {n0} | {s['llmprop'][m]:.5f} | "
                         f"{s['learned_static'][m]:.5f} | {s['adaptive_router'][m]:.5f} | "
                         f"{n0-r['unchanged_static']} |")
    lines+=['','Regresyonda MAE, sınıflandırmada Brier gösterilir; AUC, tek uzman, eşit ortalama, yönlendirme ve '
              'bileşim bazlı güven aralıkları JSON kaydındadır. MP kaynak tutulması ile ayrı MP küme tutulmaları '
              'örtüşür; toplam olarak birleştirilmemelidir.','',
              'İç değerlendirme destek vermediğinde satıra göre düzeltme etkinleşmez; bu durum Router kazanımı '
              'olarak sayılmaz. Rapor, eski sonuçların yerine geçmez.','']
    f=OUT/'research_transfer_report.md';tmp=f.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines),encoding='utf-8');tmp.replace(f)
    print('\n'.join(lines),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'run.lock'),timeout=0),threadpool_limits(limits=4):
        datasets,reg,load,pins=run.source_inputs()
        afe=read(AF/'evaluation.json')
        if afe['prediction_lock_sha256']!=sha(AF/'final_prediction_lock.json'):
            raise ValueError('AFLOW result is not bound to the saved predictions.')
        rec={'scope':'retrospective development only; no new external validation',
             'heads':COLS,'gate_margins':MARGINS,'ridge_alphas':ALPHAS,'move':MOVE,
             'pins':{**pins,**take_pins(datasets,reg,afe)}}
        rec['gate_margins']=list(MARGINS);rec['ridge_alphas']=list(ALPHAS)
        verify(rec['pins'])
        ctx=key(rec)
        regpath=OUT/'protocol.json'
        if regpath.exists() and read(regpath)!=rec:raise ValueError('Protocol changed; preserve the completed study.')
        if not regpath.exists():save(regpath,rec)
        data=build(datasets,reg,load,afe)
        results={}
        for t,b in data.items():
            results[t]={}
            for name in ('mp_standard','mp_composition_ood','mp_structural_stress','mp','jarvis','aflow'):
                if name=='jarvis' and t!='volume':continue
                p=OUT/'checkpoints'/f'{t}_{name}.json'
                if p.exists():
                    cached=read(p)
                    if cached['context']!=ctx:raise ValueError('Checkpoint mismatch.')
                    verify(cached['artifacts']);results[t][name]=cached['result']
                    continue
                print('[transfer]',t,name,flush=True)
                r,a=work(b,t,name)
                files={}
                if a is not None:
                    f=OUT/'predictions'/f'{t}_{name}.npz'
                    commit_npz(f,ctx,**a);files[str(f)]=sha(f)
                save(p,{'context':ctx,'result':r,'artifacts':files})
                results[t][name]=r
        final={'protocol_sha256':sha(regpath),'scope':rec['scope'],'targets':results}
        save(OUT/'evaluation.json',final)
        report(final)


if __name__=='__main__':
    main()
