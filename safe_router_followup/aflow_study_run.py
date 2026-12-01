"""Five locked phases. No final target request before prediction commitment."""
import argparse
import math
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits

from final_v7_statistics import weighted_auc
from v9_pure_equal_router.common import TARGETS, checked_npz, commit_npz, key, read, save, sha, verify
from .aflow_acquire import OUT, FIELDS, REGIMES, QUOTA, get, prepare
from .aflow_inference import pins, make_packet, load_packet
from .policy import auc, confirm, limits, loss, nominate
from .run import predictions, score

PHASES=('register','prepare','dev-predict','dev-freeze','final-predict','final-score')
ALPHA=.05/9  # three primary comparisons per target; other analyses descriptive
MIN_CLASS=10


def read_plan(expected):
    path=OUT/'input_protocol.json'
    proto=read(path)
    data=read(OUT/'cohorts_blind.json')
    if (expected!=proto['model_and_policy_code_pins'] or data['input_protocol_sha256']!=sha(path)
            or data['cohorts_key']!=key(data['cohorts'])):
        raise ValueError('Study context changed.')
    roles=data['cohorts']
    allids=[r['packet']['material_id'] for batch in roles.values() for r in batch]
    groups=[{x['source_group'] for x in roles[n]} for n in QUOTA]
    if (len(set(allids))!=len(allids) or any(a&b for i,a in enumerate(groups) for b in groups[:i])
            or any(sum(x['stratum']==s for x in roles[n])!=QUOTA[n] for n in QUOTA for s in REGIMES)):
        raise ValueError('Frozen cohort split violates quota or disjointness.')
    return data


def fetch_labels(role,rows,access_pin):
    # Only callers with an already frozen expert or final prediction lock
    # reach this function. It uses exact AUID lists, never chooses new rows.
    root=OUT/'sealed_targets'/role
    index={r['packet']['material_id']:r for r in rows}
    ids=list(index)
    result={}
    for start in range(0,len(ids),20):
        batch=ids[start:start+20]
        path=root/f'{start:05d}.json'
        manifest={'ids':batch,'access_pin':access_pin}
        if path.exists():
            data=read(path)
            if data['manifest']!=manifest or data['record_key']!=key(data['records']):
                raise ValueError('Target checkpoint belongs to a different lock.')
            docs=data['records']
        else:
            query="auid("+':'.join("'"+i+"'" for i in batch)+"),Egap,Egap_type,volume_cell,catalog,geometry,positions_fractional,species,composition"
            docs=list(get(query+f',paging(1,{len(batch)})').values())
        if len(docs)!=len(batch) or {d['auid'] for d in docs}!=set(batch):
            raise ValueError('Target response has missing, repeated or unexpected AUIDs.')
        for doc in docs:
            mid=doc['auid']
            geom={k:v for k,v in doc.items() if k in FIELDS}
            if key(geom)!=index[mid]['geometry_key']:
                raise ValueError('AFLOW geometry/projection changed since input lock: '+mid)
            gap,vol=float(doc['Egap']),float(doc['volume_cell'])
            if not (math.isfinite(gap) and gap>=0 and math.isfinite(vol) and vol>0):
                raise ValueError('Invalid official AFLOW target: '+mid)
            if not math.isclose(vol,index[mid]['volume_check'],rel_tol=.002,abs_tol=.02):
                raise ValueError('AFLOW label volume is not the input cell volume: '+mid)
            typ=str(doc['Egap_type']).strip().lower().replace('_','-')
            # A metal or unsupported positive-gap label is not silently
            # treated as an indirect semiconductor.
            direct={'insulator-direct':1,'insulator-indirect':0}.get(typ) if gap>0 else None
            result[mid]={'volume':vol,'band_gap':gap,'is_gap_direct':direct,'source_gap_type':typ}
        if not path.exists():
            save(path,{'manifest':manifest,'records':docs,'record_key':key(docs)})
    return result


def paired_labels(role,plan,packet,access_pin):
    rows=plan['cohorts'][role]
    if packet['ids'].tolist()!=[i['packet']['material_id'] for i in rows]:
        raise ValueError('Prediction/AFLOW ID order mismatch.')
    y=fetch_labels(role,rows,access_pin)
    out={t:np.asarray([y[i][t] if y[i][t] is not None else np.nan for i in packet['ids']],float)
         for t in TARGETS}
    return out


def subset(block,mask):
    return {k:v[mask] for k,v in block.items()}


def development_freeze(plan,expected):
    target=OUT/'new_development_policy.json'
    dev_pins={str(p):sha(p) for p in (OUT/'cohorts_blind.json',OUT/'inference/validation.npz',OUT/'inference/guard.npz')}
    if target.exists():
        if read(target)['input_pins']!=dev_pins: raise ValueError('Development policy source changed.')
        print('[cache] AFLOW development policy already frozen.')
        return
    v,g=(load_packet(n,expected) for n in ('validation','guard'))
    marker=OUT/'development_labels_opened.json'
    record={'input_pins':dev_pins,'final_targets_allowed':False}
    if marker.exists() and read(marker)!=record: raise ValueError('Development label access context changed.')
    if not marker.exists(): save(marker,record)
    yv=paired_labels('validation',plan,v,sha(marker))
    yg=paired_labels('guard',plan,g,sha(marker))
    report={}
    for t in TARGETS:
        vm,gm=np.isfinite(yv[t]),np.isfinite(yg[t])
        # Validation and guard source-composition groups were separated before
        # querying labels. Binary target availability is a predeclared metric mask.
        vc,gc=subset(v,vm),subset(g,gm)
        a,b=yv[t][vm],yg[t][gm]
        if t=='is_gap_direct' and any(min(np.count_nonzero(z==0),np.count_nonzero(z==1))<MIN_CLASS for z in (a,b)):
            rule={'columns':[0]*4,'expert_index':0,'kind':'fallback','fixed_index':None}
            report[t]={'effective':rule,'nominated':None,'guard':None,
                       'veto':['insufficient_labeled_classes_on_development'],'fixed_comparator_available':False}
        else:
            report[t]=confirm(nominate(vc,a,t),gc,b,t)
            report[t]['fixed_comparator_available']=True
        report[t]['validation_n']=int(vm.sum())
        report[t]['guard_n']=int(gm.sum())
        print('[AFLOW rule]',t,report[t]['effective'],'veto:',report[t]['veto'],flush=True)
    save(target,{'input_pins':dev_pins,'targets':report,'final_targets_used':False})


def final_predictions(plan,expected):
    policy_path=OUT/'new_development_policy.json'
    policy=read(policy_path)
    verify(policy['input_pins'])
    if not any(p['effective']['expert_index'] for p in policy['targets'].values()):
        raise ValueError('All rules were vetoed. Keep the final targets closed; no selective improvement to confirm.')
    lock_path=OUT/'final_prediction_lock.json'
    if lock_path.exists():
        lock=read(lock_path)
        verify(lock['artifacts'])
        print('[cache] AFLOW final predictions already locked.')
        return
    if (OUT/'final_labels_opened.json').exists():
        raise ValueError('Final labels already opened; do not regenerate predictions.')
    make_packet('final',plan,expected)
    packet=load_packet('final',expected)
    ctx=key({'policy':sha(policy_path),'inputs':sha(OUT/'cohorts_blind.json'),
             'expert_packet':sha(OUT/'inference/final.npz')})
    # No fabricated "best fixed" when direct validation did not contain
    # both classes in adequate numbers.
    matrix_policy={'targets':{t:{**q,'effective':{**q['effective'],
                    'fixed_index':q['effective']['fixed_index'] if q['fixed_comparator_available'] else 0}}
                    for t,q in policy['targets'].items()}}
    pred=predictions(packet,matrix_policy,TARGETS)
    for t,q in policy['targets'].items():
        if not q['fixed_comparator_available']:
            pred.pop(t+'_fixed')
    pred['strata']=np.asarray([r['stratum'] for r in plan['cohorts']['final']])
    path=OUT/'final_predictions.npz'
    commit_npz(path,ctx,**pred)
    artifacts={str(p):sha(p) for p in (policy_path,OUT/'cohorts_blind.json',OUT/'inference/final.npz',path)}
    save(lock_path,{'context':ctx,'artifacts':artifacts,'final_targets_opened':False})
    print('[lock] AFLOW final predictions committed before any final target request.',flush=True)


def auc_bound(y,router,control,groups):
    _, inv=np.unique(groups,return_inverse=True)
    n=int(inv.max())+1
    rng=np.random.default_rng(6381)
    out=[]
    for _ in range(32):
        count=rng.multinomial(n,np.full(n,1/n),size=128)[:,inv]
        delta=weighted_auc(y,router,count)-weighted_auc(y,control,count)
        out.extend(delta[np.isfinite(delta)].tolist())
    return float(np.quantile(out,ALPHA)) if len(out)>=3800 else None


def stratum_diagnostics(packet,y,target):
    results={}
    for s in REGIMES:
        take=packet['strata']==s
        z=y[take]
        if not len(z):
            results[s]={'n':0}
            continue
        base,pred=packet[target+'_llmprop'][take],packet[target+'_router'][take]
        diff=loss(z,base,target)-loss(z,pred,target)
        results[s]={'n':len(z),'baseline_loss':float(loss(z,base,target).mean()),
                    'router_loss':float(loss(z,pred,target).mean()),
                    'changed':int((abs(base-pred)>1e-10).sum()),
                    'improved':int((diff>1e-10).sum()),'worsened':int((diff< -1e-10).sum())}
        if target=='is_gap_direct':
            results[s].update(baseline_auc=auc(z,base),router_auc=auc(z,pred))
    return results


def review_summary(result):
    text=['# AFLOW dış kaynak değerlendirmesi','',
          'Koşullu yönlendirme aynı maskeli sorgudan üretilen LLM-Prop, sabit uzman ve sabit ortalamayla karşılaştırıldı.',
          'AFLOW ayrı bir DFT kaynağıdır. Yapısal ayrıklık kayıtlı referanslarla sınırlandırılmıştır.','',
          '| Hedef | N | Karşılaştırma | Fark (pozitif router lehine) | Düzeltilmiş alt sınır |',
          '|---|---:|---|---:|---:|']
    def fmt(v):
        return '-' if v is None else f'{v:.5g}'
    for t,r in result['targets'].items():
        if r['status']!='scored':
            text.append(f"| {t} | {r['n']} | {r['status']} | - | - |")
            continue
        for comp,c in r['primary_contrasts'].items():
            text.append(f"| {t} ({r['metric']}) | {r['n']} | {comp} | {fmt(c['difference'])} | {fmt(c['adjusted_one_sided_lower_bound'])} |")
    text+=['','Üstünlük yalnız düzeltilmiş alt sınır sıfırın üzerindeyse desteklenir.',
           'Direct/indirect yalnız pozitif bant aralığı ve açık tür etiketi bulunan kristallerde ölçülür.','',
           '| Hedef | Rejim | N | Değişen | İyileşen | Kötüleşen |',
           '|---|---|---:|---:|---:|---:|']
    for t,r in result['targets'].items():
        for s,d in r.get('strata_descriptive',{}).items():
            text.append(f"| {t} | {s} | {d['n']} | {d.get('changed','-')} | {d.get('improved','-')} | {d.get('worsened','-')} |")
    text+=['','Kayıt düzeyinde iyileşme MAE/Brier kaybıyla sayıldı; AUC kayıt düzeyinde tanımlı değildir.','']
    path=OUT/'review_summary.md'
    temp=path.with_suffix('.tmp')
    temp.write_text('\n'.join(text),encoding='utf8')
    temp.replace(path)


def final_score(plan):
    lock_path=OUT/'final_prediction_lock.json'
    lock=read(lock_path)
    verify(lock['artifacts'])
    if lock['final_targets_opened'] is not False:
        raise ValueError('No blind prediction lock.')
    dest=OUT/'final_evaluation.json'
    if dest.exists():
        old=read(dest)
        if old['lock_sha256']!=sha(lock_path): raise ValueError('Final result has another prediction lock.')
        review_summary(old)
        print(dest)
        return
    marker=OUT/'final_labels_opened.json'
    state={'prediction_lock_sha256':sha(lock_path),'policy_refit_allowed':False}
    if marker.exists() and read(marker)!=state: raise ValueError('Label access marker differs.')
    if not marker.exists(): save(marker,state)
    packet=checked_npz(OUT/'final_predictions.npz',lock['context'])
    y=paired_labels('final',plan,packet,sha(marker))
    result={}
    for t in TARGETS:
        keep=np.isfinite(y[t])
        if t=='is_gap_direct' and min(np.count_nonzero(y[t]==0),np.count_nonzero(y[t]==1))<MIN_CLASS:
            result[t]={'status':'inconclusive_insufficient_classes','n':int(keep.sum())}
            continue
        if t+'_fixed' not in packet:
            result[t]={'status':'inconclusive_no_development_fixed_comparator','n':int(keep.sum())}
            continue
        b=subset(packet,keep)
        z=y[t][keep]
        summary=score(b,{t:z},[t])[t]
        contrasts={}
        for comp in ('llmprop','fixed','average'):
            ref,pred=b[t+'_'+comp],b[t+'_router']
            if t=='is_gap_direct':
                change=auc(z,pred)-auc(z,ref)
                bound=auc_bound(z,pred,ref,b['groups'])
            else:
                delta=loss(z,ref,t)-loss(z,pred,t)
                change=float(delta.mean())
                interval=limits(delta,b['groups'],alpha=ALPHA)
                bound=None if interval is None else interval[0]
            contrasts[comp]={'difference':change,'adjusted_one_sided_lower_bound':bound,
                             'positive_supported':bool(bound is not None and bound>0)}
        result[t]={'status':'scored','metric':'ROC_AUC' if t=='is_gap_direct' else 'MAE',
                   'n':len(z),'excluded_for_undefined_directness':int((~keep).sum()),
                   'primary_contrasts':contrasts,'error_and_intervention_diagnostics':summary,
                   'strata_descriptive':stratum_diagnostics(b,z,t)}
        print('[AFLOW final]',t,contrasts,flush=True)
    supported=all(r['status']=='scored' and all(c['positive_supported'] for c in r['primary_contrasts'].values())
                  for r in result.values())
    output={'lock_sha256':sha(lock_path),'targets':result,'all_nine_positive_supported':supported,
               'source':'AFLOW ICSD; external DFT domain; distinct from Materials Project label protocol',
               'independence_scope':'No final targets in policy fitting. Input disjointness checked against registered reference structures, not unknown model pretraining.',
               'selection_scope':'Stratified input quotas; not a prevalence estimate for all AFLOW.',
               'inference':'Composition-cluster bootstrap, one-sided Bonferroni lower bounds for nine planned contrasts. Pointwise diagnostic intervals are descriptive.'}
    save(dest,output)
    review_summary(output)
    print(dest)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'study.lock'),timeout=0), threadpool_limits(limits=4):
        expected=pins()
        if args.phase in ('register','prepare'):
            prepare(expected,register_only=args.phase=='register')
            return
        plan=read_plan(expected)
        if args.phase=='dev-predict':
            for role in ('validation','guard'):
                make_packet(role,plan,expected)
        elif args.phase=='dev-freeze':
            development_freeze(plan,expected)
        elif args.phase=='final-predict':
            final_predictions(plan,expected)
        else:
            final_score(plan)


if __name__=='__main__':
    main()
