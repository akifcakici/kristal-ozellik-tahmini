"""Cache-only safety study and prediction-lock interface for later external data."""
import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v9_pure_equal_router.common import ROOT, EXPERTS, TARGETS, checked_npz, commit_npz, key, numeric, read, save, sha, verify
from .policy import apply, confirm, nominate, paired_summary, loss, auc, limits

HOME=Path(__file__).resolve().parent
OUT=HOME/'artifacts_selective'
BASE=ROOT/'v10_final_internship_router/artifacts'
REG=ROOT/'v10_final_internship_router/regime_router/artifacts'
V9=ROOT/'v9_pure_equal_router/artifacts'
DATA=V9/'inputs/manifest.json'
FROZEN=OUT/'policy.json'
HISTORY=OUT/'historical_diagnostic.json'


def targets(path,ids,props):
    table=pd.read_csv(path,usecols=['material_id',*props],dtype=str,keep_default_na=False)
    table=table.set_index('material_id',verify_integrity=True).loc[ids.tolist()]
    out={p:numeric(table[p]) for p in props}
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError('Missing or invalid target.')
    if 'is_gap_direct' in out and not np.isin(out['is_gap_direct'],[0,1]).all():
        raise ValueError('Nonbinary target.')
    return out


def source_inputs():
    prep=read(BASE/'prepared/complete.json')
    reg=read(REG/'all_predictions_frozen.json')
    verify(prep['artifacts'])
    evidence_path=REG/'calibration_evidence.npz'
    verify({str(evidence_path):reg['artifacts'][str(evidence_path)]})
    ev=checked_npz(evidence_path,reg['context'])
    datasets=read(DATA)['datasets']
    def load(name):
        b=checked_npz(BASE/'prepared'/(name+'.npz'),prep['context'])
        b['calibration_evidence']=ev[name]
        return b
    pins={str(p):sha(p) for p in (DATA,BASE/'prepared/complete.json',REG/'all_predictions_frozen.json',
                                  evidence_path,HOME/'policy.py',Path(__file__))}
    return datasets,reg,load,pins


def freeze(datasets,load,pins):
    val,guard=load('validation'),load('guard')
    development={str(Path(datasets[n]['labels'])):sha(datasets[n]['labels']) for n in ('validation','guard')}
    ctx=key({**pins,**development})
    if FROZEN.exists():
        report=read(FROZEN)
        if report['context']!=ctx:
            raise ValueError('Policy is already frozen for a different context. Nothing overwritten.')
        return report
    if set(val['ids']) & set(guard['ids']):
        raise ValueError('Validation and guard IDs overlap.')
    keep=~np.isin(guard['groups'],val['groups'])
    if np.count_nonzero(keep)<30:
        raise ValueError('Too few guard rows after composition separation.')
    gv={k:a[keep] for k,a in guard.items()}
    yv=targets(datasets['validation']['labels'],val['ids'],TARGETS)
    yg=targets(datasets['guard']['labels'],gv['ids'],TARGETS)
    reports={t:confirm(nominate(val,yv[t],t),gv,yg[t],t) for t in TARGETS}
    report={'context':ctx,'sources':{**pins,**development},
            'status':'frozen_before_historical_diagnostic',
            'protocol_note':'Follows the original conditional regression rule; a global expert is a comparator for regression. Prior MP/JARVIS outcomes were already exposed.',
            'validation_rows':len(val['ids']),'guard_rows':len(gv['ids']),
            'guard_rows_excluded_shared_composition':int((~keep).sum()),
            'guard_acceptance':'one nomination per target; one-sided cluster-bootstrap lower bound at alpha .05/3',
            'policy_uses_evaluation_labels':False,'targets':reports}
    save(FROZEN,report)
    return report


def predictions(block,report,props):
    packet={'ids':block['ids'],'groups':block['groups']}
    for t in props:
        q=report['targets'][t]['effective']
        p,pred,route=apply(block,t,q)
        packet.update({t+'_llmprop':p[:,0],t+'_router':pred,t+'_routes':route,
                       t+'_fixed':p[:,q['fixed_index']],t+'_average':p.mean(axis=1)})
    return packet


def score(packet,y,props):
    output={}
    for t in props:
        y0=y[t]; base=packet[t+'_llmprop']; pred=packet[t+'_router']; g=packet['groups']
        s=paired_summary(y0,base,pred,g,t)
        s['gain_percent']=100*s['mean_loss_reduction']/s['baseline_loss'] if s['baseline_loss']>0 else None
        s['routes']={EXPERTS[i]:int((packet[t+'_routes']==i).sum()) for i in range(len(EXPERTS))}
        s['comparators']={}
        for k in ('fixed','average'):
            ref=packet[t+'_'+k]
            delta=loss(y0,ref,t)-loss(y0,pred,t)
            s['comparators'][k]={'loss':float(loss(y0,ref,t).mean()),
                                 'router_loss_reduction':float(delta.mean()),
                                 'interval':limits(delta,g),'auc':auc(y0,ref) if t=='is_gap_direct' else None}
        output[t]=s
    return output


def show(policy,results):
    print(f"Validation: {policy['validation_rows']} | guard, composition-disjoint from validation: {policy['guard_rows']}")
    for t,item in policy['targets'].items():
        q=item['effective']; candidate=item['nominated']; s=item['guard']
        print(t,EXPERTS[q['expert_index']],q['kind'],
              '| nomination:',EXPERTS[candidate['expert_index']],candidate['kind'],
              '| guard changed / improved / worsened:',s['changed'],s['improved'],s['worsened'],
              '| veto:',','.join(item['veto']) or '-')
    if results is None:
        return
    print('\nHistorical diagnostic only (not independent confirmation)')
    print('cohort / target                         LLM        fixed      average    router     changed / improved / worsened')
    for name,cohort in results['cohorts'].items():
        for t,r in cohort.items():
            print(f"{name+'/'+t:39} {r['baseline_loss']:10.5f} {r['comparators']['fixed']['loss']:10.5f} "
                  f"{r['comparators']['average']['loss']:10.5f} {r['candidate_loss']:10.5f} "
                  f"{r['changed']:5} / {r['improved']:5} / {r['worsened']:5}")


def historical():
    datasets,old_lock,load,pins=source_inputs()
    policy=freeze(datasets,load,pins)
    signature=sha(FROZEN)
    if HISTORY.exists():
        results=read(HISTORY)
        if results['policy_sha256']!=signature:
            raise ValueError('Historical report belongs to a different policy.')
        show(policy,results)
        return
    locked={}
    for n,spec in old_lock['cohorts'].items():
        block=load(n)
        p=predictions(block,policy,spec['properties'])
        path=OUT/'historical_predictions'/(n+'.npz')
        commit_npz(path,signature,**p)
        locked[n]=sha(path)
    save(OUT/'historical_prediction_lock.json',{'policy_sha256':signature,'predictions':locked})
    result={}
    for n,spec in old_lock['cohorts'].items():
        path=OUT/'historical_predictions'/(n+'.npz')
        if sha(path)!=locked[n] or sha(spec['labels'])!=spec['label_sha256']:
            raise ValueError('Frozen historical artifact changed.')
        packet=checked_npz(path,signature)
        result[n]=score(packet,targets(spec['labels'],packet['ids'],spec['properties']),spec['properties'])
    results={'status':'historical_diagnostic_not_confirmation','policy_sha256':signature,
             'interval_scope':'pointwise 95% composition-cluster intervals; descriptive only','cohorts':result}
    save(HISTORY,results)
    show(policy,results)
    print(HISTORY)


def blind_packet(path):
    required={'ids','groups','calibration_evidence'}
    for t in TARGETS:
        required.update(t+s for s in ('_raw','_heads','_confidence','_support'))
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=required:
            raise ValueError('Blind NPZ must contain only the expert packet fields, no targets.')
        b={k:z[k] for k in z.files}
    n=len(b['ids'])
    if n<2 or b['ids'].shape!=(n,) or b['ids'].dtype.kind!='U' or len(set(b['ids']))!=n:
        raise ValueError('Require unique string IDs in a blind packet.')
    if b['groups'].shape!=(n,) or b['groups'].dtype.kind!='U' or any(not s.strip() for s in b['groups']):
        raise ValueError('Invalid composition groups.')
    if any(not i.strip() or i.strip()!=i for i in b['ids']):
        raise ValueError('Malformed material ID.')
    if b['calibration_evidence'].shape!=(n,4):
        raise ValueError('Volume calibration evidence shape differs.')
    for t in TARGETS:
        if (b[t+'_raw'].shape!=(n,6) or b[t+'_confidence'].shape!=(n,6,5) or b[t+'_support'].shape!=(n,8)
                or b[t+'_heads'].shape!=(n,4,6 if t=='volume' else 4)):
            raise ValueError('Frozen expert schema differs: '+t)
    if any(not np.isfinite(v).all() for k,v in b.items() if k not in ('ids','groups')):
        raise ValueError('Invalid numeric blind features.')
    return b


def freeze_external(packet,source):
    """Register and lock an external candidate; do not certify novelty by ID alone."""
    policy=read(FROZEN)
    verify(policy['sources'])
    manifest=read(source)
    if manifest.get('packet_sha256')!=sha(packet) or manifest.get('policy_sha256')!=sha(FROZEN):
        raise ValueError('External source receipt must bind the packet to this policy.')
    if not isinstance(manifest.get('source_release'),str) or not manifest['source_release'].strip():
        raise ValueError('Specify the source and release in the source receipt.')
    if manifest.get('expert_order')!=list(EXPERTS):
        raise ValueError('Frozen expert order mismatch.')
    ext=OUT/'external'
    if (ext/'prediction_lock.json').exists():
        raise ValueError('External predictions already locked; no second registration.')
    block=blind_packet(packet)
    candidates=set(block['ids'])
    m=read(DATA)['datasets']
    for name,spec in m.items():
        if sha(spec['packet_path'])!=spec['packet_sha256']:
            raise ValueError('Canonical packet changed: '+name)
        with Path(spec['packet_path']).open(encoding='utf-8') as f:
            if any(json.loads(line)['material_id'] in candidates for line in f):
                raise ValueError('Candidate overlaps a known TRAIN/development/evaluation ID.')
    ctx=key({'policy':sha(FROZEN),'packet':sha(packet),'receipt':sha(source)})
    pred=ext/'predictions.npz'
    commit_npz(pred,ctx,**predictions(block,policy,TARGETS))
    save(ext/'prediction_lock.json',{'context':ctx,'prediction_sha256':sha(pred),'policy_sha256':sha(FROZEN),
         'source_receipt_sha256':sha(source),'source_release':manifest['source_release'],'rows':len(block['ids']),
         'status':'external_candidate_independence_not_certified'})
    print('Predictions locked before target access:',pred)


def score_external(path):
    ext=OUT/'external'
    lock=read(ext/'prediction_lock.json')
    dest=ext/'evaluation.json'
    if dest.exists():
        raise ValueError('External packet already scored; no replacement evaluation.')
    pred=ext/'predictions.npz'
    if sha(pred)!=lock['prediction_sha256'] or sha(FROZEN)!=lock['policy_sha256']:
        raise ValueError('External predictions or policy changed.')
    marker=ext/'labels_opened.json'
    state={'lock_sha256':sha(ext/'prediction_lock.json'),'labels_sha256':sha(path)}
    if marker.exists() and read(marker)!=state:
        raise ValueError('This prediction lock is bound to another label file.')
    save(marker,state)
    packet=checked_npz(pred,lock['context'])
    values=score(packet,targets(path,packet['ids'],TARGETS),TARGETS)
    save(dest,{'lock':lock,'results':values,'labels_sha256':state['labels_sha256'],
               'claim':'External candidate only. Review exposure and structure audit before calling it independent.'})
    print(dest)


def main():
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest='phase')
    subs.add_parser('historical')
    p=subs.add_parser('predict-external')
    p.add_argument('--packet',required=True,type=Path)
    p.add_argument('--source',required=True,type=Path)
    p=subs.add_parser('score-external')
    p.add_argument('--labels',required=True,type=Path)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'run.lock'),timeout=0), threadpool_limits(limits=4):
        if args.phase=='predict-external':
            freeze_external(args.packet,args.source)
        elif args.phase=='score-external':
            score_external(args.labels)
        else:
            historical()


if __name__=='__main__':
    main()
