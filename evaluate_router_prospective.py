"""Predict, lock, and score the new AFLOW band-gap cohort in that order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import aflow_rest_safe_router as archive
import router_transfer_benchmark as tr
from register_router_prospective import OUT, QUOTA
from safe_router_followup import aflow_inference as inference
from v9_pure_equal_router.common import ROOT, checked_npz, commit_npz, key, read, save, sha, verify


def context():
    status=read(OUT/'registration_status.json')
    if status['status']!='policy_and_candidate_order_frozen':raise ValueError('No eligible registered policy.')
    verify(status['artifacts'])
    registration=read(OUT/'protocol.json')
    verify(registration['code_pins'])
    file=OUT/'cohorts_blind.json'
    if not file.is_file():
        raise ValueError('Input screening is incomplete; no predictions or labels were opened.')
    plan=read(file)
    rows=plan['cohorts']['final']
    if (plan['screening_sha256']!=sha(OUT/'input_screen_started.json')
            or plan['cohorts_key']!=key(plan['cohorts'])
            or len(set(r['mid'] for r in rows))!=len(rows)
            or any(sum(r['stratum']==k for r in rows)!=v for k,v in QUOTA.items())
            or set(r['source_group'] for r in rows)&set(read(OUT/'candidate_plan.json')['development_compositions'])):
        raise ValueError('Cohort violates registered eligibility.')
    pins={**inference.pins(),**registration['code_pins'],
          str(Path(__file__).resolve()):sha(__file__),
          str(OUT/'registration_status.json'):sha(OUT/'registration_status.json'),
          str(file):sha(file)}
    mark=OUT/'prediction_protocol.json'
    if mark.exists() and read(mark)!=pins:raise ValueError('Prediction protocol changed.')
    if not mark.exists():
        if (OUT/'final_labels_opened.json').exists():raise ValueError('Label access occurred before prediction registration.')
        save(mark,pins)
    return plan,pins,key(pins)


def predict(plan,pins,stamp):
    f=OUT/'final_prediction_lock.json'
    if f.exists():
        if read(f)['context']!=stamp:raise ValueError('Prediction lock context changed.')
        verify(read(f)['artifacts'])
        return
    if (OUT/'final_labels_opened.json').exists():raise ValueError('Refusing to predict after label access.')
    model=joblib.load(OUT/'frozen_router.joblib')
    if model['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Router policy receipt mismatch.')
    with patch.object(inference,'OUT',OUT):
        inference.make_packet('final',plan,pins)
        packet=inference.load_packet('final',pins)
    rows=plan['cohorts']['final']
    if packet['ids'].tolist()!=[r['mid'] for r in rows]:
        raise ValueError('Prospective prediction IDs differ from the input lock.')
    t='band_gap'
    inputs={'ids':packet['ids'],'groups':packet['groups'],'p':tr.matrix(packet,t,tr.COLS[t]),
            'f':packet['features'],'conf':packet[t+'_confidence'][:,1:5],
            'support':packet[t+'_support'].reshape(len(rows),4,2),'regimes':packet['regimes'],
            'calibration':np.zeros((len(rows),4))}
    cmp,choices=tr.forecasts(inputs,model['policy'])
    p,route=choices[tuple(model['selection'])]
    if not np.isfinite(np.column_stack((cmp,p))).all():raise ValueError('Invalid final predictions.')
    path=OUT/'final_predictions.npz'
    commit_npz(path,stamp,ids=inputs['ids'],groups=inputs['groups'],routes=route,
               llmprop=cmp[:,0],static=cmp[:,3],router=p,
               strata=np.array([r['stratum'] for r in rows]))
    arts=(path,OUT/'inference/final.npz',OUT/'frozen_router.joblib',OUT/'prediction_protocol.json')
    save(f,{'context':stamp,'artifacts':{str(a):sha(a) for a in arts},'labels_opened':False})
    print('[prospective] All three predictors locked; no labels requested.',flush=True)


def labels(rows,marker):
    signature=sha(marker);ys=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,r in enumerate(rows,1):
            mid,entry=r['mid'],r['entry']
            path=OUT/'sealed_targets'/f"{mid.split(':',1)[1]}.json"
            context=key([signature,mid,entry,r['geometry_key']])
            if path.exists():
                z=read(path)
                if z['context']!=context or z['content_sha256']!=key(z['band_gap']):
                    raise ValueError('Label checkpoint context changed.')
                y=z['band_gap']
            else:
                if archive.input_entry(entry)!=mid or key(archive.input_geometry(entry,mid,pool))!=r['geometry_key']:
                    raise ValueError('Archive entry identity/geometry changed after freezing.')
                y=float(archive.request(tuple(entry.split('/')),'Egap'))
                if not math.isfinite(y) or y<0:raise ValueError('Invalid official AFLOW band gap.')
                save(path,{'context':context,'band_gap':y,'content_sha256':key(y)})
            ys.append(y)
            if i==1 or i%20==0:print(f'[score] {i}/{len(rows)} verified labels',flush=True)
    return np.asarray(ys)


def compare(y,p,groups):
    _,i=np.unique(groups,return_inverse=True)
    n=int(i.max())+1
    sizes=np.bincount(i)
    er=abs(y-p['router'])
    rng=np.random.default_rng(929057)
    draws=rng.integers(0,n,size=(10000,n))
    denominator=sizes[draws].sum(axis=1)
    out={}
    for k in ('llmprop','static'):
        delta=abs(y-p[k])-er
        sums=np.bincount(i,weights=delta)
        boot=sums[draws].sum(axis=1)/denominator
        lo,hi=np.quantile(boot,[.025,.975])
        out[k]={'baseline_mae':float(np.mean(abs(y-p[k]))),'router_mae':float(er.mean()),
                'paired_difference':float(delta.mean()),'ci95':[float(lo),float(hi)],
                'adjusted_lower_bound':float(lo),'superiority_supported':bool(lo>0)}
    return out


def score(plan,stamp):
    lock_path=OUT/'final_prediction_lock.json'
    lock=read(lock_path)
    if lock['context']!=stamp or lock['labels_opened'] is not False:raise ValueError('No valid blind prediction lock.')
    verify(lock['artifacts'])
    result=OUT/'evaluation.json'
    if result.exists():
        if read(result)['prediction_lock_sha256']!=sha(lock_path):raise ValueError('Scoring provenance changed.')
        verify(read(result)['target_checkpoints'])
        print(result,flush=True)
        return
    p=checked_npz(OUT/'final_predictions.npz',stamp)
    rows=plan['cohorts']['final']
    if p['ids'].tolist()!=[r['mid'] for r in rows]:raise ValueError('Final label alignment failure.')
    marker=OUT/'final_labels_opened.json'
    access={'prediction_lock_sha256':sha(lock_path),'refit_allowed':False}
    if marker.exists() and read(marker)!=access:raise ValueError('Label access marker changed.')
    if not marker.exists():save(marker,access)
    y=labels(rows,marker)
    q=compare(y,p,p['groups'])
    out={**access,'n':len(y),'paired_comparisons':q,
         'beats_both':all(c['superiority_supported'] for c in q.values()),
         'adjusted_crystals':int((p['routes']>=0).sum()),
         'strata':{s:{k:float(np.mean(abs(y[p['strata']==s]-p[k][p['strata']==s])))
                     for k in ('llmprop','static','router')} for s in QUOTA},
         'target_checkpoints':{str(f):sha(f) for f in (OUT/'sealed_targets').glob('*.json')}}
    save(result,out)
    print(result,q,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('predict','score','all'))
    q=ap.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with (FileLock(str(OUT/'run.lock'),timeout=0),threadpool_limits(limits=4)):
        plan,pins,stamp=context()
        if q.phase in ('all','predict'):predict(plan,pins,stamp)
        if q.phase in ('all','score'):score(plan,stamp)


if __name__=='__main__':
    try:
        main()
    except archive.ArchiveUnavailable as exc:
        print('[AFLOW transport paused]',exc,flush=True,file=sys.stderr)
        raise SystemExit(75)
