"""Read-only audit of the registered AFLOW comparison; no inference or requests."""
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

import aflow_llmprop_router_confirmation as study
import aflow_rest_outcome as original
import aflow_router_selective_blend as blend
from v9_pure_equal_router.common import TARGETS, checked_npz, key, read, sha, verify


def same(a,b,name):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10,err_msg=name)


def main():
    proto = read(study.PROTOCOL)
    verify(proto['sources'])
    plan = read(study.PLAN)['cohorts']
    groups = {role:{x['source_group'] for x in rows} for role,rows in plan.items()}
    assert not groups['final'] & (groups['guard'] | groups['validation'])
    assert len({x['packet']['material_id'] for rows in plan.values() for x in rows})==300
    assert not any((study.SOURCE/f).exists() for f in original.FINAL_MARKERS)
    policy_lock, pred_lock = read(study.POLICY_LOCK), read(study.PREDICT_LOCK)
    verify(policy_lock['artifacts'])
    verify(pred_lock['artifacts'])
    assert policy_lock['protocol_sha256']==sha(study.PROTOCOL) and pred_lock['final_targets_opened'] is False
    marker = read(study.LABEL_GATE)
    assert marker['prediction_lock_sha256']==sha(study.PREDICT_LOCK) and marker['policy_refit_allowed'] is False
    pred = checked_npz(study.PREDICT,pred_lock['context'])
    final = plan['final']
    assert pred['ids'].tolist()==[x['packet']['material_id'] for x in final]
    assert pred['groups'].tolist()==[x['source_group'] for x in final]
    packet_file = study.OUT/'inference/final.npz'
    packet = checked_npz(packet_file,read(str(packet_file)+'.json')['context'])
    assert np.array_equal(packet['ids'],pred['ids'])
    policies = joblib.load(study.POLICY)
    # Re-run routing using the frozen expert packet only, before reading target values.
    for t in TARGETS:
        if t=='is_gap_direct':
            p,r,w,_=study.electronic.predict(policies[t],packet,t)
            same(w,pred[t+'_weights'],t+' weights')
            baseline=p[:,0]
        else:
            values,_=blend.predict(blend.block_for(packet,t),t,policies[t])
            baseline,r=values[:,0],values[:,-1]
        same(baseline,pred[t+'_llmprop'],t+' baseline')
        same(r,pred[t+'_router'],t+' label-free routing')
    metrics = read(study.EVALUATION)
    assert metrics['protocol_sha256']==sha(study.PROTOCOL)
    assert metrics['prediction_lock_sha256']==sha(study.PREDICT_LOCK)
    verify(metrics['target_checkpoints'])
    labels = []
    for x,mid in zip(final,pred['ids']):
        f = study.OUT/'sealed_targets/final'/(mid.split(':',1)[1]+'.json')
        assert str(f) in metrics['target_checkpoints']
        row=read(f)
        assert row['context']==key([sha(study.LABEL_GATE),x['entry'],mid,x['geometry_key']])
        assert row['target_key']==key(row['targets'])
        labels.append(row['targets'])
    assert len(labels)==len(metrics['target_checkpoints'])==180
    for t in TARGETS:
        y = np.array([x[t] for x in labels],float)
        keep = np.isfinite(y)
        result=metrics['targets'][t]
        assert result['n']==int(keep.sum())
        if t=='is_gap_direct':
            c = Counter(y[keep].astype(int))
            assert result['class_counts']=={'direct':c[1],'indirect':c[0]}
            if min(c[0],c[1])<study.MIN_CLASS:
                assert result['status']=='insufficient_classes'
                continue
        for model in ('llmprop','router'):
            z=pred[t+'_'+model][keep]
            a=y[keep]
            if t=='is_gap_direct':
                same(roc_auc_score(a,z),result[model]['roc_auc'],t+' ROC-AUC')
                same(mean_squared_error(a,z),result[model]['brier'],t+' Brier')
            else:
                same(mean_absolute_error(a,z),result[model]['mae'],t+' MAE')
                same(mean_squared_error(a,z)**.5,result[model]['rmse'],t+' RMSE')
                same(r2_score(a,z),result[model]['r2'],t+' R²')
    print('Verified: immutable protocol, 180 paired rows, label-free routing, and independently recomputed metrics.')


if __name__=='__main__':
    main()
