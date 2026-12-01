"""Replay the original V10 band-gap rule on saved AFLOW packets only."""
from collections import Counter
from contextlib import closing
import json
import sqlite3

import numpy as np

from v9_pure_equal_router.common import EXPERTS, ROOT, checked_npz, read, save, sha, verify
from v10_final_internship_router.regime_router.policy import predict

AFLOW = ROOT/'safe_router_followup/aflow_rest_study/llmprop_router_confirmation'
REGIME = ROOT/'v10_final_internship_router/regime_router/artifacts'
TRAIN_AUDIT = ROOT/'results/real_research/fair_router_v6/selected_structure_audit.sqlite3'
NORMALIZER = ROOT/'results/real_research/textedge_public/normalization_frozen.json'


def main():
    v10_lock = read(REGIME/'all_predictions_frozen.json')
    original_policy = REGIME/'policy_frozen.json'
    verify({str(original_policy):v10_lock['artifacts'][str(original_policy)]})
    q = read(original_policy)['targets']['band_gap']
    lock_path = AFLOW/'final_prediction_lock.json'
    lock = read(lock_path)
    verify(lock['artifacts'])
    evaluation = AFLOW/'evaluation.json'
    evidence = read(evaluation)
    if (evidence['prediction_lock_sha256']!=sha(lock_path)
            or evidence['protocol_sha256']!=sha(AFLOW/'protocol.json')):
        raise ValueError('AFLOW evaluation does not match the frozen run.')
    verify(evidence['target_checkpoints'])
    saved = checked_npz(AFLOW/'final_predictions.npz',lock['context'])
    path = AFLOW/'inference/final.npz'
    packet = checked_npz(path,read(str(path)+'.json')['context'])
    rows = read(AFLOW/'cohorts_blind.json')['cohorts']['final']
    ids = saved['ids'].tolist()
    if ids!=packet['ids'].tolist() or ids!=[r['packet']['material_id'] for r in rows]:
        raise ValueError('AFLOW material IDs are not aligned.')
    y = np.array([read(AFLOW/'sealed_targets/final'/(i.split(':',1)[1]+'.json'))['targets']['band_gap']
                  for i in ids])
    with closing(sqlite3.connect(TRAIN_AUDIT.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        train = {g for (g,) in db.execute("select distinct comp from structures where owner='v6_train'")}
    unseen = np.array([r['source_group'] not in train for r in rows])
    heads,original,weights,routes = predict(q,packet,'band_gap')
    baseline = saved['band_gap_llmprop']
    blend = saved['band_gap_router']
    np.testing.assert_allclose(heads[:,0],baseline,rtol=0,atol=1e-12)
    raw = {r['material_id']:r['raw_prediction'] for r in
           map(json.loads,(AFLOW/'inference/baseline_refresh/final/band_gap.jsonl')
               .read_text(encoding='utf-8').splitlines())}
    logits = np.array([raw[i] for i in ids])
    norm = read(NORMALIZER)['normalizers']['band_gap']
    np.testing.assert_allclose(logits*norm['scale']+norm['offset'],baseline,rtol=0,atol=1e-12)
    pos = y>0
    shift = np.isin(packet['regimes'],[2,3,5]) | (packet['band_gap_support'][:,::2].max(axis=1)<q['overlap_cut'])
    if np.any(weights[:,5]>0) or np.any(weights[shift,0]>0):
        raise ValueError('Unexpected arm in frozen V10 band-gap routing.')
    slices = {}
    for name,m in [('all',np.ones(len(y),bool)),('zero',~pos),('positive',pos),
                   ('formula_absent',unseen),('formula_absent_positive',unseen&pos),
                   ('standard_rule',~shift),('shifted_rule',shift)]:
        maes = {e:float(np.abs(y[m]-a[m]).mean()) for e,a in {
                **dict(zip(EXPERTS,heads.T)), 'v10_router':original,
                'aflow_selective_blend':blend}.items()} if m.any() else {}
        slices[name] = {'n':int(m.sum()),'mae':maes}
    output = {'scope':'Post-hoc replay of the unchanged V10 policy on an already scored AFLOW cohort.',
              'policy_sha256':sha(original_policy),'aflow_evaluation_sha256':sha(evaluation),
              'prediction_lock_sha256':sha(lock_path),
              'policy':{k:q[k] for k in ('cut','overlap_cut','k','temp','heads')},
              'routing':{'dominant':{e:int((routes==i).sum()) for i,e in enumerate(EXPERTS)},
                         'positive_weight':{e:int((weights[:,i]>0).sum()) for i,e in enumerate(EXPERTS)},
                         'mean_weight':dict(zip(EXPERTS,map(float,weights.mean(axis=0)))),
                         'llmprop_fallback':int((weights[:,0]>0).sum())},
              'baseline':{'scale':norm['scale'],'offset':norm['offset'],'raw_max':float(logits.max()),
                          'positive_below_point_two':int((baseline[pos]<.2).sum()),
                          'positive_true_mean':float(y[pos].mean()),
                          'positive_pred_mean':float(baseline[pos].mean()),
                          'positive_pred_median':float(np.median(baseline[pos])),
                          'zero_predictor_mae':float(y.mean())},
              'slices':slices}
    target = AFLOW/'frozen_v10_band_gap_audit.json'
    save(target,output)
    print(target)
    for n,s in slices.items():
        print(n,s)
    print('routing',output['routing'])
    print('baseline',output['baseline'])


if __name__=='__main__':
    main()
