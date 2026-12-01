"""New, separately registered AFLOW comparison: frozen RAG-Router vs LLM-Prop."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import aflow_rest_outcome as original
import aflow_rest_safe_router as archive
import aflow_router_selective_blend as blend
import aflow_router_mixture_study as mix
from final_v7_statistics import weighted_auc
from safe_router_followup import aflow_inference as inference, run
from safe_router_followup.policy import auc
from v10_final_internship_router.regime_router import policy as electronic
from v9_pure_equal_router.common import ROOT, TARGETS, checked_npz, commit_npz, key, read, save, sha, verify

SOURCE = archive.OUT
OUT = SOURCE/'llmprop_router_confirmation'
PROTOCOL = OUT/'protocol.json'
POLICY = OUT/'router_frozen.joblib'
POLICY_LOCK = OUT/'policy_lock.json'
PREDICT = OUT/'final_predictions.npz'
PREDICT_LOCK = OUT/'final_prediction_lock.json'
LABEL_GATE = OUT/'final_labels_opened.json'
PLAN = OUT/'cohorts_blind.json'
EVALUATION = OUT/'evaluation.json'
REG = run.REG/'policy_frozen.json'
ALPHA = .05/3
RESAMPLES = 10000
MIN_CLASS = 10


def config():
    if any((SOURCE/x).exists() for x in original.FINAL_MARKERS):
        raise ValueError('Cannot certify that the original AFLOW final labels are untouched.')
    pins = {**inference.pins(), **{str(p):sha(p) for p in
            (Path(archive.__file__).resolve(),ROOT/'run_aflow_rest_safe_router.ps1')}}
    plan = archive.read_plan(pins)
    if len(plan['cohorts']['final'])!=180:
        raise ValueError('Unexpected preselected AFLOW blind cohort size.')
    return plan,pins


def freeze(plan,pins):
    if POLICY_LOCK.exists():
        if read(POLICY_LOCK)['protocol_sha256']!=sha(PROTOCOL):
            raise ValueError('Frozen policy no longer matches the comparison protocol.')
        verify(read(POLICY_LOCK)['artifacts'])
        return
    if LABEL_GATE.exists() or PREDICT_LOCK.exists() or (OUT/'sealed_targets/final').exists():
        raise ValueError('Cannot fit a policy after the prediction or label gate.')
    datasets,reg,load,source_pins = run.source_inputs()
    verify({str(REG):reg['artifacts'][str(REG)]})
    analysis = read(blend.OUT/'development_evaluation.json')
    if analysis['protocol_sha256'] != sha(blend.OUT/'protocol.json') or analysis['final_targets_opened'] is not False:
        raise ValueError('The preceding development results were not frozen.')
    verify(read(blend.OUT/'protocol.json')['pins'])
    roles = ('validation','guard')
    raw_paths = [Path(__file__),Path(blend.__file__),Path(mix.__file__),Path(electronic.__file__),REG,
                 blend.OUT/'development_evaluation.json', SOURCE/'cohorts_blind.json',
                 SOURCE/archive.RECOVERY_V2, SOURCE/'development_labels_opened.json']
    for r in roles:
        raw_paths.extend((Path(datasets[r]['labels']),SOURCE/'inference'/f'{r}.npz'))
        raw_paths.extend(SOURCE/'sealed_targets'/r/(x['packet']['material_id'].split(':')[1]+'.json')
                         for x in plan['cohorts'][r])
    record = {
        'question':'Does the fixed RAG-Router pipeline reduce AFLOW prediction error relative to LLM-Prop?',
        'registration_scope':'After AFLOW development, before final inference and target access; separate from original three-comparator protocol.',
        'primary_comparator':'LLM-Prop official frozen weights, same masked query.',
        'target_policies':{
            'volume':'Previously evaluated selective blend; fit on all AFLOW development plus exposed historical development.',
            'band_gap':'Previously evaluated selective blend; same training restriction as volume.',
            'is_gap_direct':'Previously frozen historical regime router; no AFLOW threshold fit due to few direct cases.'},
        'primary_metrics':{'volume':'MAE','band_gap':'MAE','is_gap_direct':'ROC-AUC'},
        'binary_scope':'Positive-gap records with explicit direct/indirect labels; minimum 10 per class.',
        'final_rows':len(plan['cohorts']['final']),
        'scoring':'One-sided composition-cluster percentile bootstrap lower bound with Bonferroni across three targets; CI95 descriptive.',
        'alpha_family':.05, 'resamples':RESAMPLES, 'seed':627104,
        'sources':{**pins,**source_pins,**{str(p.resolve()):sha(p) for p in raw_paths}},
    }
    if PROTOCOL.exists() and read(PROTOCOL)!=record:
        raise ValueError('Registration changed; no policy will be replaced.')
    if not PROTOCOL.exists():
        save(PROTOCOL,record)
    print('[freeze] Primary comparator, policies, rows and statistics registered before final inference.',flush=True)
    dev = {r:original.sealed_development(r,plan,pins) for r in roles}
    policies = {}
    for t in ('volume','band_gap'):
        a = mix.join([blend.block_for(dev[r][0],t) for r in roles])
        y = np.concatenate([dev[r][1][t] for r in roles])
        h,yh = blend.history(t,datasets,reg,load)
        # No final rows or final outcomes influence the fitted parameters.
        policies[t] = blend.fit(a,y,h,yh,t)
        print('[freeze] Regression policy fitted on development only:',t,flush=True)
    policies['is_gap_direct'] = read(REG)['targets']['is_gap_direct']
    tmp = POLICY.with_suffix('.tmp')
    joblib.dump(policies,tmp,compress=3)
    tmp.replace(POLICY)
    verify(record['sources'])
    save(POLICY_LOCK,{'protocol_sha256':sha(PROTOCOL),'artifacts':{str(POLICY):sha(POLICY)}})


def predict_final(plan,pins):
    if PREDICT_LOCK.exists():
        verify(read(PREDICT_LOCK)['artifacts'])
        return
    if LABEL_GATE.exists() or (OUT/'sealed_targets/final').exists():
        raise ValueError('Cannot predict again after final labels have been opened.')
    data = (SOURCE/'cohorts_blind.json').read_bytes()
    if not PLAN.exists():
        tmp = PLAN.with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(PLAN)
    if PLAN.read_bytes()!=data:
        raise ValueError('Final input snapshot changed.')
    verify(read(POLICY_LOCK)['artifacts'])
    verify(read(PROTOCOL)['sources'])
    with patch.object(inference,'OUT',OUT):
        inference.make_packet('final',plan,pins)
        packet = inference.load_packet('final',pins)
    ids = [x['packet']['material_id'] for x in plan['cohorts']['final']]
    if packet['ids'].tolist()!=ids:
        raise ValueError('Final packet order differs from the registered cohort.')
    q = joblib.load(POLICY)
    pred = {'ids':packet['ids'],'groups':packet['groups']}
    for t in ('volume','band_gap'):
        values, switch = blend.predict(blend.block_for(packet,t),t,q[t])
        pred[t+'_llmprop'],pred[t+'_router'] = values[:,0],values[:,-1]
        pred[t+'_conditional'] = switch & (np.abs(values[:,-1]-values[:,-2])>1e-10)
    p, r, w, _ = electronic.predict(q['is_gap_direct'],packet,'is_gap_direct')
    pred['is_gap_direct_llmprop'],pred['is_gap_direct_router'] = p[:,0],r
    pred['is_gap_direct_conditional'] = np.abs(r-p[:,0])>1e-10
    pred['is_gap_direct_weights'] = w
    for field,v in pred.items():
        if field.endswith(('_llmprop','_router')) and not np.isfinite(v).all():
            raise ValueError('Nonfinite prediction: '+field)
    context = key([sha(PROTOCOL),sha(POLICY_LOCK),sha(OUT/'inference/final.npz')])
    commit_npz(PREDICT,context,**pred)
    files = (PROTOCOL,POLICY_LOCK,POLICY,PLAN,OUT/'inference/final.npz',PREDICT)
    save(PREDICT_LOCK,{'context':context,'artifacts':{str(p):sha(p) for p in files},
                       'final_targets_opened':False})
    print('[lock] Predictions for both models and all targets committed; labels not yet requested.',flush=True)


def paired_bootstrap(y,b,r,groups,classification):
    _, inv = np.unique(groups,return_inverse=True)
    k = int(inv.max())+1
    rng = np.random.default_rng(627104)
    mass = np.bincount(inv)
    delta = np.bincount(inv,weights=np.abs(y-b)-np.abs(y-r))
    out = []
    for begin in range(0,RESAMPLES,128):
        draw = rng.multinomial(k,np.full(k,1/k),size=min(128,RESAMPLES-begin))
        if classification:
            w = draw[:,inv]
            val = weighted_auc(y,r,w)-weighted_auc(y,b,w)
        else:
            val = (draw@delta)/(draw@mass)
        out.extend(val[np.isfinite(val)].tolist())
    if len(out)<.95*RESAMPLES:
        return None
    return {'ci95':np.quantile(out,[.025,.975]).tolist(),
            'adjusted_one_sided_lower_bound':float(np.quantile(out,ALPHA))}


def regression(y,p):
    e = y-p
    var = np.square(y-y.mean()).sum()
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.square(e).mean())),
            'medae':float(np.median(np.abs(e))),'r2':float(1.-np.square(e).sum()/var) if var else None}


def report(result):
    lines = ['# AFLOW dış testi: LLM-Prop ve RAG-Router','',
             'Bu ayrı karşılaştırma, AFLOW geliştirme sonuçlarından sonra ve 180 son test '
             'etiketi açılmadan önce kayda alındı. İki yöntem aynı maskeli kristal '
             'betimini kullandı. Son test etiketleri, tüm tahminler kilitlendikten sonra alındı. '
             'Önceki, ek karşılaştırmaları olan protokoldeki veto değişmedi.','',
             '| Hedef | N | Ölçüt | LLM-Prop | RAG-Router | Router lehine fark | %95 GA | Düzeltilmiş alt sınır |',
             '|---|---:|---|---:|---:|---:|---|---:|']
    for t,row in result['targets'].items():
        if row['status']!='scored':
            lines.append(f"| {t} | {row['n']} | Sınıf sayısı yetersiz | — | — | — | — | — |")
            continue
        m=row['metric']
        v=row['interval']
        interval=(f"[{v['ci95'][0]:.5f}, {v['ci95'][1]:.5f}]" if v else '—')
        bound=f"{v['adjusted_one_sided_lower_bound']:.5f}" if v else '—'
        lines.append(f"| {t} | {row['n']} | {m} | {row['llmprop'][m]:.5f} | "
                     f"{row['router'][m]:.5f} | {row['difference']:.5f} | {interval} | {bound} |")
    lines += ['', 'Üstünlük yalnız üç hedef için düzeltilmiş alt sınır sıfırın üzerindeyse '
              'ilgili hedefte desteklenir. R², RMSE, MedAE, Brier ve müdahale sayıları JSON dosyasındadır.',
              'Direct/Indirect yalnız pozitif bant aralığı ve açık tür etiketi bulunan kristalleri kapsar. '
              'Bileşim bazlı yapısal ayrıklık denetimi kayıtlı kaynaklarla sınırlıdır.','']
    path=OUT/'DANISMAN_AFLOW_SONUCU.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines),encoding='utf-8')
    tmp.replace(path)
    print(path,flush=True)


def score_final(plan):
    lock = read(PREDICT_LOCK)
    verify(lock['artifacts'])
    if lock['final_targets_opened'] is not False:
        raise ValueError('Prediction lock was not established blind.')
    final = plan['cohorts']['final']
    p = checked_npz(PREDICT,lock['context'])
    if p['ids'].tolist() != [x['packet']['material_id'] for x in final]:
        raise ValueError('Prediction IDs do not match the final cohort.')
    marker={'prediction_lock_sha256':sha(PREDICT_LOCK),'policy_refit_allowed':False,
            'scope':'llmprop_router_confirmation only'}
    if LABEL_GATE.exists():
        if read(LABEL_GATE)!=marker:
            raise ValueError('Final label gate does not match the prediction lock.')
    else:
        save(LABEL_GATE,marker)
    with patch.object(archive,'OUT',OUT):
        labels=archive.fetch_labels('final',final,sha(LABEL_GATE))
    result = {}
    for t in TARGETS:
        y=np.array([labels[mid][t] for mid in p['ids']],float)
        binary = t=='is_gap_direct'
        keep = np.isfinite(y)
        if not binary and not keep.all():
            raise ValueError('A registered continuous label is missing.')
        if binary:
            counts={'direct':int(np.count_nonzero(y==1)),'indirect':int(np.count_nonzero(y==0))}
            if min(counts.values())<MIN_CLASS:
                result[t]={'status':'insufficient_classes','n':int(keep.sum()),'class_counts':counts}
                continue
        y,b,r = y[keep],p[t+'_llmprop'][keep],p[t+'_router'][keep]
        if binary:
            bm={'roc_auc':auc(y,b),'brier':float(np.mean((y-b)**2))}
            rm={'roc_auc':auc(y,r),'brier':float(np.mean((y-r)**2))}
            metric='roc_auc'
            delta=rm[metric]-bm[metric]
        else:
            bm,rm=regression(y,b),regression(y,r)
            metric='mae'
            delta=bm[metric]-rm[metric]
        ci=paired_bootstrap(y,b,r,p['groups'][keep],binary)
        result[t]={'status':'scored','n':len(y),'metric':metric,'llmprop':bm,'router':rm,
                   'difference':delta,'interval':ci,'conditional_rows':int(p[t+'_conditional'][keep].sum()),
                   'changed_from_llmprop':int(np.count_nonzero(np.abs(b-r)>1e-10)),
                   'gain_percent':100*delta/bm['mae'] if not binary and bm['mae']>0 else None,
                   'superiority_supported':bool(ci and ci['adjusted_one_sided_lower_bound']>0)}
        if binary:
            result[t]['class_counts']=counts
    value={'protocol_sha256':sha(PROTOCOL),'prediction_lock_sha256':sha(PREDICT_LOCK),
           'target_checkpoints':{str(p):sha(p) for p in sorted((OUT/'sealed_targets/final').glob('*.json'))},
           'targets':result}
    save(EVALUATION,value)
    report(value)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('all','freeze','predict','score'),default='all',nargs='?')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with (FileLock(str(archive.PRIOR/'study.lock'),timeout=0),
          FileLock(str(SOURCE/'study.lock'),timeout=0),
          FileLock(str(OUT/'study.lock'),timeout=0),threadpool_limits(limits=4)):
        plan,pins=config()
        if args.phase in ('all','freeze'):
            freeze(plan,pins)
        if args.phase in ('all','predict'):
            predict_final(plan,pins)
        if args.phase in ('all','score'):
            if EVALUATION.exists():
                value=read(EVALUATION)
                if value['prediction_lock_sha256']!=sha(PREDICT_LOCK) or value['protocol_sha256']!=sha(PROTOCOL):
                    raise ValueError('Evaluation provenance changed.')
                verify(value['target_checkpoints'])
                report(value)
            else:
                score_final(plan)


if __name__=='__main__':
    try:
        main()
    except archive.ArchiveUnavailable as exc:
        print('[AFLOW transport paused]',exc,flush=True,file=sys.stderr)
        raise SystemExit(75)
