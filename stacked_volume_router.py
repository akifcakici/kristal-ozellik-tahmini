"""Version 3: cross-fitted semantic/graph/HyDE stacking; v2 caches are immutable.

Existing v2 tests have been inspected and are regression comparisons. Only the
new input-selected stress cohort is a fresh test. No test error selects a cohort
or a hyperparameter; the historical 248.04 MAE is never an optimization target.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,os,shutil
import joblib,numpy as np,pandas as pd
from filelock import FileLock
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor,Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm
import semantic_volume_experiment as v2
from textedge_router.common import ROOT,PROPERTIES,read_rows,read_json,write_json,write_csv,sha256,numeric
from textedge_router.metrics import paired_report
from textedge_router.structured_predictor import features as composition_features

SOURCE=v2.OUT
OUT=ROOT/'results/real_research/semantic_v3'
STRESS=OUT/'high_volume_assets'
SCHEMA='semantic-graph-hyde-stacked-v3.1'

def _json(path,value):
    temporary=Path(str(path)+'.tmp');write_json(temporary,value);temporary.replace(path)
    return value

def _npz(path,**values):
    temporary=Path(str(path)+'.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**values)
    temporary.replace(path)

def _dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(str(path)+'.tmp');joblib.dump(value,temporary);temporary.replace(path)

def _digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

@contextmanager
def _asset_root(directory):
    previous=v2.OUT;v2.OUT=directory
    try:yield
    finally:v2.OUT=previous

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    from semantic_sample_audit import prepare_high_volume_proxy
    selector=prepare_high_volume_proxy(STRESS)
    protocol={'schema':SCHEMA,'synthetic':False,'source_cache':str(SOURCE),
        'fit_labels':'validation only, five-fold out-of-fold model selection',
        'guard_role':'diagnostic only; never used to select another candidate',
        'v2_test_roles':'test, confirmation and composition_ood are previously inspected regression cohorts',
        'fresh_test':'input-selected composition-disjoint high-volume proxy; no test-error matching',
        'fresh_selection_sha256':sha256(STRESS/'selection.json'),
        'source_protocol_sha256':sha256(SOURCE/'protocol.json'),
        'source_train_sha256':sha256(v2.DATA/'train.csv'),
        'volume_target_gain_percent':6.87,'historical_volume_mae_reference':248.04,
        'historical_router_mae_reference':231.01,'historical_sample_recovered':False,
        'qwen_use':'valid/correct/hypothesis presence are learned reliability features, not hard vetoes',
        'other_targets':'same frozen band-gap baseline and 50/50 direct ensemble',
        'similarity_floors':[-1.,.35,.55,.70],'coverage_requirement':'coverage reported, never fabricated'}
    path=OUT/'protocol.json'
    if path.exists():
        if read_json(path)!=protocol:raise ValueError('v3 protocol changed; preserve this run and use a new version')
    else:_json(path,protocol)
    return protocol

def _existing_arrays(split,directory):
    required=[directory/f'{split}_blind.csv',directory/f'llmprop_{split}.csv',
        directory/f'{split}_retrieval.npz',directory/f'{split}_residual.npz',
        directory/f'{split}_dense.npy',directory/f'qwen_{split}_decisions.json']
    for path in required:
        if not path.exists():raise FileNotFoundError('Required genuine cache: '+str(path))
    return required

def meta_features(split,directory=SOURCE):
    paths=_existing_arrays(split,directory)
    signature={'schema':SCHEMA,'files':{str(p.relative_to(ROOT)):sha256(p) for p in paths}}
    name=split if directory==SOURCE else 'fresh_stress'
    target=OUT/f'{name}_meta.npz';manifest=OUT/f'{name}_meta.json'
    if target.exists() and manifest.exists():
        old=read_json(manifest)
        if old['signature']!=signature or old['sha256']!=sha256(target):raise ValueError('Stack feature cache changed: '+name)
        data=np.load(target)
        print('[cache] v3 meta features:',name,flush=True)
        return data['X'],data['nearest'],data['names'].tolist(),data['material_ids'].astype(str)
    frame=read_rows(paths[0]);baseframe=pd.read_csv(paths[1])
    if baseframe.material_id.tolist()!=frame.material_id.tolist():raise ValueError('Cache material-ID order mismatch')
    base=baseframe.prediction_volume.to_numpy(dtype=float)
    retrieval=dict(np.load(paths[2]));residual=dict(np.load(paths[3]));dense=np.load(paths[4])
    qwen=read_json(paths[5]);parts=[];names=[]
    def add(name,array):
        array=np.asarray(array,dtype=float)
        if array.ndim==1:array=array[:,None]
        if len(array)!=len(frame):raise ValueError('Feature row mismatch: '+name)
        parts.append(array);names.extend([name] if array.shape[1]==1 else [f'{name}_{i}' for i in range(array.shape[1])])
    add('structure',v2.structural(frame,base));add('base_scaled',base/500.)
    for knot in (.25,.5,1.,2.,4.):add('base_hinge_'+str(knot),np.maximum(0,base/500.-knot))
    add('composition',composition_features(frame))
    add('embedding',dense)
    nearest=np.asarray(retrieval['nearest'],dtype=float);add('semantic_similarity',nearest)
    decisions=[qwen[mid] for mid in frame.material_id]
    if any(d.get('synthetic') is not False or d.get('model')!='qwen3:4b' for d in decisions):
        raise ValueError('Real qwen3:4b decisions are required')
    add('qwen_valid',[d['valid'] for d in decisions]);add('qwen_correction_vote',[d['correct'] for d in decisions])
    add('qwen_hyde_present',[bool(d.get('hypothesis','').strip()) for d in decisions])
    keys=[k for k in retrieval if k.startswith('g')]
    groups={'vector':[k for k in keys if k.startswith('g0.0_h0.0_')],
        'graph':[k for k in keys if k.startswith('g1.0_')],
        'hybrid':[k for k in keys if k.startswith(('g0.25_','g0.5_','g0.75_'))],
        'hyde':[k for k in keys if not k.startswith('g1.0_') and ('_h0.25_' in k or '_h0.5_' in k)]}
    medians=[]
    for group,columns in groups.items():
        if not columns:raise ValueError('Missing cached expert family: '+group)
        matrix=np.column_stack([retrieval[k] for k in sorted(columns)])
        if not np.isfinite(matrix).all():raise ValueError('Incomplete real neighbor predictions: '+group)
        median=np.median(matrix,axis=1);medians.append(median)
        add(group+'_residual',(median-base)/500.)
        add(group+'_spread',(np.quantile(matrix,.75,axis=1)-np.quantile(matrix,.25,axis=1))/500.)
        # Preserve the k-dependent alternatives rather than forcing one k globally.
        for k in (1,4,8,16,32):
            chosen=[c for c in columns if f'_k{k}_' in c]
            add(group+'_k'+str(k),(np.median(np.column_stack([retrieval[c] for c in chosen]),axis=1)-base)/500.)
    add('expert_disagreement',np.std(np.column_stack(medians),axis=1)/500.)
    for key in sorted(residual):add('trained_'+key,np.clip((residual[key]-base)/500.,-20,20))
    for semantic,label in ((True,'semantic'),(False,'structured')):
        values=[residual[k] for k in residual if f'semantic{semantic}' in k]
        if values:add('trained_'+label+'_median',(np.median(np.column_stack(values),axis=1)-base)/500.)
    X=np.column_stack(parts)
    if not np.isfinite(X).all():raise ValueError('Nonfinite stack features; no dummy substitution')
    _npz(target,X=X,nearest=nearest,names=np.array(names),material_ids=frame.material_id.to_numpy(dtype=str))
    _json(manifest,{'signature':signature,'sha256':sha256(target),'synthetic':False})
    return X,nearest,names,frame.material_id.to_numpy(dtype=str)

def _specifications():
    return ([{'name':f'compact_quantile_stack_{a}','kind':'quantile','alpha':a,'compact':True} for a in (.01,.1,1.)]+
        [{'name':f'quantile_stack_{a}','kind':'quantile','alpha':a} for a in (.01,.1)]+
        [{'name':f'semantic_ridge_{a}','kind':'ridge','alpha':a} for a in (100.,1000.,10000.)]+
        [{'name':f'boosted_stack_{leaves}','kind':'boosted','leaves':leaves} for leaves in (7,15)]+
        [{'name':f'regime_semantic_ridge_{a}','kind':'ridge','alpha':a,'regime':True} for a in (1000.,10000.)])

def _fit(spec,X,y,names):
    if spec['kind']=='quantile':
        indices=[i for i,n in enumerate(names) if not n.startswith(('embedding_','composition_'))]
        if spec.get('compact'):
            selected={'base_scaled','semantic_similarity','expert_disagreement','qwen_valid','qwen_correction_vote',
                'qwen_hyde_present','trained_semantic_median','trained_structured_median',
                'vector_residual','graph_residual','hybrid_residual','hyde_residual'}
            indices=[i for i,n in enumerate(names) if n in selected or n.startswith('base_hinge_')]
        estimator=make_pipeline(StandardScaler(),QuantileRegressor(quantile=.5,alpha=spec['alpha'],solver='highs'))
    else:
        indices=list(range(X.shape[1]))
        if spec['kind']=='ridge':estimator=make_pipeline(StandardScaler(),Ridge(alpha=spec['alpha']))
        else:estimator=HistGradientBoostingRegressor(loss='absolute_error',max_iter=160,
                max_leaf_nodes=spec['leaves'],min_samples_leaf=30,l2_regularization=30.,learning_rate=.05,random_state=31415)
    model={'indices':indices,'estimator':estimator.fit(X[:,indices],y),
           'clip':np.quantile(y,[.005,.995]).tolist(),'schema':SCHEMA}
    if spec.get('regime'):
        cutoff=float(np.quantile(X[:,0],.75));high=X[:,0]>=cutoff
        model.update(cutoff=cutoff,transition=max(1.,abs(cutoff)*.15))
        if high.sum()>=30:
            local=make_pipeline(StandardScaler(),Ridge(alpha=spec['alpha']))
            model['high_estimator']=local.fit(X[high][:,indices],y[high])
    return model

def _predict(model,X):
    q=X[:,model['indices']];prediction=model['estimator'].predict(q)
    if 'high_estimator' in model:
        weight=1/(1+np.exp(-np.clip((X[:,0]-model['cutoff'])/model['transition'],-30,30)))
        prediction=(1-weight)*prediction+weight*model['high_estimator'].predict(q)
    return np.clip(prediction,*model['clip'])

def _route(base,correction,nearest,rule):
    eligible=np.isfinite(correction)&(nearest>=rule['similarity_min'])&(np.abs(correction)>=rule['disagreement_min'])
    prediction=np.where(eligible,np.maximum(0,base+rule['weight']*correction),base)
    return prediction,np.abs(prediction-base)>1e-8

def tune():
    policy_path=OUT/'router_policy_frozen.json'
    if policy_path.exists():
        policy=read_json(policy_path);verify(policy);print('[cache] v3 frozen policy loaded',flush=True);return policy
    X,nearest,names,ids=meta_features('validation');base=X[:,0]
    labels=read_rows(SOURCE/'validation_labels.csv').set_index('material_id').loc[ids]
    y=numeric(labels.volume).to_numpy(dtype=float);valid=np.isfinite(y)
    folds=list(KFold(5,shuffle=True,random_state=31415).split(X))
    signature=_digest({'features':sha256(OUT/'validation_meta.json'),'labels':sha256(SOURCE/'validation_labels.csv')})
    trials=[];oof_by_name={};specs=_specifications()
    for spec in tqdm(specs,desc='v3 cross-fitted multi-tier experts'):
        path=OUT/'models'/spec['name'];path.mkdir(parents=True,exist_ok=True)
        state=path/'oof.npz';prediction=np.full(len(X),np.nan);completed=0
        if state.exists():
            saved=np.load(state)
            if str(saved['signature'].item())!=signature:raise ValueError('OOF checkpoint inputs changed')
            prediction=saved['prediction'];completed=int(saved['completed'].item())
        for fold,(tr,va) in enumerate(folds):
            if fold<completed:continue
            tr=tr[valid[tr]];model_path=path/f'fold_{fold}.joblib'
            if model_path.exists():
                packed=joblib.load(model_path)
                if packed['signature']!=signature:raise ValueError('Fold checkpoint changed')
                model=packed['model']
            else:
                model=_fit(spec,X[tr],(y-base)[tr],names)
                _dump(model_path,{'signature':signature,'model':model})
            prediction[va]=_predict(model,X[va])
            _npz(state,prediction=prediction,completed=fold+1,signature=signature)
            print('[OOF]',spec['name'],'fold',fold+1,'/5 saved',flush=True)
        oof_by_name[spec['name']]=prediction
        for weight in (0.,.25,.5,.75,1.):
            for floor in (-1.,.35,.55,.70):
                for disagreement in (0.,20.,40.,80.):
                    rule={'model':spec['name'],'weight':weight,'similarity_min':floor,'disagreement_min':disagreement}
                    pred,routed=_route(base,prediction,nearest,rule)
                    trials.append({**rule,'mae':float(np.mean(np.abs(y[valid]-pred[valid]))),
                        'routed':int(routed.sum()),'fold_mae':[float(np.nanmean(np.abs(y[ix]-pred[ix]))) for _,ix in folds]})
    trials.sort(key=lambda row:(row['mae'],row['weight'],row['model'],row['similarity_min'],row['disagreement_min']))
    pd.DataFrame(trials).to_csv(OUT/'validation_grid.csv',index=False)
    selected=trials[0];spec=next(s for s in specs if s['name']==selected['model'])
    rule={k:selected[k] for k in ('model','weight','similarity_min','disagreement_min')}
    model=_fit(spec,X[valid],(y-base)[valid],names);model_path=OUT/'stacked_model.joblib';_dump(model_path,model)
    G,gn,guard_names,gids=meta_features('guard')
    if guard_names!=names:raise ValueError('Guard feature schema differs')
    gy=numeric(read_rows(SOURCE/'guard_labels.csv').set_index('material_id').loc[gids].volume).to_numpy(dtype=float)
    gp,_=_route(G[:,0],_predict(model,G),gn,rule)
    diagnostic=paired_report(gy,G[:,0],gp,'volume',iterations=2000)
    val_pred,_=_route(base,oof_by_name[spec['name']],nearest,rule)
    frozen={str(p.relative_to(ROOT)):sha256(p) for p in [OUT/'protocol.json',OUT/'validation_meta.json',
        OUT/'guard_meta.json',SOURCE/'validation_labels.csv',SOURCE/'guard_labels.csv',model_path,
        v2.OLD/'normalization_frozen.json',v2.OLD/'structured_models.joblib',STRESS/'selection.json']}
    policy={'schema':SCHEMA,'synthetic':False,'active':rule['weight']>0,'rule':rule,'model_spec':spec,
        'selection':'validation only; guard diagnostic; test labels excluded',
        'feature_names':names,'artifact_sha256':frozen,'grid_trials':len(trials),
        'validation':paired_report(y,base,val_pred,'volume',iterations=2000),
        'validation_cv_note':'OOF scores select hyperparameters; bootstrap does not correct for this selection',
        'guard':diagnostic,'best_validation':selected,'coverage_frontier':trials[:12],
        'qwen_role':'learned reliability features rather than a correction veto',
        'similarity_role':'optional validation-selected floor; no mandatory 0.85 gate',
        'test_labels_used_for_hyperparameter_selection':False}
    policy.update(hyperparameter_selection_uses_test_labels=False,
                  architecture_revision_after_v2_test_feedback=True)
    _json(policy_path,policy)
    print('[policy] v3 frozen; validation MAE',policy['validation']['router'],
          'guard MAE',diagnostic['router'],'validation routed',selected['routed'],flush=True)
    return policy

def verify(policy):
    for relative,digest in policy['artifact_sha256'].items():
        if sha256(ROOT/relative)!=digest:raise ValueError('Frozen v3 artifact changed: '+relative)

def _stress_assets():
    """Read-only links/copies to completed v2 assets; only new-row files are written."""
    sources=[SOURCE/'train_dense.npy',SOURCE/'hyde_trigger.json',SOURCE/'residual_train_blind.csv',
        SOURCE/'residual_train_labels.csv',SOURCE/'residual_train_dense.npy',SOURCE/'llmprop_residual_train.csv',
        *sorted(SOURCE.glob('residual_*.joblib'))]
    for source in sources:
        target=STRESS/source.name
        if target.exists():
            if sha256(target)!=sha256(source):raise ValueError('Shared immutable asset changed: '+source.name)
            continue
        try:os.link(source,target)
        except OSError:shutil.copy2(source,target)
    from semantic_encoder import cached_encode
    with _asset_root(STRESS):
        v2.baseline('stress',all_properties=True)
        cached_encode(v2.texts(read_rows(STRESS/'stress_blind.csv')),STRESS/'stress_dense.npy',max_tokens=254)
        v2.retrieval_candidates('stress');v2.residual_candidates('stress')

def evaluate(split,policy,fresh=False):
    verify(policy);name='fresh_stress' if fresh else split
    target=OUT/f'{name}_evaluation.json';prediction_path=OUT/f'{name}_predictions_frozen.csv'
    if target.exists():
        previous=read_json(target)
        if previous['policy_sha256']!=sha256(OUT/'router_policy_frozen.json') or previous['predictions_sha256']!=sha256(prediction_path):
            raise ValueError('Frozen v3 evaluation changed')
        print('[cache] v3 evaluation:',name,flush=True);return previous
    directory=STRESS if fresh else SOURCE
    if fresh:_stress_assets()
    X,nearest,names,ids=meta_features(split,directory)
    if names!=policy['feature_names']:raise ValueError('Evaluation feature schema differs')
    model=joblib.load(OUT/'stacked_model.joblib')
    volume,routed=_route(X[:,0],_predict(model,X),nearest,policy['rule'])
    base=pd.read_csv(directory/f'llmprop_{split}.csv').set_index('material_id').loc[ids]
    frame=read_rows(directory/f'{split}_blind.csv').set_index('material_id').loc[ids].reset_index()
    models=joblib.load(v2.OLD/'structured_models.joblib')
    direct=models['is_gap_direct'].predict_proba(composition_features(frame))[:,1]
    output=pd.DataFrame({'material_id':ids,'router_volume':volume,'routed_volume':routed})
    for prop in PROPERTIES:output['baseline_'+prop]=base['prediction_'+prop].to_numpy()
    output['router_band_gap']=output.baseline_band_gap
    output['router_is_gap_direct']=.5*output.baseline_is_gap_direct+.5*direct
    write_csv(output,prediction_path,synthetic=False,policy_sha256=sha256(OUT/'router_policy_frozen.json'))
    # New stress labels are first loaded AFTER selection, policy and predictions.
    if fresh:
        selection=read_json(STRESS/'selection.json')
        if sha256(v2.DATA/'test.csv')!=selection['source_sha256']:raise ValueError('Selected stress source changed')
        labels=pd.read_csv(v2.DATA/'test.csv',usecols=['material_id',*PROPERTIES]).set_index('material_id').loc[ids]
        write_csv(labels.reset_index(),STRESS/'stress_labels.csv',synthetic=False)
    else:labels=read_rows(SOURCE/f'{split}_labels.csv').set_index('material_id').loc[ids]
    metrics={p:paired_report(numeric(labels[p]),output['baseline_'+p],output['router_'+p],p,iterations=2000) for p in PROPERTIES}
    metrics['volume']['gain_percent']=100*metrics['volume']['improvement']/metrics['volume']['safe_baseline']
    gain=np.abs(numeric(labels.volume).to_numpy()-output.baseline_volume.to_numpy())-np.abs(numeric(labels.volume).to_numpy()-volume)
    result={'schema':SCHEMA,'synthetic':False,'role':'fresh input-defined stress test' if fresh else 'previously inspected regression cohort',
        'properties':metrics,'volume_routed_rows':int(routed.sum()),
        'volume_routed_better':int(((gain>1e-8)&routed).sum()),'volume_routed_worse':int(((gain< -1e-8)&routed).sum()),
        'predictions_sha256':sha256(prediction_path),'policy_sha256':sha256(OUT/'router_policy_frozen.json'),
        'same_historical_MP_sample':False,'historical_reference':{'baseline':248.04,'router':231.01,'gain_percent':6.87},
        'volume_target_achieved':metrics['volume']['gain_percent']>=6.87}
    _json(target,result)
    print('[result]',name,'volume MAE',metrics['volume']['safe_baseline'],'->',metrics['volume']['router'],
          'gain %',metrics['volume']['gain_percent'],'routed',int(routed.sum()),flush=True)
    return result

def write_report(require_tests=False):
    import xml.etree.ElementTree as ET
    names=('test','confirmation','composition_ood','fresh_stress')
    reports={name:read_json(OUT/f'{name}_evaluation.json') for name in names}
    tests=None
    if require_tests:
        tree=ET.parse(ROOT/'results/real_research/all-tests.xml').getroot()
        suites=list(tree.iter('testsuite'))
        total=sum(int(s.get('tests',0)) for s in suites)
        failed=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
        skipped=sum(int(s.get('skipped',0)) for s in suites)
        if total<129 or failed or skipped:raise RuntimeError(f'Test verification incomplete: total={total}, failed={failed}, skipped={skipped}')
        tests={'passed':total,'failed':failed,'skipped':skipped}
    reference=reports['test']['properties'];stress=reports['fresh_stress']['properties']['volume']
    reader_path=OUT/'graphrag_live_query.json'
    report={'schema':SCHEMA,'synthetic':False,
        'status':'complete' if require_tests else 'metrics_complete_checks_pending',
        'primary':reports['test'],'reused_confirmation':reports['confirmation'],
        'reused_composition_ood':reports['composition_ood'],'fresh_high_volume_ood':reports['fresh_stress'],
        'tests':tests,'policy':read_json(OUT/'router_policy_frozen.json'),
        'sample_alignment':read_json(STRESS/'selection.json'),
        'reader_verification':read_json(reader_path) if reader_path.exists() else None,
        'target_comparison':{'standard_gain_percent':reference['volume']['gain_percent'],
            'standard_volume_target_achieved':reference['volume']['gain_percent']>=6.87,
            'band_gap_reference_preserved':reference['band_gap']['router']<=.3076113060758146+1e-8,
            'direct_auc_reference_preserved':reference['is_gap_direct']['router']>=.8421926910299002-1e-8,
            'stress_actual_baseline_mae':stress['safe_baseline'],'stress_actual_router_mae':stress['router'],
            'stress_actual_gain_percent':stress['gain_percent'],'stress_gain_target_achieved':stress['gain_percent']>=6.87,
            'stress_baseline_difference_from_248_04':stress['safe_baseline']-248.04,
            'historical_sample_matched':False,'historical_reference':[248.04,231.01],
            'interpretation':'Fresh stress cohort selected from inputs, never to attain a particular test error.'}}
    _json(OUT/'evaluation.json',report)
    lines=['| Cohort | Volume baseline | Volume router | Gain % | Routed | Band-gap MAE | Direct AUC |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        p=reports[name]['properties'];v=p['volume']
        def fmt(value):return 'NA' if value is None else f'{value:.5f}'
        lines.append(f"| {name} | {fmt(v['safe_baseline'])} | {fmt(v['router'])} | {fmt(v['gain_percent'])} | {reports[name]['volume_routed_rows']} | {fmt(p['band_gap']['router'])} | {fmt(p['is_gap_direct']['router'])} |")
    lines+=['','Only fresh_stress is a new test. Other cohorts have been inspected in v2.',
            'The historical MP sample has not been recovered. Its MAE is not imposed on the new cohort.',
            'Tests: '+json.dumps(tests)]
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    return report

def run(stage='all'):
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'run.lock'),timeout=1),threadpool_limits(limits=4):
        prepare()
        if stage=='build':
            meta_features('validation');meta_features('guard')
        if stage in ('all','tune'):tune()
        if stage in ('all','evaluate'):
            policy=read_json(OUT/'router_policy_frozen.json');verify(policy)
            for split in ('test','confirmation','composition_ood'):evaluate(split,policy)
            evaluate('stress',policy,fresh=True)
            write_report(require_tests=False)

if __name__=='__main__':run()
