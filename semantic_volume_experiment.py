"""Semantic retrieval and validation-only volume optimization, versioned experiment.

The previously inspected 300 tests are a regression benchmark. A new disjoint
300-row confirmation set is committed before fitting and evaluated only once.
No lattice lengths/volume/CIF determinant is used as an input feature.
"""
from pathlib import Path
import argparse, hashlib, json, re, time, gc
import numpy as np
import pandas as pd
import joblib, requests
from scipy.special import softmax
from sklearn.model_selection import KFold
from sklearn.linear_model import HuberRegressor, Ridge, QuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from textedge_router.common import ROOT, read_rows, write_csv, write_json, read_json, sha256, blind_features, PROPERTIES, numeric
from textedge_router.composition import fractional_composition, weighted_jaccard, parse_formula
from textedge_router.structured_predictor import features
from textedge_router.metrics import paired_report
from semantic_encoder import cached_encode, encode, MODEL_ID, REVISION
from tqdm import tqdm

OUT=ROOT/'results/real_research/semantic_v2'
OLD=ROOT/'results/real_research/textedge_public'
DATA=ROOT/'data/textedge_real/leakage_clean'

def choose(frame,n,salt,exclude=()):
    frame=frame.loc[~frame.material_id.isin(exclude)].copy()
    order=frame.material_id.map(lambda x:hashlib.sha256((salt+str(x)).encode()).hexdigest())
    return frame.loc[order.sort_values().index[:n]]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        protocol=read_json(OUT/'protocol.json')
        if not (OUT/'router_policy_frozen.json').exists():
            protocol.update(retrieval_representation='full-text 224-token chunks; completed corpus reused',
                residual_representation='first 254 content tokens; completed residual models reused',
                qwen_model='qwen3:4b',qwen_required=True,
                guard_rule='independent validation diagnostic only; selected correction remains active as requested')
            write_json(OUT/'protocol.json',protocol)
        if 'textedge_embedding_max_tokens' not in protocol:
            if (OUT/'router_policy_frozen.json').exists():raise ValueError('Cannot change frozen representation')
            protocol.update(textedge_embedding_max_tokens=256,textedge_content_tokens=254,
                input_window_source='run_mp_external_confirm150.ps1 dense_retriever --max-length 256',
                mof_representation='full-text chunk pooling remains separate')
            write_json(OUT/'protocol.json',protocol)
        if protocol['train_sha256']!=sha256(DATA/'train.csv'):raise ValueError('Training corpus changed')
        for split,digest in protocol['input_sha256'].items():
            if sha256(OUT/f'{split}_blind.csv')!=digest:raise ValueError('Frozen sample changed: '+split)
        return
    for split in ('validation','test'):
        for kind in ('blind','labels'):
            source=OLD/f'{split}_{kind}.csv'
            (OUT/f'{split}_{kind}.csv').write_bytes(source.read_bytes())
    validation=read_rows(DATA/'validation.csv');test=read_rows(DATA/'test.csv')
    selections={
        'guard':choose(validation,300,'semantic-v2-guard:',read_rows(OLD/'validation_blind.csv').material_id),
        'confirmation':choose(test,300,'semantic-v2-confirmation:',read_rows(OLD/'test_blind.csv').material_id),
        'residual_train':choose(read_rows(DATA/'train.csv'),2048,'semantic-v2-residual:')}
    for split,df in selections.items():
        write_csv(blind_features(df),OUT/f'{split}_blind.csv',synthetic=False)
        write_csv(df[['material_id',*PROPERTIES]],OUT/f'{split}_labels.csv',synthetic=False)
    protocol={'version':2,'synthetic':False,'model':MODEL_ID,'revision':REVISION,
        'selection_uses_targets':False,'tuning_rows':600,'guard_rows':300,'confirmation_rows':300,
        'previous_test_role':'previously seen regression benchmark; not an untouched final test',
        'confirmation_role':'new deterministic ID-disjoint public TextEdge test',
        'historical_MP_sample_recovered':False,'target_volume_gain_percent':6.87,
        'train_sha256':sha256(DATA/'train.csv'),
        'input_sha256':{s:sha256(OUT/f'{s}_blind.csv') for s in ('validation','test',*selections)},
        'feature_exclusions':['CIF lattice lengths','CIF volume','CIF determinant','target properties in text'],
        'guard_rule':'independent validation diagnostic only; selected correction remains active as requested',
        'frozen_other_targets':'unchanged previous normalization, band-gap baseline and direct 50/50 structured ensemble'}
    protocol.update(textedge_embedding_max_tokens=256,textedge_content_tokens=254,
        input_window_source='run_mp_external_confirm150.ps1 dense_retriever --max-length 256',
        mof_representation='full-text chunk pooling remains separate',
        retrieval_representation='full-text 224-token chunks; completed corpus reused',
        residual_representation='first 254 content tokens; completed residual models reused',
        qwen_model='qwen3:4b',qwen_required=True)
    write_json(OUT/'protocol.json',protocol)

def texts(df):return (df.formula+' '+df.description).tolist()

def build_corpus():
    print('[phase] Loading/checkpointing genuine semantic crystal embeddings',flush=True)
    prepare();train=read_rows(DATA/'train.csv')
    cached_encode(texts(train),OUT/'train_dense.npy')
    for split in ('validation','guard','test','confirmation','residual_train'):
        cached_encode(texts(read_rows(OUT/f'{split}_blind.csv')),OUT/f'{split}_dense.npy',max_tokens=254)
    print('Semantic corpus complete',len(train),flush=True)

def baseline(split,all_properties=False):
    from filelock import FileLock
    with FileLock(str(OUT/f'llmprop_{split}.lock'),timeout=14400):
        return _baseline(split,all_properties)

def _baseline(split,all_properties=False):
    target=OUT/f'llmprop_{split}.csv'
    props=PROPERTIES if all_properties else ['volume']
    if target.exists() and all('prediction_'+p in pd.read_csv(target,nrows=0).columns for p in props):
        frame=pd.read_csv(target)
        if frame.material_id.tolist()!=read_rows(OUT/f'{split}_blind.csv').material_id.tolist():raise ValueError('Cached baseline IDs changed')
        manifest=Path(str(target)+'.manifest.json')
        if manifest.exists() and read_json(manifest)['sha256']!=sha256(target):raise ValueError('Cached baseline corrupted')
        return frame
    if split in ('validation','test'):
        frame=pd.read_csv(OLD/f'llmprop_{split}.csv');frame.to_csv(target,index=False);return frame
    from textedge_router.official_llmprop import infer
    normalizers=read_json(OLD/'normalization_frozen.json')['normalizers']
    from scipy.special import expit
    frame=read_rows(OUT/f'{split}_blind.csv')[['material_id']]
    for prop in props:
        raw_path=OUT/f'llmprop_{split}_{prop}_raw.csv'
        raw=pd.read_csv(raw_path) if raw_path.exists() else infer(OUT/f'{split}_blind.csv',prop,raw_path)
        values=raw['raw_prediction_'+prop].to_numpy(); norm=normalizers[prop]
        frame['prediction_'+prop]=expit(values) if prop=='is_gap_direct' else values*norm['scale']+norm['offset']
    write_csv(frame,target,synthetic=False);return frame

def structural(df,base):
    """Text-derived numeric structure signals, never CIF cell parameters."""
    out=[]
    for row,b in zip(df.itertuples(),base):
        desc=str(row.description)
        bonds=[float(v) for v in re.findall(r'(\d+\.\d+)\s*Å',desc)]
        counts=parse_formula(row.formula)
        out.append([b,np.log1p(max(0,b)),sum(counts.values()),len(counts),len(desc),
            desc.count('inequivalent'),desc.count('site'),desc.count('bond'),
            np.mean(bonds) if bonds else 0,np.std(bonds) if bonds else 0,
            *[int(s in desc.lower()) for s in ('cubic','monoclinic','orthorhombic','tetragonal','trigonal','triclinic','hexagonal')]])
    return np.asarray(out,dtype=float)

def hyde_queries(split,query,corpus,train):
    """Generate on the least confident 10% by a validation-frozen threshold."""
    nearest=np.concatenate([np.max(q@corpus.T,axis=1) for q in np.array_split(query,max(1,len(query)//32))])
    policy=OUT/'hyde_trigger.json'
    if split=='validation' and not policy.exists():write_json(policy,{'similarity_threshold':float(np.quantile(nearest,.1)),'selection':'unlabeled validation similarity quantile 0.10'})
    threshold=read_json(policy)['similarity_threshold']
    data=read_rows(OUT/f'{split}_blind.csv')
    from qwen_research_cache import decide
    records=[]
    for i,row in enumerate(data.itertuples()):
        scores=corpus@query[i];neighbors=np.argsort(scores)[-2:][::-1]
        records.append({'material_id':row.material_id,'formula':row.formula,'description':row.description[:420],
            'element_graph':sorted(fractional_composition(row.formula)),
            'dense_neighbors':train.iloc[neighbors].formula.tolist(),'needs_hyde':bool(nearest[i]<threshold)})
    cache=decide(records)
    write_json(OUT/f'qwen_{split}_decisions.json',cache)
    active=[i for i,r in enumerate(data.itertuples()) if cache.get(r.material_id,{}).get('hypothesis')]
    result=np.array(query,copy=True)
    if active:
        hypos=[cache[data.iloc[i].material_id]['hypothesis'] for i in active]
        result[active]=cached_encode(hypos,OUT/f'{split}_hyde_dense.npy')
    allowed=np.array([cache[mid]['valid'] and cache[mid]['correct'] for mid in data.material_id])
    return result,nearest,allowed

def retrieval_candidates(split):
    target=OUT/f'{split}_retrieval.npz'
    if target.exists():return dict(np.load(target))
    train=read_rows(DATA/'train.csv');data=read_rows(OUT/f'{split}_blind.csv')
    corpus=np.load(OUT/'train_dense.npy',mmap_mode='r')
    query=cached_encode(texts(data),OUT/f'{split}_retrieval_dense.npy')
    hquery,nearest,allowed=hyde_queries(split,query,corpus,train)
    comp=features(train)[:,:-2];qcomp=features(data)[:,:-2]
    vol=numeric(train.volume).to_numpy();result={'nearest':nearest,'qwen_allowed':allowed}
    checkpoint=OUT/f'{split}_retrieval.checkpoint.npz';start=0
    if checkpoint.exists():
        result=dict(np.load(checkpoint));start=int(result.pop('completed'))
    # Exact weighted Jaccard on the material-element graph and semantic similarity.
    for i in tqdm(range(start,len(query)),desc=split+' semantic/graph neighbors'):
        dense=corpus@query[i];hs=corpus@hquery[i]
        numerator=np.minimum(comp,qcomp[i]).sum(axis=1);denominator=np.maximum(comp,qcomp[i]).sum(axis=1)
        graph=numerator/np.maximum(denominator,1e-12)
        for gw in (0.,.25,.5,.75,1.):
            for hw in (0.,.25,.5):
                score=(1-gw)*((1-hw)*dense+hw*hs)+gw*graph+1e-7*dense
                score[~np.isfinite(vol)]=-np.inf
                order=np.argpartition(score,-32)[-32:];order=order[np.argsort(-score[order],kind='stable')]
                for k in (1,4,8,16,32):
                    for temp in (.02,.1):
                        key=f'g{gw}_h{hw}_k{k}_t{temp}'
                        if key not in result:result[key]=np.full(len(query),np.nan)
                        idx=order[:k];result[key][i]=np.dot(softmax(score[idx]/temp),vol[idx])
        if (i+1)%10==0:
            temporary=Path(str(checkpoint)+'.tmp')
            with temporary.open('wb') as stream:np.savez(stream,**result,completed=i+1)
            temporary.replace(checkpoint)
    np.savez(target,**result);return result

def residual_candidates(split):
    from filelock import FileLock
    with FileLock(str(OUT/'residual_models.lock'),timeout=14400):
        return _residual_candidates(split)

def _residual_candidates(split):
    target=OUT/f'{split}_residual.npz'
    if target.exists():return dict(np.load(target))
    train=read_rows(OUT/'residual_train_blind.csv');trbase=baseline('residual_train').prediction_volume.to_numpy()
    trlabels=numeric(read_rows(OUT/'residual_train_labels.csv').set_index('material_id').loc[train.material_id].volume).to_numpy(dtype=float)
    data=read_rows(OUT/f'{split}_blind.csv');base=baseline(split).prediction_volume.to_numpy()
    x=structural(train,trbase);q=structural(data,base)
    train_dense=np.load(OUT/'residual_train_dense.npy');query=np.load(OUT/f'{split}_dense.npy')
    valid=np.isfinite(trlabels)&np.isfinite(trbase)
    x=x[valid];train_dense=train_dense[valid]
    residual=(trlabels-trbase)[valid];result={}
    for semantic in (False,True):
        xx=np.column_stack([x,train_dense]) if semantic else x
        qq=np.column_stack([q,query]) if semantic else q
        for loss in ('absolute_error','squared_error'):
            for leaf in (15,31):
                key=f'residual_semantic{semantic}_{loss}_leaf{leaf}';path=OUT/(key+'.joblib')
                if path.exists():model=joblib.load(path)
                else:
                    model=HistGradientBoostingRegressor(loss=loss,max_iter=120,max_leaf_nodes=leaf,min_samples_leaf=25,l2_regularization=10,learning_rate=.05,random_state=2718).fit(xx,residual)
                    joblib.dump(model,path)
                result[key]=base+model.predict(qq)
        for alpha in (10.,100.,1000.):
            key=f'residual_ridge_semantic{semantic}_a{alpha}';path=OUT/(key+'.joblib')
            if path.exists():model=joblib.load(path)
            else:
                model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(xx,residual);joblib.dump(model,path)
            result[key]=base+model.predict(qq)
    np.savez(target,**result);return result

def calibrated_candidates(split):
    """Cross-fitted validation calibration; never fit to guard or test labels."""
    base=baseline('validation').prediction_volume.to_numpy()
    y=numeric(read_rows(OUT/'validation_labels.csv').volume).to_numpy(dtype=float)
    valid=np.isfinite(y)&np.isfinite(base)
    query=baseline(split).prediction_volume.to_numpy();result={}
    folds=list(KFold(5,shuffle=True,random_state=2718).split(base))
    for mode in ('offset','linear','piecewise'):
        def design(b):
            x=np.asarray(b)/500.
            if mode=='offset':return np.ones((len(b),1))
            if mode=='linear':return x[:,None]
            return np.column_stack([x,*[np.maximum(0,x-k) for k in (.25,.5,1.,2.)]])
        for alpha in (.01,.1,1.):
            key=f'crossfit_calibration_{mode}_a{alpha}'
            if split=='validation':
                prediction=np.empty(len(base))
                for tr,va in folds:
                    tr=tr[valid[tr]]
                    model=QuantileRegressor(quantile=.5,alpha=alpha,solver='highs').fit(design(base[tr]),y[tr]-base[tr])
                    prediction[va]=base[va]+model.predict(design(base[va]))
            else:
                model_path=OUT/(key+'.joblib')
                if model_path.exists():model=joblib.load(model_path)
                else:
                    model=QuantileRegressor(quantile=.5,alpha=alpha,solver='highs').fit(design(base[valid]),(y-base)[valid])
                    joblib.dump(model,model_path)
                prediction=query+model.predict(design(query))
            result[key]=prediction
    return result

def all_candidates(split):return {**retrieval_candidates(split),**residual_candidates(split),**calibrated_candidates(split)}

def apply(base,expert,nearest,rule,qwen_allowed=None):
    mask=(nearest>=rule['similarity_min'])&(np.abs(expert-base)>=rule['disagreement_min'])
    if qwen_allowed is not None:mask &= qwen_allowed
    pred=np.maximum(0,base+rule['weight']*(expert-base))
    return np.where(mask,pred,base),mask

def tune():
    path=OUT/'router_policy_frozen.json'
    if path.exists():
        print('[cache] Frozen validation policy loaded; no test-based retuning',flush=True)
        policy=read_json(path);verify_policy(policy);return policy
    print('[phase] Validation-only volume optimization; target gain 6.87%',flush=True)
    baseline('validation');baseline('guard');baseline('residual_train')
    candidates=all_candidates('validation');base=baseline('validation').prediction_volume.to_numpy()
    y=numeric(read_rows(OUT/'validation_labels.csv').volume).to_numpy(dtype=float)
    # All candidates are trained on train only. Folds report stability; no test labels enter selection.
    folds=list(KFold(5,shuffle=True,random_state=2718).split(base))
    trials=[]
    for key,expert in tqdm(candidates.items(),desc='Validation grid experts'):
        if key in ('nearest','qwen_allowed'):continue
        for weight in (0.,.025,.05,.1,.25,.5,.75,1.):
            for similarity in (0.,.6,.75,.85,.9):
                for disagreement in (0.,40.,80.,160.):
                    rule={'expert':key,'weight':weight,'similarity_min':similarity,'disagreement_min':disagreement}
                    prediction,mask=apply(base,expert,candidates['nearest'],rule,candidates['qwen_allowed'])
                    scores=[float(np.nanmean(np.abs(y[ix]-prediction[ix]))) for _,ix in folds]
                    trials.append({**rule,'mae':float(np.nanmean(np.abs(y-prediction))),'fold_mae':scores,'routed':int(mask.sum())})
    trials.sort(key=lambda r:(r['mae'],r['weight'],r['expert'],r['similarity_min'],r['disagreement_min']))
    pd.DataFrame([{k:v for k,v in r.items() if k!='fold_mae'} for r in trials]).to_csv(OUT/'validation_grid.csv',index=False)
    best=trials[0];rule={k:best[k] for k in ('expert','weight','similarity_min','disagreement_min')}
    guard=all_candidates('guard');gb=baseline('guard').prediction_volume.to_numpy();gy=numeric(read_rows(OUT/'guard_labels.csv').volume).to_numpy(dtype=float)
    gp,mask=apply(gb,guard[rule['expert']],guard['nearest'],rule,guard['qwen_allowed'])
    report=paired_report(gy,gb,gp,'volume',iterations=2000)
    active=rule['weight']>0
    policy={'synthetic':False,'rule':rule,'active':active,'selection':'600 validation grid, independent 300 validation guard; never test',
            'grid_trials':len(trials),'best_validation':best,'validation_baseline_mae':float(np.nanmean(np.abs(y-base))),
            'guard':report,'guard_ci_excludes_zero':report['improvement_ci95'][0]>0,
            'protocol_sha256':sha256(OUT/'protocol.json'),'other_targets_policy_sha256':sha256(OLD/'router_policy_frozen.json')}
    selected_model=OUT/(rule['expert']+'.joblib')
    frozen_paths=[OUT/'train_dense.npy',OUT/'validation_dense.npy',OUT/'guard_dense.npy',
                  OUT/'validation_labels.csv',OUT/'guard_labels.csv',OLD/'normalization_frozen.json']
    if selected_model.exists():frozen_paths.append(selected_model)
    policy['artifact_sha256']={str(p.relative_to(ROOT)):sha256(p) for p in frozen_paths}
    write_json(path,policy);print(json.dumps(policy,indent=2),flush=True);return policy

def verify_policy(policy):
    if policy['protocol_sha256']!=sha256(OUT/'protocol.json'):raise ValueError('Frozen protocol changed')
    if policy['other_targets_policy_sha256']!=sha256(OLD/'router_policy_frozen.json'):raise ValueError('Frozen other-target policy changed')
    for path,digest in policy['artifact_sha256'].items():
        if sha256(ROOT/path)!=digest:raise ValueError('Frozen artifact changed: '+path)

def evaluate(split,policy):
    print('[phase] Evaluating',split,'with the frozen policy',flush=True)
    verify_policy(policy)
    destination=OUT/f'{split}_evaluation.json'
    if destination.exists():
        previous=read_json(destination)
        if previous['policy_sha256']!=sha256(OUT/'router_policy_frozen.json'):raise ValueError('Evaluation policy changed')
        if previous['predictions_sha256']!=sha256(OUT/f'{split}_predictions_frozen.csv'):raise ValueError('Frozen predictions changed')
        return previous
    base=baseline(split,all_properties=True);candidates=all_candidates(split)
    volume,mask=apply(base.prediction_volume.to_numpy(),candidates[policy['rule']['expert']],candidates['nearest'],policy['rule'],candidates['qwen_allowed'])
    models=joblib.load(OLD/'structured_models.joblib');data=read_rows(OUT/f'{split}_blind.csv');xx=features(data)
    direct=models['is_gap_direct'].predict_proba(xx)[:,1];del models
    prediction=base.copy();prediction['router_volume']=volume;prediction['router_band_gap']=base.prediction_band_gap
    prediction['router_is_gap_direct']=.5*base.prediction_is_gap_direct+.5*direct
    prediction['routed_volume']=mask;prediction_path=OUT/f'{split}_predictions_frozen.csv'
    write_csv(prediction,prediction_path,synthetic=False,policy_sha256=sha256(OUT/'router_policy_frozen.json'))
    # Open evaluation labels only after policy and predictions have been committed.
    labels=read_rows(OUT/f'{split}_labels.csv').set_index('material_id').loc[prediction.material_id]
    metrics={p:paired_report(numeric(labels[p]),prediction['prediction_'+p],prediction['router_'+p],p,iterations=2000) for p in PROPERTIES}
    metrics['volume']['gain_percent']=100*metrics['volume']['improvement']/metrics['volume']['safe_baseline']
    roles={'test':'previously seen regression benchmark','confirmation':'new disjoint confirmation test',
           'composition_ood':'new composition-disjoint public proxy; not the historical MP snapshot'}
    result={'synthetic':False,'role':roles[split],
        'properties':metrics,'volume_routed_rows':int(mask.sum()),'predictions_sha256':sha256(prediction_path),
        'policy_sha256':sha256(OUT/'router_policy_frozen.json'),'same_historical_MP_sample':False}
    write_json(destination,result);print(json.dumps(result,indent=2),flush=True);return result

def run(stage):
    with threadpool_limits(limits=4):
        prepare()
        from semantic_sample_audit import prepare as prepare_sample_audit
        prepare_sample_audit()
        if stage in ('all','build'):build_corpus()
        if stage in ('all','tune'):tune()
        if stage in ('all','evaluate'):
            policy=read_json(OUT/'router_policy_frozen.json')
            evaluate('test',policy);evaluate('confirmation',policy)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','build','tune','evaluate'],default='all')
    p.add_argument('--stacked',action='store_true',help='Version 3 multi-tier stack; reads v2 caches without overwriting them')
    a=p.parse_args()
    if a.stacked:
        from stacked_volume_router import run as run_stacked
        run_stacked(a.stage)
    else:run(a.stage)
