"""New real-data, validation-frozen TextEdge experiment; never tune to a target score.

The historical Materials Project 300 IDs and learned policy were not supplied.
This protocol uses deterministic public TextEdge holdouts and explicitly reports
that its metrics are not a reproduction of that external-MP sample.
"""
from pathlib import Path
import argparse,gc,hashlib,json,time
import joblib,numpy as np,pandas as pd,requests
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from textedge_router.common import ROOT,PROPERTIES,read_rows,write_csv,write_json,read_json,sha256,numeric,blind_features
from textedge_router.composition import fractional_composition,weighted_jaccard
from textedge_router.structured_predictor import features
from textedge_router.fusion_validation import calibration_mask
from textedge_router.metrics import metric,paired_report
from textedge_router.official_llmprop import infer
from textedge_router.qa_experts import reciprocal_rank_fusion
from textedge_router.hyde_generator import validate_hypothesis_response

DATA=ROOT/'data/textedge_real/leakage_clean'
RESULTS=ROOT/'results/real_research/textedge_public'
METHODS=('vector','hybrid','graph','structured','hyde')


def prepare(validation_size=600,test_size=300):
    RESULTS.mkdir(parents=True,exist_ok=True)
    protocol=RESULTS/'protocol.json'
    if protocol.exists():
        previous=read_json(protocol)
        if previous['validation_rows']!=validation_size or previous['test_rows']!=test_size:raise ValueError('Do not change a frozen protocol in place')
        if previous['input_sha256']!={s:sha256(DATA/f'{s}.csv') for s in ('train','validation','test')}:
            raise ValueError('Frozen real-data inputs changed; use a new experiment directory')
        return previous
    hashes={s:sha256(DATA/f'{s}.csv') for s in ('train','validation','test')}
    for split,size in [('validation',validation_size),('test',test_size)]:
        data=read_rows(DATA/f'{split}.csv')
        order=data.material_id.map(lambda mid:hashlib.sha256(('public-reconstruction-2026:'+mid).encode()).hexdigest())
        selected=data.loc[order.sort_values().index[:size]].copy()
        write_csv(blind_features(selected),RESULTS/f'{split}_blind.csv',synthetic=False)
        # Labels are separate from model inputs and loaded by the experiment only at calibration/evaluation.
        write_csv(selected[['material_id',*PROPERTIES]],RESULTS/f'{split}_labels.csv',synthetic=False)
    return write_json(protocol,{'synthetic':False,'task':'real_crystal_property_prediction',
        'validation_rows':validation_size,'test_rows':test_size,'input_sha256':hashes,
        'selection_uses_target_values':False,'prediction_corpus_splits':['train'],
        'test_label_use':'evaluation_after_policy_and_predictions_frozen',
        'sample_matches_historical_MP_report':False,'historical_target_volume_gain_percent':6.87,
        'embedding_backend':'training-only TF-IDF/SVD128, not original T5 dense index',
        'hyde_trigger_quantile':.99,'hyde_backend':'real local qwen3:4b',
        'model_checkpoint_source':'official paper Google Drive release, strict active-key load',
        'max_input_length':888,'test_ids_sha256':sha256(RESULTS/'test_blind.csv')})


def official_predictions(split):
    input_path=RESULTS/f'{split}_blind.csv';combined=read_rows(input_path)[['material_id']]
    for prop in PROPERTIES:
        raw_path=RESULTS/f'llmprop_{split}_{prop}_raw.csv'
        if not raw_path.exists():infer(input_path,prop,raw_path,batch_size=8,max_length=888,threads=4)
        metadata=read_json(str(raw_path)+'.manifest.json')
        if sha256(raw_path)!=metadata['sha256'] or sha256(metadata['checkpoint'])!=metadata['checkpoint_sha256']:
            raise ValueError('Cached official prediction or checkpoint changed')
        if read_json(str(raw_path)+'.jsonl.manifest.json')['input_sha256']!=sha256(input_path):
            raise ValueError('Cached prediction belongs to different inputs')
        raw=pd.read_csv(raw_path)
        combined=combined.merge(raw,on='material_id',validate='one_to_one')
    return combined


def normalize_predictions(raw,normalizers):
    out=raw[['material_id']].copy()
    for prop in PROPERTIES:
        values=raw['raw_prediction_'+prop].to_numpy()
        entry=normalizers[prop]
        out['prediction_'+prop]=expit(values) if prop=='is_gap_direct' else values*entry['scale']+entry['offset']
    return out


def calibrate_normalizers(raw):
    labels=read_rows(RESULTS/'validation_labels.csv').set_index('material_id').loc[raw.material_id]
    cal=calibration_mask(raw.material_id);result={}
    train=pd.read_csv(DATA/'train.csv',usecols=list(PROPERTIES))
    for prop in PROPERTIES:
        if prop=='is_gap_direct':result[prop]={'type':'sigmoid'};continue
        y=numeric(labels[prop]).to_numpy();values=raw['raw_prediction_'+prop].to_numpy();train_values=numeric(train[prop])
        options=[{'type':'z_score','scale':float(train_values.std()),'offset':float(train_values.mean())},
                 {'type':'min_max','scale':float(train_values.max()-train_values.min()),'offset':float(train_values.min())}]
        result[prop]=min(options,key=lambda entry:np.nanmean(np.abs((values*entry['scale']+entry['offset']-y)[cal])))
    return write_json(RESULTS/'normalization_frozen.json',{'normalizers':result,'selection_split':'validation_calibration_only','synthetic':False})['normalizers']


def train_retrieval():
    target=RESULTS/'retrieval_index.joblib'
    if target.exists():return joblib.load(target)
    train=read_rows(DATA/'train.csv');print('Train-only lexical/latent/element graph:',len(train),flush=True)
    vectorizer=TfidfVectorizer(max_features=24000,min_df=3,sublinear_tf=True,dtype=np.float32)
    # Formula is retained; labels are excluded from the fitted vocabulary.
    matrix=vectorizer.fit_transform((train.formula+' '+train.description).tolist())
    print('Training TF-IDF',matrix.shape,'nnz',matrix.nnz,flush=True)
    svd=TruncatedSVD(n_components=128,n_iter=5,random_state=17)
    latent=normalize(svd.fit_transform(matrix)).astype(np.float32)
    fractions=[fractional_composition(f) for f in train.formula]
    comp=normalize(features(train)[:,:-2]).astype(np.float32)
    corpus={'train':train[['material_id','formula',*PROPERTIES]],'vectorizer':vectorizer,'svd':svd,
            'matrix':matrix,'latent':latent,'composition':comp,'fractions':fractions,
            'train_sha256':sha256(DATA/'train.csv')}
    joblib.dump(corpus,target,compress=0)
    write_json(str(target)+'.manifest.json',{'synthetic':False,'corpus_split':'train','rows':len(train),
        'train_sha256':corpus['train_sha256'],'backend':'TF-IDF plus SVD128 and material-element adjacency'})
    return corpus


def top(scores,k):
    k=min(k,len(scores))
    if not k:return []
    ids=np.argpartition(scores,-k)[-k:]
    return sorted(ids,key=lambda i:(-float(scores[i]),int(i)))


def neighbor_predictions(corpus,indices,weights):
    out={}
    weights=np.array(weights,dtype=float)
    for prop in PROPERTIES:
        values=numeric(corpus['train'].iloc[indices][prop]).to_numpy(dtype=float);valid=np.isfinite(values)
        out['prediction_'+prop]=float(np.average(values[valid],weights=weights[valid])) if valid.any() else np.nan
    return out


def predict_retrieval(corpus,split,hypos=None):
    evaluation=read_rows(RESULTS/f'{split}_blind.csv');texts=(evaluation.formula+' '+evaluation.description).tolist()
    query=corpus['vectorizer'].transform(texts);latent=normalize(corpus['svd'].transform(query));comp=normalize(features(evaluation)[:,:-2])
    outputs={m:[] for m in ('vector','hybrid','graph','hyde')}
    for pos,row in enumerate(evaluation.to_dict('records')):
        dense=corpus['latent']@latent[pos];lexical=(corpus['matrix']@query[pos].T).toarray().ravel()
        vector_ids=top(dense,64);lex_ids=top(lexical,64);graph_candidates=top(corpus['composition']@comp[pos],128)
        fraction=fractional_composition(row['formula'])
        graph_ids=sorted(graph_candidates,key=lambda i:(-weighted_jaccard(fraction,corpus['fractions'][i]),-float(dense[i]),i))
        hybrid_ids=reciprocal_rank_fusion(vector_ids,lex_ids)
        rankings={'vector':vector_ids,'hybrid':hybrid_ids,'graph':graph_ids}
        if hypos and row['material_id'] in hypos:
            hq=corpus['vectorizer'].transform([hypos[row['material_id']]])
            hv=normalize(corpus['svd'].transform(hq))[0]
            rankings['hyde']=reciprocal_rank_fusion(vector_ids,top(corpus['latent']@hv,64),lex_ids)
        for method in outputs:
            indices=rankings.get(method,[])[:8]
            weights=[max(.01,float(dense[i])) for i in indices]
            pred=neighbor_predictions(corpus,indices,weights) if indices else {'prediction_'+p:np.nan for p in PROPERTIES}
            outputs[method].append({'material_id':row['material_id'],**pred,'nearest_distance':float(1-dense[vector_ids[0]]),
                'neighbor_ids':'|'.join(corpus['train'].iloc[indices].material_id),'neighbor_count':len(indices)})
        if pos%100==0:print(split,'retrieval',pos,'/',len(evaluation),flush=True)
    for method,rows in outputs.items():
        if method=='hyde' and hypos is None:continue
        write_csv(pd.DataFrame(rows),RESULTS/f'{method}_{split}.csv',synthetic=False,corpus_split='train',train_sha256=corpus['train_sha256'])
    return outputs


def train_structured():
    target=RESULTS/'structured_models.joblib'
    if target.exists():return joblib.load(target)
    train=read_rows(DATA/'train.csv');x=features(train);models={}
    for prop in PROPERTIES:
        y=numeric(train[prop]);valid=y.notna()
        cls=HistGradientBoostingClassifier if prop=='is_gap_direct' else HistGradientBoostingRegressor
        model=cls(max_iter=150,max_leaf_nodes=31,learning_rate=.08,l2_regularization=1.,random_state=17)
        model.fit(x[valid],y[valid]);models[prop]=model;print('Structured fitted',prop,flush=True)
    joblib.dump(models,target);return models


def structured_predictions(models,split):
    evaluation=read_rows(RESULTS/f'{split}_blind.csv');x=features(evaluation);out=evaluation[['material_id']].copy()
    for prop,model in models.items():out['prediction_'+prop]=model.predict_proba(x)[:,1] if prop=='is_gap_direct' else model.predict(x)
    write_csv(out,RESULTS/f'structured_{split}.csv',synthetic=False,train_sha256=sha256(DATA/'train.csv'))


def generate_hyde(split,threshold):
    dense=pd.read_csv(RESULTS/f'vector_{split}.csv').set_index('material_id')
    data=read_rows(RESULTS/f'{split}_blind.csv');output=RESULTS/f'hyde_{split}.jsonl';cache={}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            item=json.loads(line);cache[item['material_id']]=item
    with output.open('a',encoding='utf-8') as stream:
        for row in data.itertuples():
            if dense.loc[row.material_id,'nearest_distance']<=threshold or row.material_id in cache:continue
            response=requests.post('http://127.0.0.1:11434/api/generate',json={
                'model':'qwen3:4b','stream':False,'think':False,'format':'json','keep_alive':0,
                'options':{'temperature':0,'num_predict':96,'num_ctx':2048},
                'prompt':'Return JSON {"hypothesis":"short structural search paragraph"}. No numeric property predictions or material IDs. '
                         'Describe similar crystalline structures for retrieval. Formula: '+row.formula+'. Description: '+row.description[:1200]},timeout=240)
            response.raise_for_status();hypothesis,note=validate_hypothesis_response(response.json())
            item={'material_id':row.material_id,'hypothesis':hypothesis,'generation_note':note,'synthetic':False,'model':'qwen3:4b'}
            stream.write(json.dumps(item)+'\n');stream.flush();cache[row.material_id]=item
            print(split,'real HyDE',len(cache),row.material_id,note or 'valid',flush=True)
    return {mid:item['hypothesis'] for mid,item in cache.items() if item.get('hypothesis')}


def assemble(split):
    base=pd.read_csv(RESULTS/f'llmprop_{split}.csv').set_index('material_id');frame=pd.DataFrame(index=base.index)
    for prop in PROPERTIES:frame['base_'+prop]=base['prediction_'+prop]
    for method in METHODS:
        expert=pd.read_csv(RESULTS/f'{method}_{split}.csv').set_index('material_id').reindex(base.index)
        for prop in PROPERTIES:frame[method+'_'+prop]=expert['prediction_'+prop]
    return frame


def apply_rule(frame,prop,rule):
    base=frame['base_'+prop].to_numpy(dtype=float)
    if rule['method']=='safe_baseline':return base,np.array(['safe_baseline']*len(base),dtype=object)
    expert=frame[rule['method']+'_'+prop].to_numpy(dtype=float)
    mask=np.isfinite(expert)&(np.abs(expert-base)>rule['threshold'])
    values=np.where(mask,base*(1-rule['weight'])+expert*rule['weight'],base)
    return values,np.where(mask,rule['method'],'safe_baseline')


def freeze_router():
    frame=assemble('validation');labels=read_rows(RESULTS/'validation_labels.csv').set_index('material_id').loc[frame.index]
    cal=calibration_mask(frame.index);hold=~cal;routes={}
    for prop in PROPERTIES:
        y=numeric(labels[prop]).to_numpy();valid=np.isfinite(y);best={'method':'safe_baseline','weight':0.,'threshold':0.}
        best_score=metric(y[cal&valid],frame.loc[cal&valid,'base_'+prop],prop)
        if prop=='is_gap_direct':best_score=-best_score
        thresholds=[0,40,80,160] if prop=='volume' else [0,.1,.25,.5]
        for method in METHODS:
            for weight in (.1,.25,.5,1.):
                for threshold in thresholds:
                    rule={'method':method,'weight':weight,'threshold':threshold};candidate,_=apply_rule(frame,prop,rule)
                    score=metric(y[cal&valid],candidate[cal&valid],prop);score=-score if prop=='is_gap_direct' else score
                    if score<best_score-1e-12:best_score=score;best=rule
        candidate,_=apply_rule(frame,prop,best)
        report=paired_report(y[hold],frame.loc[hold,'base_'+prop],candidate[hold],prop,iterations=2000)
        active=report['improvement_ci95'] is not None and report['improvement_ci95'][0]>0
        routes[prop]={'rule':best if active else {'method':'safe_baseline','weight':0.,'threshold':0.},
                      'calibration_candidate':best,'activated':active,'holdout':report}
    policy={'synthetic':False,'selection_data':'validation_only','test_labels_used':False,'routes':routes,
            'protocol_sha256':sha256(RESULTS/'protocol.json'),'normalization_sha256':sha256(RESULTS/'normalization_frozen.json'),
            'validation_prediction_sha256':{m:sha256(RESULTS/f'{m}_validation.csv') for m in ('llmprop',*METHODS)}}
    target=RESULTS/'router_policy_frozen.json'
    if target.exists() and read_json(target)!=policy:
        raise ValueError('Frozen router would change; create a separate experiment instead of retuning this test')
    return write_json(target,policy)


def evaluate_test(policy):
    frame=assemble('test');out=pd.DataFrame({'material_id':frame.index})
    for prop in PROPERTIES:
        values,selected=apply_rule(frame,prop,policy['routes'][prop]['rule'])
        out['safe_baseline_'+prop]=frame['base_'+prop].to_numpy();out['router_'+prop]=values
        out['selected_method_'+prop]=selected
    predictions=RESULTS/'router_test_blind_predictions.csv'
    write_csv(out,predictions,synthetic=False,policy_sha256=sha256(RESULTS/'router_policy_frozen.json'),labels_used_in_routing=False)
    # First load of test labels by the evaluator happens after the prediction hash is committed.
    from textedge_router.external_lockbox_evaluate import evaluate
    report=evaluate(predictions,RESULTS/'test_labels.csv',RESULTS/'evaluation.json')
    labels=read_rows(RESULTS/'test_labels.csv').set_index('material_id').loc[frame.index]
    for prop in PROPERTIES:
        y=numeric(labels[prop]).to_numpy();base=frame['base_'+prop].to_numpy();routed=out['router_'+prop].to_numpy()
        valid=np.isfinite(y);selected=out['selected_method_'+prop].ne('safe_baseline').to_numpy()
        report['properties'][prop]['routed_rows']=int(selected.sum())
        if prop!='is_gap_direct':
            gain=np.abs(base-y)-np.abs(routed-y)
            report['properties'][prop]['routed_better']=int(((gain>1e-9)&selected&valid).sum())
            report['properties'][prop]['routed_worse']=int(((gain< -1e-9)&selected&valid).sum())
        report['properties'][prop]['standalone_experts']={}
        for method in METHODS:
            pred=frame[method+'_'+prop].to_numpy();mask=valid&np.isfinite(pred)
            report['properties'][prop]['standalone_experts'][method]={'rows':int(mask.sum()),
                'metric':metric(y[mask],pred[mask],prop) if mask.any() and (prop!='is_gap_direct' or len(np.unique(y[mask]))>1) else None}
    volume=report['properties']['volume'];gain=100*volume['improvement']/volume['safe_baseline']
    report['historical_report_comparison']={'current_volume_gain_percent':gain,'historical_volume_gain_percent':6.87,
        'difference_percentage_points':gain-6.87,'same_sample_and_policy':False,
        'interpretation':'New public TextEdge test; cannot establish reproduction of historical current-MP external results.'}
    report['sample_provenance']='Deterministic heldout TextEdge test subset, material-ID/description disjoint; not composition-disjoint.'
    write_json(RESULTS/'evaluation.json',report);print(json.dumps(report,indent=2),flush=True)
    return report


def run(stage='all'):
    with threadpool_limits(limits=4):
        prepare()
        if stage in ('all','models'):
            validation_raw=official_predictions('validation');normalizers=calibrate_normalizers(validation_raw)
            write_csv(normalize_predictions(validation_raw,normalizers),RESULTS/'llmprop_validation.csv',synthetic=False)
            models=train_structured();structured_predictions(models,'validation');structured_predictions(models,'test');del models;gc.collect()
            corpus=train_retrieval()
            predict_retrieval(corpus,'validation');predict_retrieval(corpus,'test')
            threshold=float(pd.read_csv(RESULTS/'vector_validation.csv').nearest_distance.quantile(.99))
            write_json(RESULTS/'hyde_trigger_policy.json',{'distance_threshold':threshold,'selection_uses_target_values':False})
            for split in ('validation','test'):
                hypotheses=generate_hyde(split,threshold);predict_retrieval(corpus,split,hypotheses)
            del corpus;gc.collect()
            # Policy is fixed before running test baseline inference and before opening its labels.
            freeze_router()
        if stage in ('all','evaluate'):
            normalizers=read_json(RESULTS/'normalization_frozen.json')['normalizers']
            test_raw=official_predictions('test');write_csv(normalize_predictions(test_raw,normalizers),RESULTS/'llmprop_test.csv',synthetic=False)
            return evaluate_test(read_json(RESULTS/'router_policy_frozen.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','models','evaluate'],default='all');a=p.parse_args();run(a.stage)
