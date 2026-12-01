"""Frozen, fail-closed publication benchmark. Run phases in separate processes.

prepare/controls/predict never read candidate target columns. score is the sole
candidate-label reader and requires every cohort prediction to be frozen first.
"""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,shutil,sqlite3,sys
import joblib,numpy as np,pandas as pd
from filelock import FileLock
from tqdm import tqdm
import semantic_volume_experiment as source
import stacked_volume_router as stack
from publication_integrity import (INPUT_COLUMNS,MATCH_SETTINGS,StructureRegistry,composition_key,
    exposure_census,input_frame,strict_model_inputs,text_key)
from publication_metrics import paired_statistics,holm_adjust
from textedge_router.common import ROOT,PROPERTIES,read_json,write_json,write_csv,sha256,numeric
from textedge_router.structured_predictor import features as composition_features

OUT=ROOT/'results/real_research/publication_benchmark'
TRAIN=source.DATA/'train.csv'
VERSION='publication-blind-v1'
COHORTS=('standard','composition_ood','structural_stress')
NEIGHBOR_ARMS=('Vector_augmented','ElementGraph_augmented','HyDE_augmented')
DROP_ARMS=('Full_minus_VectorChannel','Full_minus_GraphChannels','Full_minus_HyDEChannels')
ARMS=('LLM_Prop','Calibrated_LLM_Prop','Structured_augmented',*NEIGHBOR_ARMS,'Frozen_full_router',*DROP_ARMS)

class CohortEligibilityError(RuntimeError):
    """Expected scientific stop; this is not an inference or installation failure."""
    pass

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()
def save(path,value):
    temporary=Path(str(path)+'.tmp');write_json(temporary,value);temporary.replace(path);return value
def npz(path,**arrays):
    temporary=Path(str(path)+'.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(str(path)+'.tmp');joblib.dump(value,temporary);temporary.replace(path)
def freeze_files(paths):return {str(Path(p).resolve()):sha256(p) for p in paths}
def verify_files(files):
    for path,expected in files.items():
        if not Path(path).is_file() or sha256(path)!=expected:raise ValueError('Frozen input/artifact changed: '+path)

def _protocol():
    p=read_json(OUT/'protocol.json');verify_files(p['frozen_files'])
    import importlib.metadata as metadata
    for package,version in p['packages'].items():
        if metadata.version(package)!=version:raise ValueError('Frozen runtime package changed: '+package)
    return p

def _code_paths():
    names=('publication_benchmark.py','publication_integrity.py','publication_metrics.py','stacked_volume_router.py',
           'semantic_volume_experiment.py','semantic_encoder.py','qwen_research_cache.py',
           'textedge_router/official_llmprop.py','textedge_router/composition.py','textedge_router/structured_predictor.py')
    return [ROOT/n for n in names]

def _source_artifacts():
    policy=read_json(stack.OUT/'router_policy_frozen.json');stack.verify(policy)
    files=[stack.OUT/'router_policy_frozen.json',stack.OUT/'stacked_model.joblib',
        source.OLD/'normalization_frozen.json',source.OLD/'structured_models.joblib',
        source.OUT/'train_dense.npy',source.OUT/'train_dense.npy.json',source.OUT/'hyde_trigger.json',TRAIN,
        *sorted(source.OUT.glob('residual_*.joblib'))]
    for split in ('validation','guard'):
        files += [source.OUT/f'{split}_{kind}.csv' for kind in ('blind','labels')]
        files += [source.OUT/f'llmprop_{split}.csv',source.OUT/f'{split}_dense.npy',
            source.OUT/f'{split}_retrieval.npz',source.OUT/f'{split}_residual.npz',
            source.OUT/f'qwen_{split}_decisions.json',stack.OUT/f'{split}_meta.npz',stack.OUT/f'{split}_meta.json']
    checkpoints=ROOT/'external/LLM-Prop/official_artifacts/paper_release/checkpoints'
    files += [checkpoints/f'llmprop_{p}_prediction_best_checkpoint.pt' for p in PROPERTIES]
    upstream=ROOT/'external/LLM-Prop/upstream'
    files.append(upstream/'llmprop_model.py')
    files += [p for p in (upstream/'stopwords').rglob('*') if p.is_file()]
    files += [p for p in (upstream/'tokenizers/t5_tokenizer_trained_on_modified_part_of_C4_and_textedge').rglob('*') if p.is_file()]
    from semantic_encoder import MODEL_PATH
    files += [p for p in MODEL_PATH.rglob('*') if p.is_file() and '.cache' not in p.parts and p.suffix in ('.json','.txt')]
    files += [MODEL_PATH/'model.safetensors',MODEL_PATH/'onnx/model_O3.onnx']
    return files

def prepare(args):
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        _protocol();print('[cache] Publication cohorts and protocol already frozen',flush=True);return
    sizes=dict(zip(COHORTS,(args.standard,args.ood,args.stress)))
    if args.bootstrap<1000 or args.permutations<1000:raise ValueError('Predeclare at least 1000 bootstrap/permutation replicates')
    if any(n<minimum for n,minimum in zip(sizes.values(),(1000,500,500))):
        raise ValueError('Publication cohorts must be at least 1000/500/500; no silent downsampling')
    candidate_path=Path(args.candidates).resolve()
    label_path=Path(args.labels or candidate_path).resolve()
    source_manifest=None
    if candidate_path!=(source.DATA/'test.csv').resolve():
        if not args.source_manifest:raise ValueError('A new external source requires --source-manifest with release, units and file checksums')
        manifest_path=Path(args.source_manifest).resolve();source_manifest=read_json(manifest_path)
        required={'source_release','source_url','candidate_sha256','labels_sha256','volume_units','volume_definition','band_gap_units','positive_class'}
        if not required.issubset(source_manifest):raise ValueError('Incomplete external source provenance/units manifest')
        if (source_manifest['candidate_sha256']!=sha256(candidate_path) or source_manifest['labels_sha256']!=sha256(label_path)
            or source_manifest['volume_units']!='angstrom^3' or source_manifest['volume_definition']!='input_unit_cell'
            or source_manifest['band_gap_units']!='eV' or source_manifest['positive_class']!='direct'):
            raise ValueError('Source checksums or target definitions do not match the frozen task')
    source_files=_source_artifacts()
    policy=read_json(stack.OUT/'router_policy_frozen.json')
    if policy.get('synthetic') is not False:raise ValueError('A real frozen policy is required')
    qwen_training=read_json(source.OUT/'qwen_validation_decisions.json')
    qwen_digests={entry['model_digest'] for entry in qwen_training.values()}
    if len(qwen_digests)!=1:raise ValueError('Frozen v3 training features mix different Qwen model digests')
    qwen_digest=next(iter(qwen_digests))
    ledger=exposure_census(OUT,source.DATA/'test.csv',TRAIN)
    if ledger.get('unparseable_artifacts'):raise ValueError('Historical exposure logs contain invalid JSONL; review exposure_ledger.json before claiming strict novelty')
    candidates=input_frame(candidate_path)
    train=input_frame(TRAIN);validation=input_frame(source.DATA/'validation.csv')
    source_protocol=read_json(stack.OUT/'protocol.json')
    if sha256(TRAIN)!=source_protocol['source_train_sha256']:raise ValueError('Frozen model training corpus changed')
    embedding=read_json(source.OUT/'train_dense.npy.json')
    from semantic_encoder import MODEL_ID,REVISION
    expected_text_sha=hashlib.sha256(json.dumps((train.formula+' '+train.description).tolist(),ensure_ascii=False).encode()).hexdigest()
    matrix=np.load(source.OUT/'train_dense.npy',mmap_mode='r')
    if (embedding['model']!=MODEL_ID or embedding['revision']!=REVISION or
        embedding['backend']!='onnx_O3_fp32' or not embedding['complete'] or
        embedding['text_sha256']!=expected_text_sha or matrix.shape!=(len(train),384) or
        embedding['sha256']!=sha256(source.OUT/'train_dense.npy')):
        raise ValueError('Dense train matrix has invalid provenance, order, dimension or checksum')
    save(OUT/'retrieval_corpus_audit.json',{'rows':len(train),'source_split':'train','train_sha256':sha256(TRAIN),
        'text_order_sha256':expected_text_sha,'matrix_sha256':embedding['sha256'],'model':MODEL_ID,'revision':REVISION,
        'heldout_structures_in_train':'pending: candidate StructureMatcher exclusion has not run yet',
        'mof_qa_vectors_in_crystal_pool':False})
    raw_train=ROOT/'external/LLM-Prop/official_artifacts/extracted/TextEdge_v.1/train.csv'
    if not raw_train.exists():raise FileNotFoundError('Official checkpoint training inventory is required for the overlap audit')
    original_train=input_frame(raw_train)
    raw_validation=raw_train.parent/'validation.csv'
    original_validation=input_frame(raw_validation,allow_duplicate_ids=True)
    forbidden_ids=set(ledger['exclude_ids'])|set(train.material_id)|set(validation.material_id)|set(original_train.material_id)|set(original_validation.material_id)
    seen_text={text_key(t) for t in pd.concat([train.description,validation.description,original_train.description,original_validation.description])}
    pool=candidates.loc[~candidates.material_id.isin(forbidden_ids)&~candidates.description.map(text_key).isin(seen_text)].copy()
    train_compositions={composition_key(f) for f in pd.concat([train.formula,original_train.formula]).unique()}
    dev_compositions=train_compositions|{composition_key(f) for f in pd.concat([validation.formula,original_validation.formula]).unique()}
    novel=~pool.formula.map(composition_key).isin(dev_compositions)
    preliminary={'candidate_rows':len(candidates),'after_id_description_and_exposure_exclusions':len(pool),
        'strict_novel_composition_rows':int(novel.sum()),'known_composition_rows':int((~novel).sum()),
        'historical_input_screened_rows':len(ledger['input_screened_ids']),'requested':sizes,
        'selection_uses_test_targets_or_errors':False,'structure_equivalence_check':'not yet run',
        'status':'preliminary_eligibility',
        'missing_before_structure_audit':{'standard':max(0,sizes['standard']-int((~novel).sum())),
            'composition_ood':max(0,sizes['composition_ood']-int(novel.sum())),
            'total':max(0,sum(sizes.values())-len(pool))},
        'stress_eligibility':'not yet assessed; remaining row count does not prove stress/structure eligibility'}
    save(OUT/'eligibility_report.json',preliminary)
    if int(novel.sum())<sizes['composition_ood'] or int((~novel).sum())<sizes['standard'] or len(pool)<sum(sizes.values()):
        save(OUT/'eligibility_report.json',{**preliminary,'status':'blocked_insufficient_unused_candidates',
            'next_action':'Use an independently sourced candidate inventory with consistent labels and provenance; preserve existing caches and exposure exclusions.'})
        raise CohortEligibilityError(
            f"Aday={len(candidates)}, dislamalardan sonra={len(pool)}, yeni composition-OOD={int(novel.sum())}, "
            f"gereken OOD={sizes['composition_ood']}. Kurulum ve cache hatasi degil; katı yenilik kosulu saglanamadi.")
    print('[prepare] Selecting with inputs only; expensive structure checks resume from SQLite.',flush=True)
    models=joblib.load(source.OLD/'structured_models.joblib')
    # Selection thresholds are learned from TRAIN INPUT predictions, not test errors.
    proxy_path=OUT/'train_proxy_thresholds.json'
    if proxy_path.exists():thresholds=read_json(proxy_path)
    else:
        volume=models['volume'].predict(composition_features(train))
        thresholds={'predicted_volume_p75':float(np.quantile(volume,.75)),
                    'description_length_p75':float(train.description.str.len().quantile(.75))}
        save(proxy_path,thresholds)
    pool['volume_proxy']=models['volume'].predict(composition_features(pool));del models
    pool['comp_key']=pool.formula.map(composition_key)
    stress=(pool.volume_proxy>=thresholds['predicted_volume_p75'])|(pool.description.str.len()>=thresholds['description_length_p75'])
    definitions={'structural_stress':pool.loc[stress],
        'composition_ood':pool.loc[~pool.comp_key.isin(dev_compositions)],
        'standard':pool.loc[pool.comp_key.isin(train_compositions)]}
    config={'version':VERSION,'candidate_sha256':sha256(candidate_path),'sizes':sizes,'seed':args.seed,
            'sealed_labels_source':str(label_path),'sealed_labels_sha256':sha256(label_path),
            'thresholds':thresholds,'match_settings':MATCH_SETTINGS,'source_files':freeze_files(source_files),
            'exposure_ledger_sha256':sha256(OUT/'exposure_ledger.json')}
    if source_manifest is not None:config['source_manifest_sha256']=sha256(manifest_path)
    setup=OUT/'selection_config.json'
    if setup.exists() and read_json(setup)!=config:raise ValueError('Interrupted selection inputs changed; use a new output directory')
    save(setup,config)
    registry=StructureRegistry(OUT/'structure_audit.sqlite3')
    try:
        registry.add_source(TRAIN,'retrieval_train')
        registry.add_source(raw_train,'official_checkpoint_train')
        registry.add_source(source.DATA/'validation.csv','all_validation')
        registry.add_source(raw_validation,'official_checkpoint_validation')
        registry.add_source(raw_train.parent/'test.csv','raw_previous_test_exposures',only_ids=set(ledger['exclude_ids']))
        registry.add_source(source.DATA/'test.csv','previous_test_exposures',only_ids=set(ledger['exclude_ids']))
        for relative in sorted(ledger['files']):
            path=ROOT/relative
            if path.suffix.lower()!='.csv':continue
            header=pd.read_csv(path,nrows=0).columns
            if set(INPUT_COLUMNS).issubset(header):registry.add_source(path,'history:'+str(path.relative_to(ROOT)))
        reference_ids={str(r[0]) for r in registry.db.execute('select distinct mid from structures')}
        unknown=set(ledger['real_exposed_ids'])-reference_ids
        save(OUT/'historical_structure_coverage.json',{'real_exposed_ids':len(ledger['real_exposed_ids']),
            'unresolved_ids':sorted(unknown),'all_real_history_structures_resolved':not bool(unknown)})
        if unknown:raise ValueError('Historical real predictions lack auditable structures; see historical_structure_coverage.json')
        used=set();selected={};rejects={}
        # Reserve the stress cohort before standard/OOD sampling; no outcome-based
        # regrouping or selecting the best-performing cohort is permitted.
        for cohort in ('structural_stress','composition_ood','standard'):
            owner='publication:'+cohort
            previous=[r[0] for r in registry.db.execute('select mid from structures where owner=?',(owner,))]
            ids=list(previous);used.update(previous)
            frame=definitions[cohort].copy()
            frame['order']=frame.material_id.map(lambda x:digest([args.seed,cohort,str(x)]))
            for row in tqdm(frame.sort_values('order').itertuples(index=False),total=len(frame),desc='Blind structure screen '+cohort):
                if len(ids)>=sizes[cohort]:break
                if row.material_id in used:continue
                accepted,reason,reference=registry.accept(row)
                if not accepted:rejects[reason]=rejects.get(reason,0)+1;continue
                registry.add_row(row,owner);registry.db.commit()
                ids.append(row.material_id);used.add(row.material_id)
            selected[cohort]=ids
            save(OUT/'selection_progress.json',{'counts':{k:len(v) for k,v in selected.items()},'rejections':rejects})
            if len(ids)!=sizes[cohort]:
                save(OUT/'eligibility_report.json',{**preliminary,'status':'blocked_insufficient_structure_disjoint_rows',
                    'blocked_cohort':cohort,'accepted':{k:len(v) for k,v in selected.items()},'rejections':rejects})
                raise CohortEligibilityError('Insufficient structure-disjoint '+cohort+' rows; no relaxed substitute generated')
        frozen_inputs=[]
        for cohort in COHORTS:
            frame=candidates.set_index('material_id').loc[selected[cohort]].reset_index()
            model_inputs=strict_model_inputs(frame[['material_id','formula','description']])
            directory=OUT/'cohorts'/cohort;directory.mkdir(parents=True,exist_ok=True)
            write_csv(model_inputs,directory/f'{cohort}_blind.csv',synthetic=False,role='sealed publication inputs')
            # Structures are isolated from every model input, retained for audit only.
            write_csv(frame,directory/'structure_audit_inputs.csv',synthetic=False,role='structure audit only')
            frozen_inputs += [directory/f'{cohort}_blind.csv',directory/'structure_audit_inputs.csv']
        import importlib.metadata as metadata
        packages={name:metadata.version(name) for name in ('numpy','pandas','scipy','scikit-learn','pymatgen','torch','transformers','sentence-transformers')}
        protocol={'version':VERSION,'prepared_utc':datetime.now(timezone.utc).isoformat(),'cohorts':sizes,
            'candidate_source':str(candidate_path),'seed':args.seed,'bootstrap':args.bootstrap,'permutations':args.permutations,
            'sealed_labels_source':str(label_path),'sealed_labels_sha256':sha256(label_path),
            'label_read_phase':'score only, after ALL cohort predictions are committed',
            'strict_exposure_policy':'exclude IDs ever predicted/prepared or model-screened; train/validation structures also excluded',
            'index_domain':'TextEdge train only; MOF QA index is a separate experiment',
            'qwen_model':'qwen3:4b','qwen_model_digest':qwen_digest,
            'task_definition':'Property estimation conditional on structure-derived text, not prospective composition-only crystal discovery',
            'target_units':{'volume':'angstrom^3 per input unit cell','band_gap':'eV','is_gap_direct':'positive class = direct'},
            'external_source_manifest':source_manifest,
            'structure_match_settings':MATCH_SETTINGS,'structure_comparator':'ElementComparator (oxidation labels ignored)',
            'frozen_full_policy':str(stack.OUT/'router_policy_frozen.json'),
            'full_policy_refit':False,'source_v3_architecture_had_prior_test_feedback':True,
            'prior_test_cohorts_are_confirmatory':False,'bootstrap_cluster':'reduced composition',
            'statistical_tests':'two-sided paired cluster-mean losses + cluster AUC swap permutation; global Holm correction',
            'variants':ARMS,'packages':packages,
            'pretraining_exposure_limitation':'Local source overlap is audited; unknown pretraining/model-selection exposure of released models cannot be ruled out.',
            'frozen_files':freeze_files([*source_files,*frozen_inputs,candidate_path,label_path,raw_train,raw_validation,raw_train.parent/'test.csv',source.DATA/'validation.csv',
                OUT/'exposure_ledger.json',setup,proxy_path,*_code_paths()])}
        if source_manifest is not None:protocol['frozen_files'].update(freeze_files([manifest_path]))
        save(OUT/'protocol.json',protocol)
        save(OUT/'eligibility_report.json',{**preliminary,'structure_equivalence_check':'completed',
             'accepted':{k:len(v) for k,v in selected.items()},'rejections':rejects,'model_input_target_columns':[]})
        print('[prepare] Strict cohorts frozen. No candidate labels were loaded.',flush=True)
    finally:registry.close()

def _link(source_path,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha256(source_path)!=sha256(target):raise ValueError('Shared asset changed: '+target.name)
        return
    try:os.link(source_path,target)
    except OSError:shutil.copy2(source_path,target)

def shared_assets(directory):
    files=[source.OUT/'train_dense.npy',source.OUT/'hyde_trigger.json',source.OUT/'residual_train_blind.csv',
        source.OUT/'residual_train_labels.csv',source.OUT/'residual_train_dense.npy',source.OUT/'llmprop_residual_train.csv',
        *source.OUT.glob('residual_*.joblib')]
    for path in files:_link(path,directory/path.name)

@contextmanager
def source_root(directory):
    previous=source.OUT;source.OUT=directory
    try:yield
    finally:source.OUT=previous

@contextmanager
def feature_root(directory):
    # stack.meta_features otherwise writes every new dataset to v3/fresh_stress.
    # Isolate publication caches and never overwrite a completed v3 artifact.
    previous=stack.OUT;directory.mkdir(parents=True,exist_ok=True);stack.OUT=directory
    try:yield
    finally:stack.OUT=previous

def generate_inputs(split,directory):
    inputs=pd.read_csv(directory/f'{split}_blind.csv',keep_default_na=False);strict_model_inputs(inputs)
    shared_assets(directory)
    from semantic_encoder import cached_encode
    with source_root(directory):
        source.baseline(split,all_properties=True)
        cached_encode(source.texts(inputs),directory/f'{split}_dense.npy',max_tokens=254)
        source.retrieval_candidates(split);source.residual_candidates(split)

def arm_neighbors(split,directory):
    """Pure vector, pure element graph (ID tie breaks), conditional query+HyDE arms."""
    path=directory/'publication_neighbor_arms.npz'
    if path.exists():return dict(np.load(path))
    train=pd.read_csv(TRAIN,usecols=['material_id','formula',*PROPERTIES])
    inputs=pd.read_csv(directory/f'{split}_blind.csv',keep_default_na=False)
    if set(inputs.material_id)&set(train.material_id):raise ValueError('Evaluation ID in train corpus')
    corpus=np.load(source.OUT/'train_dense.npy',mmap_mode='r')
    query=np.load(directory/f'{split}_retrieval_dense.npy')
    hyde=np.array(query,copy=True);qwen=read_json(directory/f'qwen_{split}_decisions.json')
    active=[i for i,mid in enumerate(inputs.material_id) if qwen[mid].get('hypothesis','').strip()]
    if active:
        saved=np.load(directory/f'{split}_hyde_dense.npy')
        if len(saved)!=len(active):raise ValueError('HyDE query order/coverage mismatch')
        hyde[active]=saved
    comp=composition_features(train)[:,:-2];qcomp=composition_features(inputs)[:,:-2]
    labels=np.column_stack([numeric(train[p]).to_numpy(dtype=float) for p in PROPERTIES])
    result={};checkpoint=directory/'publication_neighbor_arms.checkpoint.npz';start=0
    if checkpoint.exists():
        result=dict(np.load(checkpoint));start=int(result.pop('completed').item())
    train_ids=train.material_id.to_numpy(dtype=str)
    for i in tqdm(range(start,len(inputs)),desc='Publication ablation neighbors '+split):
        dense=corpus@query[i];hs=corpus@hyde[i]
        graph=np.minimum(comp,qcomp[i]).sum(1)/np.maximum(np.maximum(comp,qcomp[i]).sum(1),1e-12)
        for arm,scores in [('Vector_augmented',dense),('ElementGraph_augmented',graph),('HyDE_augmented',.5*dense+.5*hs)]:
            # Stable ID tie breaking keeps the pure Graph arm free of dense ranks.
            order=np.lexsort((train_ids,-scores))[:32]
            neighbor_key=arm+'_neighbor_ids'
            if neighbor_key not in result:result[neighbor_key]=np.full((len(inputs),32),'',dtype='<U80')
            result[neighbor_key][i]=train_ids[order]
            for k in (4,8,16,32):
                for temperature in (.02,.1):
                    weights=np.exp((scores[order[:k]]-scores[order[0]])/temperature)
                    for p,prop in enumerate(PROPERTIES):
                        key=f'{arm}|{prop}|k{k}|t{temperature}'
                        if key not in result:result[key]=np.full(len(inputs),np.nan)
                        values=labels[order[:k],p];valid=np.isfinite(values)
                        if valid.any():result[key][i]=np.average(values[valid],weights=weights[valid])
        if (i+1)%10==0:npz(checkpoint,**result,completed=i+1)
    npz(path,**result)
    return result

def controls():
    protocol=_protocol();destination=OUT/'frozen_controls.json'
    if destination.exists():verify_files(read_json(destination)['artifacts']);print('[cache] Frozen ablation controls loaded',flush=True);return
    if (OUT/'all_predictions_frozen.json').exists() or any((OUT/'cohorts'/c/'predictions.csv').exists() for c in COHORTS):
        raise ValueError('Never refit missing controls after test predictions')
    directory=OUT/'validation_controls';directory.mkdir(exist_ok=True)
    _link(source.OUT/'validation_blind.csv',directory/'validation_source_with_audit_fields.csv')
    original=pd.read_csv(source.OUT/'validation_blind.csv',keep_default_na=False)
    strict_model_inputs(original[['material_id','formula','description']])
    # Reuse validation model/Qwen/dense files; none are new evaluation rows.
    for path in source.OUT.glob('*validation*'):
        if path.is_file() and path.name!='validation_blind.csv':_link(path,directory/path.name)
    write_csv(original[['material_id','formula','description']],directory/'validation_blind.csv',synthetic=False)
    neighbors=arm_neighbors('validation',directory)
    labels=pd.read_csv(source.OUT/'validation_labels.csv').set_index('material_id').loc[original.material_id]
    base=pd.read_csv(source.OUT/'llmprop_validation.csv').set_index('material_id').loc[original.material_id]
    rules={}
    from sklearn.metrics import roc_auc_score
    for arm in NEIGHBOR_ARMS:
        rules[arm]={}
        for prop in PROPERTIES:
            y=numeric(labels[prop]).to_numpy(dtype=float);b=base['prediction_'+prop].to_numpy()
            best=None
            for k in (4,8,16,32):
                for temp in (.02,.1):
                    values=neighbors[f'{arm}|{prop}|k{k}|t{temp}'];valid=np.isfinite(y)
                    for weight in (0.,.1,.25,.5,1.):
                        pred=np.where(np.isfinite(values),b+weight*(values-b),b)
                        if prop=='is_gap_direct':
                            if len(np.unique(y[valid]))<2:raise ValueError('Validation classes insufficient to freeze ablations')
                            score=-float(roc_auc_score(y[valid],pred[valid]))
                        else:score=float(np.mean(np.abs(y[valid]-pred[valid])))
                        choice=(score,weight,k,temp)
                        if best is None or choice<best:best=choice
            rules[arm][prop]={'weight':best[1],'k':best[2],'temperature':best[3]}
    X,nearest,names,ids=stack.meta_features('validation')
    from sklearn.linear_model import QuantileRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    b=base.loc[ids,'prediction_volume'].to_numpy()
    y=numeric(labels.loc[ids,'volume']).to_numpy(dtype=float);valid=np.isfinite(y)
    calibration=make_pipeline(StandardScaler(),QuantileRegressor(quantile=.5,alpha=.1,solver='highs'))
    calibration.fit(_calibration_design(b)[valid],(y-b)[valid])
    calibration_path=OUT/'calibrated_llmprop.joblib';dump(calibration_path,calibration)
    structured=joblib.load(source.OLD/'structured_models.joblib');cx=composition_features(original)
    structured_rules={}
    for prop in PROPERTIES:
        b=base['prediction_'+prop].to_numpy();y=numeric(labels[prop]).to_numpy(dtype=float);valid=np.isfinite(y)
        expert=structured[prop].predict_proba(cx)[:,1] if prop=='is_gap_direct' else structured[prop].predict(cx)
        choices=[]
        for weight in (0.,.1,.25,.5,1.):
            pred=b+weight*(expert-b)
            score=-roc_auc_score(y[valid],pred[valid]) if prop=='is_gap_direct' else np.mean(np.abs(y[valid]-pred[valid]))
            choices.append((float(score),weight))
        structured_rules[prop]=min(choices)[1]
    frozen=read_json(stack.OUT/'router_policy_frozen.json');stack.verify(frozen);models={}
    removed_features={}
    for arm in DROP_ARMS:
        if arm=='Full_minus_VectorChannel':prefixes=('vector_','embedding_','hybrid_','expert_disagreement')
        elif arm=='Full_minus_GraphChannels':prefixes=('graph_','hybrid_','hyde_','expert_disagreement')
        else:prefixes=('hyde_','hybrid_','qwen_hyde_present','expert_disagreement')
        indices=[i for i,name in enumerate(names) if not name.startswith(prefixes)]
        removed_features[arm]=[name for name in names if name.startswith(prefixes)]
        yy=numeric(labels.loc[ids,'volume']).to_numpy(dtype=float);valid=np.isfinite(yy)
        # Fixed v3 winning estimator settings; no test-based hyperparameter search.
        path=OUT/(arm+'.joblib')
        if not path.exists():
            model=stack._fit(frozen['model_spec'],X[valid][:,indices],yy[valid]-X[valid,0],[names[i] for i in indices])
            dump(path,{'indices':indices,'model':model})
        models[arm]=str(path)
    artifacts=freeze_files([*map(Path,models.values()),calibration_path,directory/'publication_neighbor_arms.npz',
        source.OUT/'validation_labels.csv',OUT/'protocol.json'])
    save(destination,{'rules':rules,'channel_models':models,'artifacts':artifacts,
        'calibration_model':str(calibration_path),'structured_rules':structured_rules,'removed_features':removed_features,
        'trained_on':'validation only','full_router_retrained':False,
        'interpretation':'Augmentation baselines use validation-frozen weights. Leave-channel-out models are refit on validation with fixed v3 estimator settings; these remove channels and their hybrid descendants, not every use of dense technology.'})

def _calibration_design(values):
    x=np.asarray(values,dtype=float)/500.
    return np.column_stack([x,*[np.maximum(0,x-k) for k in (.25,.5,1.,2.)]])

def predict():
    protocol=_protocol();control=read_json(OUT/'frozen_controls.json');verify_files(control['artifacts'])
    freeze_path=OUT/'all_predictions_frozen.json'
    if freeze_path.exists():verify_files(read_json(freeze_path)['artifacts']);print('[cache] All blind predictions already frozen',flush=True);return
    from qwen_research_cache import model_digest
    if model_digest()!=protocol['qwen_model_digest']:raise ValueError('qwen3:4b tag now points to weights different from frozen v3 training features')
    full_policy=read_json(stack.OUT/'router_policy_frozen.json');stack.verify(full_policy)
    full_model=joblib.load(stack.OUT/'stacked_model.joblib')
    structured=joblib.load(source.OLD/'structured_models.joblib');files=[]
    for cohort in COHORTS:
        directory=OUT/'cohorts'/cohort;target=directory/'predictions.csv'
        if target.exists() and Path(str(target)+'.manifest.json').exists():
            manifest=read_json(str(target)+'.manifest.json')
            if sha256(target)!=manifest['sha256']:raise ValueError('Committed publication predictions changed')
            files.append(target);continue
        generate_inputs(cohort,directory)
        decisions=read_json(directory/f'qwen_{cohort}_decisions.json')
        if {item['model_digest'] for item in decisions.values()}!={protocol['qwen_model_digest']}:
            raise ValueError('Publication Qwen cache digest differs from the frozen model')
        neighbor=arm_neighbors(cohort,directory)
        with feature_root(directory/'stack_features'):
            X,nearest,names,ids=stack.meta_features(cohort,directory)
        if names!=full_policy['feature_names']:raise ValueError('Frozen stack feature schema differs')
        base=pd.read_csv(directory/f'llmprop_{cohort}.csv').set_index('material_id').loc[ids]
        result=pd.DataFrame({'material_id':ids})
        for prop in PROPERTIES:result[f'LLM_Prop::{prop}']=base['prediction_'+prop].to_numpy()
        for arm in NEIGHBOR_ARMS:
            for prop in PROPERTIES:
                r=control['rules'][arm][prop];b=result[f'LLM_Prop::{prop}'].to_numpy()
                values=neighbor[f'{arm}|{prop}|k{r["k"]}|t{r["temperature"]}']
                result[f'{arm}::{prop}']=np.where(np.isfinite(values),b+r['weight']*(values-b),b)
        frame=pd.read_csv(directory/f'{cohort}_blind.csv',keep_default_na=False)
        cx=composition_features(frame)
        for prop in PROPERTIES:
            b=result[f'LLM_Prop::{prop}'].to_numpy()
            result[f'Calibrated_LLM_Prop::{prop}']=b
            expert=structured[prop].predict_proba(cx)[:,1] if prop=='is_gap_direct' else structured[prop].predict(cx)
            result[f'Structured_augmented::{prop}']=b+control['structured_rules'][prop]*(expert-b)
        calibration=joblib.load(control['calibration_model']);b=result['LLM_Prop::volume'].to_numpy()
        result['Calibrated_LLM_Prop::volume']=np.maximum(0,b+calibration.predict(_calibration_design(b)))
        direct=.5*result['LLM_Prop::is_gap_direct'].to_numpy()+.5*structured['is_gap_direct'].predict_proba(cx)[:,1]
        for arm in ('Frozen_full_router',*DROP_ARMS):
            if arm=='Frozen_full_router':correction=stack._predict(full_model,X)
            else:
                saved=joblib.load(control['channel_models'][arm]);correction=stack._predict(saved['model'],X[:,saved['indices']])
            values,_=stack._route(X[:,0],correction,nearest,full_policy['rule'])
            result[f'{arm}::volume']=values;result[f'{arm}::band_gap']=result['LLM_Prop::band_gap']
            result[f'{arm}::is_gap_direct']=direct
        if not np.isfinite(result.drop(columns='material_id').to_numpy()).all():raise ValueError('Incomplete predictions; no scored-row cherry picking')
        write_csv(result,target,synthetic=False,protocol_sha256=sha256(OUT/'protocol.json'),controls_sha256=sha256(OUT/'frozen_controls.json'))
        files.append(target)
    _protocol();verify_files(control['artifacts'])
    save(freeze_path,{'artifacts':freeze_files([*files,OUT/'protocol.json',OUT/'frozen_controls.json']),
        'frozen_utc':datetime.now(timezone.utc).isoformat(),'candidate_labels_loaded':False})
    print('[predict] ALL cohorts and variants frozen. Labels may now be scored in a separate process.',flush=True)

def _tables(reports):
    md=['| Cohort | Target | Method | N | MAE / AUC | RMSE | R2 | MedAE | Gain % | MAE/AUC CI95 | Cluster Wilcoxon Holm p |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
    tex=[r'\begin{tabular}{lllrrrrrr}',r'\hline',r'Cohort & Target & Method & N & MAE/AUC & RMSE & $R^2$ & MedAE & Gain (\%) \\',r'\hline']
    def f(x):return '--' if x is None else f'{x:.5g}'
    for cohort,report in reports.items():
        for prop,methods in report['properties'].items():
            for arm,item in methods.items():
                if item.get('status')!='complete':continue
                m=item['challenger'];key='ROC_AUC' if prop=='is_gap_direct' else 'MAE';ci=item['metric_ci95'].get(key)
                interval='--' if ci is None else f'[{f(ci[0])}, {f(ci[1])}]'
                p=item['primary_cluster_paired_tests'].get('wilcoxon_p_holm')
                md.append(f"| {cohort} | {prop} | {arm} | {item['n']} | {f(m.get(key))} | {f(m.get('RMSE'))} | {f(m.get('R2'))} | {f(m.get('MedAE'))} | {f(item.get('gain_percent'))} | {interval} | {f(p)} |")
                escape=lambda s:s.replace('_',r'\_')
                tex.append(' & '.join([escape(cohort),escape(prop),escape(arm),str(item['n']),f(m.get(key)),f(m.get('RMSE')),f(m.get('R2')),f(m.get('MedAE')),f(item.get('gain_percent'))])+r' \\')
    tex += [r'\hline',r'\end{tabular}']
    (OUT/'paper_tables.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    (OUT/'paper_tables.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    ci_md=['| Cohort | Target | Method | Metric | Estimate | CI95 | Improvement CI95 |',
           '|---|---|---|---|---:|---|---|']
    ci_tex=[r'\begin{tabular}{llllrll}',r'\hline',r'Cohort & Target & Method & Metric & Estimate & CI95 & Improvement CI95 \\',r'\hline']
    p_md=['| Cohort | Target | Method | Cluster Wilcoxon Holm p | Cluster paired-t Holm p | Cluster AUC permutation Holm p |',
          '|---|---|---|---:|---:|---:|']
    p_tex=[r'\begin{tabular}{lllrrr}',r'\hline',r'Cohort & Target & Method & Wilcoxon Holm $p$ & Paired-$t$ Holm $p$ & AUC swap Holm $p$ \\',r'\hline']
    def interval(value):return '--' if value is None else '['+f(value[0])+', '+f(value[1])+']'
    def esc(value):return str(value).replace('_',r'\_').replace('%',r'\%')
    for cohort,report in reports.items():
        combined={p:dict(methods) for p,methods in report['properties'].items()}
        for prop,contrasts in report.get('ablation_contrasts',{}).items():
            combined[prop].update({'Full_vs_'+arm:values for arm,values in contrasts.items()})
        for prop,methods in combined.items():
            for arm,item in methods.items():
                if item.get('status')!='complete':continue
                for metric,value in item['challenger'].items():
                    row=[cohort,prop,arm,metric,f(value),interval(item['metric_ci95'][metric]),interval(item['improvement_ci95'][metric])]
                    ci_md.append('| '+' | '.join(row)+' |');ci_tex.append(' & '.join(map(esc,row))+r' \\')
                row=[cohort,prop,arm,'Gain %',f(item.get('gain_percent')),interval(item.get('gain_percent_ci95')),'--']
                ci_md.append('| '+' | '.join(row)+' |');ci_tex.append(' & '.join(map(esc,row))+r' \\')
                tests=item['primary_cluster_paired_tests']
                row=[cohort,prop,arm,f(tests.get('wilcoxon_p_holm')),f(tests.get('paired_t_p_holm')),f(item.get('auc_paired_cluster_permutation_p_holm'))]
                p_md.append('| '+' | '.join(row)+' |');p_tex.append(' & '.join(map(esc,row))+r' \\')
    ci_tex += [r'\hline',r'\end{tabular}'];p_tex += [r'\hline',r'\end{tabular}']
    (OUT/'confidence_intervals.md').write_text('\n'.join(ci_md)+'\n',encoding='utf-8')
    (OUT/'confidence_intervals.tex').write_text('\n'.join(ci_tex)+'\n',encoding='utf-8')
    (OUT/'significance_tables.md').write_text('\n'.join(p_md)+'\n',encoding='utf-8')
    (OUT/'significance_tables.tex').write_text('\n'.join(p_tex)+'\n',encoding='utf-8')

def score(args):
    protocol=_protocol();frozen=read_json(OUT/'all_predictions_frozen.json');verify_files(frozen['artifacts'])
    verify_files(read_json(OUT/'frozen_controls.json')['artifacts'])
    label_path=Path(args.labels or protocol['sealed_labels_source']).resolve()
    if sha256(label_path)!=protocol['sealed_labels_sha256']:raise ValueError('Sealed labels changed after protocol freeze')
    # The only candidate-label read in the benchmark, after every prediction hash.
    labels=pd.read_csv(label_path,usecols=['material_id',*PROPERTIES]).set_index('material_id')
    if labels.index.has_duplicates:raise ValueError('Duplicate sealed-label IDs')
    reports={}
    for cohort in COHORTS:
        directory=OUT/'cohorts'/cohort;pred=pd.read_csv(directory/'predictions.csv')
        if not set(pred.material_id).issubset(labels.index):raise ValueError('Missing sealed labels')
        truth=labels.loc[pred.material_id];inputs=pd.read_csv(directory/f'{cohort}_blind.csv')
        if inputs.material_id.tolist()!=pred.material_id.tolist():raise ValueError('Prediction/cluster identity mismatch')
        clusters=inputs.formula.map(composition_key).to_numpy(dtype=str)
        properties={};ablation_contrasts={}
        for prop in PROPERTIES:
            y=numeric(truth[prop]).to_numpy(dtype=float);properties[prop]={}
            for arm in tqdm(ARMS,desc=cohort+' paired metrics '+prop):
                path=directory/(arm+'_'+prop+'_statistics.json')
                signature={'predictions':sha256(directory/'predictions.csv'),'labels':sha256(label_path),
                           'protocol':sha256(OUT/'protocol.json'),'method':arm,'property':prop}
                if path.exists():
                    cached=read_json(path)
                    if cached['signature']!=signature:raise ValueError('Frozen scoring inputs changed')
                    result=cached['result']
                else:
                    result=paired_statistics(y,pred[f'LLM_Prop::{prop}'],pred[f'{arm}::{prop}'],clusters,
                        classification=prop=='is_gap_direct',bootstrap=protocol['bootstrap'],permutations=protocol['permutations'],seed=protocol['seed'])
                    save(path,{'signature':signature,'result':result})
                properties[prop][arm]=result
            ablation_contrasts[prop]={}
            for dropped in tqdm(DROP_ARMS,desc=cohort+' full-vs-ablation '+prop):
                path=directory/('Full_vs_'+dropped+'_'+prop+'_statistics.json')
                signature={'predictions':sha256(directory/'predictions.csv'),'labels':sha256(label_path),
                    'protocol':sha256(OUT/'protocol.json'),'reference':dropped,'challenger':'Frozen_full_router','property':prop}
                if path.exists():
                    cached=read_json(path)
                    if cached['signature']!=signature:raise ValueError('Ablation scoring inputs changed')
                    result=cached['result']
                else:
                    result=paired_statistics(y,pred[f'{dropped}::{prop}'],pred[f'Frozen_full_router::{prop}'],clusters,
                        classification=prop=='is_gap_direct',bootstrap=protocol['bootstrap'],permutations=protocol['permutations'],seed=protocol['seed'])
                    result.update(contrast_reference=dropped,contrast_challenger='Frozen_full_router')
                    save(path,{'signature':signature,'result':result})
                ablation_contrasts[prop][dropped]=result
        reports[cohort]={'rows':len(pred),'properties':properties,'ablation_contrasts':ablation_contrasts,
            'common_label_counts':{p:int(numeric(truth[p]).notna().sum()) for p in PROPERTIES}}
    comparisons=holm_adjust(reports)
    report={'protocol':protocol,'cohorts':reports,'holm_family_size':comparisons,'sealed_labels_sha256':sha256(label_path),
        'full_router_refit':False,'labels_opened_after_all_predictions':True,
        'interpretation':'Confirmatory only under the recorded exposure/structure audit and preregistered cohorts. Cohort-conditional estimates, not a temporal/external MP replication.',
        'limitations':['Local artifacts cannot certify unknown external pretraining exposures.',
                       'Structure equivalence is conditional on the recorded matcher tolerances and species handling.',
                       'Augmentation baselines and leave-channel-out refits answer different ablation questions.']}
    save(OUT/'evaluation.json',report);_tables(reports)
    print('[complete]',OUT/'evaluation.json',flush=True)

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','controls','predict','score'])
    parser.add_argument('--output',default=str(OUT));parser.add_argument('--candidates',default=str(source.DATA/'test.csv'))
    parser.add_argument('--labels');parser.add_argument('--standard',type=int,default=1000)
    parser.add_argument('--source-manifest')
    parser.add_argument('--ood',type=int,default=500);parser.add_argument('--stress',type=int,default=500)
    parser.add_argument('--bootstrap',type=int,default=2000);parser.add_argument('--permutations',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=731);args=parser.parse_args()
    OUT=Path(args.output).resolve()
    if not OUT.is_relative_to(ROOT):raise ValueError('Publication output must stay inside the project for auditable relative cache paths')
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['TEXTEDGE_PUBLICATION_MODE']='1'
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings('error',category=InconsistentVersionWarning)
    from threadpoolctl import threadpool_limits
    with FileLock(str(OUT/'run.lock'),timeout=1),threadpool_limits(limits=4):
        if args.phase=='prepare':prepare(args)
        elif args.phase=='controls':controls()
        elif args.phase=='predict':predict()
        else:score(args)

if __name__=='__main__':
    try:main()
    except CohortEligibilityError as exc:
        print('\n[UYGUNLUK DURUSU] '+str(exc),flush=True)
        print('Rapor: '+str(OUT/'eligibility_report.json'),flush=True)
        print('Yeni tahmin/egitim veya etiket degerlendirmesi baslatilmadi. Mevcut cache korunuyor.',flush=True)
        sys.exit(3)
