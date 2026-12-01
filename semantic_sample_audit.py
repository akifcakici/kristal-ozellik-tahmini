"""Precommit an input-defined composition-OOD proxy, without target-based selection."""
import argparse, json
import pandas as pd
from semantic_volume_experiment import OUT, DATA, OLD, choose, evaluate, baseline, texts
from textedge_router.common import read_rows, write_json, write_csv, blind_features, PROPERTIES, sha256, read_json
from textedge_router.composition import fractional_composition
from semantic_encoder import cached_encode
import hashlib,joblib,numpy as np
from textedge_router.structured_predictor import features

def composition_key(formula):
    return tuple(sorted((element,round(value,8)) for element,value in fractional_composition(formula).items()))

def prepare():
    target=OUT/'sample_alignment_audit.json'
    if target.exists():return read_json(target)
    if (OUT/'router_policy_frozen.json').exists():raise ValueError('OOD sample must be committed before policy freeze')
    train=pd.read_csv(DATA/'train.csv',usecols=['formula'])
    known={composition_key(f) for f in train.formula.unique()}
    data=read_rows(DATA/'test.csv');keys=data.formula.map(composition_key)
    exclude=set(read_rows(OUT/'test_blind.csv').material_id)|set(read_rows(OUT/'confirmation_blind.csv').material_id)
    eligible=data.loc[~keys.isin(known)&~data.material_id.isin(exclude)]
    selected=choose(eligible,min(300,len(eligible)),'semantic-v2-composition-ood:')
    if len(selected)<100:raise ValueError('Insufficient composition-OOD examples for the declared proxy')
    write_csv(blind_features(selected),OUT/'composition_ood_blind.csv',synthetic=False)
    write_csv(selected[['material_id',*PROPERTIES]],OUT/'composition_ood_labels.csv',synthetic=False)
    audit={'historical_report':'RouterRapor.pdf, 19 October 2026',
        'historical_sample_ids_or_seed_found':False,
        'historical_clues':{'devir_snapshot':'2026.04.13','source':'Materials Project Summary API',
            'inventory_rows':154377,'lockbox_rows':5000,'old_script_offsets':[250,750],
            'old_script_limit':500,'old_script_output_limit':150,'robocrys_minimum_coverage':.30,
            'old_script_source':'run_mp_external_confirm150.ps1'},
        'pdf_300_baseline_volume_mae':248.04,'pdf_300_router_volume_mae':231.01,
        'known_limit':'PDF has aggregate errors, not covariate distribution or IDs. Cannot infer an equivalent sample from MAE.',
        'public_proxy':'previously unused TextEdge test rows whose normalized elemental fractions are absent from training',
        'proxy_is_historical_MP_snapshot':False,'proxy_selection_uses_target_values':False,
        'eligible_proxy_rows':len(eligible),'selected_proxy_rows':len(selected),
        'proxy_blind_sha256':sha256(OUT/'composition_ood_blind.csv'),
        'proxy_disjoint_from_prior_and_new_confirmation':True}
    return write_json(target,audit)


def prepare_high_volume_proxy(output):
    """New input-defined OOD tail; never select by measured error or test volume."""
    from pathlib import Path
    directory=Path(output);directory.mkdir(parents=True,exist_ok=True)
    target=directory/'selection.json'
    if target.exists():
        saved=read_json(target)
        if sha256(directory/'stress_blind.csv')!=saved['blind_sha256']:raise ValueError('Frozen stress sample changed')
        return saved
    if (directory.parent/'router_policy_frozen.json').exists():
        raise ValueError('Commit the new OOD selection before fitting/freezing the v3 policy')
    print('[OOD] Selecting new high-volume composition-OOD inputs; labels are not read.',flush=True)
    model_path=OLD/'structured_models.joblib'
    train=pd.read_csv(DATA/'train.csv',usecols=['formula'])
    known={composition_key(f) for f in train.formula.unique()}
    columns=['material_id','formula','description','cif_structure']
    source=pd.read_csv(DATA/'test.csv',usecols=lambda c:c in columns,keep_default_na=False)
    excluded=set()
    for split in ('test','confirmation','composition_ood'):
        excluded.update(read_rows(OUT/f'{split}_blind.csv').material_id)
    novel=~source.formula.map(composition_key).isin(known)
    pool=source.loc[novel&~source.material_id.isin(excluded)].copy()
    usable=pool.description.str.strip().str.len().ge(80)
    coverage=float(usable.mean()) if len(pool) else 0.
    if coverage<.30:raise ValueError('Usable source-description coverage below the predeclared 0.30 pool threshold')
    pool=pool.loc[usable].copy()
    models=joblib.load(model_path)
    # This predictor was trained on train labels only. No evaluation label/error
    # is used to choose a harder cohort or to target a particular MAE.
    predicted=np.maximum(0,models['volume'].predict(features(pool)))
    del models
    cutoff=float(np.quantile(predicted,.75))
    pool['predicted_volume_proxy']=predicted
    tail=pool.loc[pool.predicted_volume_proxy.ge(cutoff)].copy()
    order=tail.material_id.map(lambda x:hashlib.sha256(('semantic-v3-input-tail:'+x).encode()).hexdigest())
    selected=tail.loc[order.sort_values().index[:300]]
    if len(selected)<100:raise ValueError('Insufficient unseen high-volume OOD inputs')
    write_csv(blind_features(selected),directory/'stress_blind.csv',synthetic=False)
    selector={'version':3,'rows':len(selected),'eligible_novel_rows':len(pool),
        'selection_uses_evaluation_labels':False,'selection_uses_measured_baseline_error':False,
        'volume_proxy':'train-only composition model; predicted top quartile, fixed ID hash sampling',
        'predicted_volume_cutoff':cutoff,'proxy_model_sha256':sha256(model_path),
        'source_sha256':sha256(DATA/'test.csv'),'blind_sha256':sha256(directory/'stress_blind.csv'),
        'composition_disjoint_from_training':True,'disjoint_from_all_v2_evaluations':True,
        'usable_description_coverage':coverage,'minimum_pool_coverage':.30,
        'historical_offsets':[250,750],'historical_offsets_applied':False,
        'historical_inventory_recovered':False,'historical_sample_matched':False,
        'historical_volume_mae_reference':248.04,'historical_router_mae_reference':231.01,
        'historical_gain_reference_percent':6.87,
        'interpretation':'Input-defined new stress test. Its actual baseline MAE is measured after prediction; 248.04 is not imposed.'}
    return write_json(target,selector)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluate',action='store_true')
    p.add_argument('--high-volume-v3',action='store_true');args=p.parse_args()
    if args.high_volume_v3:
        print(json.dumps(prepare_high_volume_proxy(OUT.parent/'semantic_v3/high_volume_assets'),indent=2),flush=True)
        raise SystemExit(0)
    print(json.dumps(prepare(),indent=2),flush=True)
    if args.evaluate:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            data=read_rows(OUT/'composition_ood_blind.csv')
            cached_encode(texts(data),OUT/'composition_ood_dense.npy',max_tokens=254)
            evaluate('composition_ood',read_json(OUT/'router_policy_frozen.json'))
