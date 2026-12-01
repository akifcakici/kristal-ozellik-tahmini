"""Validation-only gating with an independent holdout and fail-closed fallback."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .common import PROPERTIES,ROOT,read_json,write_json,write_csv,read_rows,sha256,numeric
from .fusion_validation import calibration_mask
from .metrics import metric,paired_report

EXPERT_FILES={
    'llm_prop':'llmprop_{split}_full.csv','vector':'vector_knn_{split}_full_k4.csv',
    'hybrid':'hybrid_knn_{split}_full.csv','hyde':'hyde_{split}_conditional.csv',
    'graph':'graph_knn_{split}_full.csv','structured':'structured_{split}_full.csv',
}


def _feature_frame(frame):
    # Allowlist only: gold values, expected errors and correctness cannot enter gates.
    prefixes=('prediction_', 'vector_', 'hybrid_', 'hyde_', 'graph_', 'structured_', 'lexical_')
    columns=[c for c in frame if c.startswith(prefixes) and not any(v in c for v in ('expected','error','correct','gold','target'))]
    return frame[columns].apply(pd.to_numeric,errors='coerce')


def load_experts(results_dir,split):
    root=Path(results_dir); frames={}
    for method,pattern in EXPERT_FILES.items():
        path=root/pattern.format(split=split)
        if path.exists():
            df=read_rows(path).set_index('material_id')
            frames[method]=df[[c for c in df if c.startswith('prediction_')]]
    if 'llm_prop' not in frames:
        # Old scripts save official per-property files separately.
        parts=[]
        for prop in PROPERTIES:
            path=root/f'llmprop_{split}_{prop}.csv'
            if path.exists():parts.append(read_rows(path).set_index('material_id')[[f'prediction_{prop}']])
        if len(parts)==3:frames['llm_prop']=pd.concat(parts,axis=1,join='inner')
    if 'llm_prop' not in frames:raise FileNotFoundError('LLM-Prop baseline predictions missing')
    return frames


def _source_hashes(results,split):
    paths=[Path(results)/pattern.format(split=split) for pattern in EXPERT_FILES.values()]
    paths += list(Path(results).glob(f'llmprop_{split}_*.csv'))
    return {p.name:sha256(p) for p in paths if p.exists()}


def freeze(results_dir,validation_path,output_policy,output_model=None,*,synthetic=False):
    data=read_rows(validation_path).set_index('material_id')
    synthetic=synthetic or bool('synthetic' in data and data.synthetic.astype(str).str.lower().eq('true').any())
    frames=load_experts(results_dir,'validation');base=frames['llm_prop'].reindex(data.index)
    if base.isna().any().any():raise ValueError('Baseline validation coverage incomplete')
    cal=calibration_mask(data.index);hold=~cal;routes={}
    if cal.sum()<2 or hold.sum()<2:raise ValueError('Insufficient calibration/holdout rows')
    for prop in PROPERTIES:
        y=numeric(data[prop]);baseline=numeric(base[f'prediction_{prop}'])
        candidates=[]
        for method,frame in frames.items():
            if method=='llm_prop':continue
            pred=numeric(frame.reindex(data.index).get(f'prediction_{prop}',pd.Series(np.nan,index=data.index)))
            # Missing challenger predictions use safe baseline, including inactive HyDE.
            pred=pred.fillna(baseline);valid=cal&y.notna().to_numpy()
            if not valid.any() or (prop=='is_gap_direct' and y[valid].nunique()<2):continue
            score=metric(y[valid],pred[valid],prop)
            candidates.append(((-score if prop=='is_gap_direct' else score),method,pred))
        selected='safe_baseline';report=None
        if candidates:
            _,method,pred=min(candidates,key=lambda v:(v[0],v[1]))
            report=paired_report(y[hold],baseline[hold],pred[hold],prop,iterations=1000)
            ci=report.get('improvement_ci95')
            if ci and ci[0]>0:selected=method
        routes[prop]={'selected':selected,'activated':selected!='safe_baseline','holdout':report,
                      'available_error_models':list(frames),'expert_llmprop_baseline_weights':{
                          m:0. if m==selected else 1. for m in frames}}
    policy={'schema_version':'reconstructed-1','synthetic':synthetic,'selection_data':'validation_only',
            'test_labels_used':False,'calibration_rows':int(cal.sum()),'holdout_rows':int(hold.sum()),
            'routes':routes,'validation_sha256':sha256(validation_path),
            'artifact_sha256':_source_hashes(results_dir,'validation')}
    if output_model:
        Path(output_model).parent.mkdir(parents=True,exist_ok=True)
        joblib.dump({'model_type':'validation_selected_route_table','routes':routes,
                     'test_labels_used':False},output_model)
        policy['model_sha256']=sha256(output_model)
        policy['model_path']=str(Path(output_model).resolve())
    write_json(output_policy,policy)
    return policy


def predict(results_dir,policy_path,output,split='test',*,labels_path=None,blind=True):
    policy=read_json(policy_path);frames=load_experts(results_dir,split)
    if policy.get('model_path'):
        if sha256(policy['model_path'])!=policy['model_sha256']:raise ValueError('Frozen router model changed')
    baseline=frames['llm_prop'];out=pd.DataFrame({'material_id':baseline.index})
    # Check frozen calibration artifacts when available, so editing them cannot silently change provenance.
    for name,digest in policy.get('artifact_sha256',{}).items():
        path=Path(results_dir)/name
        if path.exists() and sha256(path)!=digest:raise ValueError(f'Frozen artifact changed: {name}')
    for prop in PROPERTIES:
        base=numeric(baseline[f'prediction_{prop}']).to_numpy();method=policy['routes'][prop]['selected']
        if not np.isfinite(base).all():raise ValueError('Non-finite safe baseline')
        values=base.copy();chosen=np.array(['safe_baseline']*len(base),dtype=object)
        if method!='safe_baseline':
            if method not in frames:raise FileNotFoundError(f'Activated expert missing: {method}')
            expert=numeric(frames[method].reindex(baseline.index)[f'prediction_{prop}']).to_numpy()
            mask=np.isfinite(expert);values[mask]=expert[mask];chosen[mask]=method
        out[f'safe_baseline_{prop}']=base;out[f'router_{prop}']=values;out[f'selected_method_{prop}']=chosen
        for expert,frame in frames.items():
            out[f'prediction_{expert}_{prop}']=numeric(frame.reindex(baseline.index)[f'prediction_{prop}']).to_numpy()
    write_csv(out,output,synthetic=policy.get('synthetic',False),policy_sha256=sha256(policy_path),
              labels_used_in_routing=False,split=split,artifact_sha256=_source_hashes(results_dir,split))
    # Evaluation is a separate operation and never alters the frozen prediction file.
    if not blind:
        if labels_path is None:raise ValueError('Explicit labels path required for evaluation')
        from .external_lockbox_evaluate import evaluate
        evaluate(output,labels_path,Path(str(output)+'.evaluation.json'))
    return out


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    for cmd in ('freeze','evaluate'):
        sub=s.add_parser(cmd);sub.add_argument('--results-dir',required=True);sub.add_argument('--old-policy')
        if cmd=='freeze':
            sub.add_argument('--output-policy',required=True);sub.add_argument('--output-model');sub.add_argument('--validation')
            sub.add_argument('--selection-data',default='validation_only');sub.add_argument('--synthetic',action='store_true')
        else:
            sub.add_argument('--policy',required=True);sub.add_argument('--model');sub.add_argument('--output',required=True)
            sub.add_argument('--blind',action='store_true');sub.add_argument('--split',default='test');sub.add_argument('--labels')
    a=p.parse_args()
    if a.command=='freeze':freeze(a.results_dir,a.validation or ROOT/'data/textedge_protocols/leakage_clean/validation.csv',a.output_policy,a.output_model,synthetic=a.synthetic)
    else:predict(a.results_dir,a.policy,a.output,a.split,labels_path=a.labels,blind=not bool(a.labels))


if __name__=='__main__':main()
