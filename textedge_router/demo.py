"""Complete reproducible offline experiment with separated labels and frozen policy."""
import argparse
from pathlib import Path
import pandas as pd
from .common import ROOT,PROPERTIES,read_rows,write_csv,write_json,blind_features
from .bootstrap import bootstrap
from .retrieval import build_dense_index,run_expert
from .llmprop_inference import predict_rows
from .structured_predictor import train_model,predict as structured_predict
from .hyde_predictor import fit_trigger,generate
from .prediction_router_v2 import freeze,predict,EXPERT_FILES
from .external_lockbox_evaluate import evaluate
from .audit import audit_splits


def run_demo(root=ROOT):
    root=Path(root);bootstrap(root)
    from build_demo_mof_index import build_demo_graph
    build_demo_graph(root)
    data=root/'data/textedge_protocols/leakage_clean';results=root/'results/demo';results.mkdir(parents=True,exist_ok=True)
    paths={s:data/f'{s}.csv' for s in ('train','validation','test')}
    train=read_rows(paths['train']);index=build_dense_index(paths['train'],data/'dense_index')
    models=train_model(train)
    import joblib
    joblib.dump(models,results/'structured_prediction_model.joblib')
    for split in ('validation','test'):
        print(f'{split}: blind inputs and five experts',flush=True)
        labels=read_rows(paths[split]);blind=blind_features(labels);blind_path=results/f'{split}_blind.csv'
        write_csv(blind,blind_path,synthetic=True)
        base=blind[['material_id']].copy()
        for prop in PROPERTIES:
            frame=predict_rows(blind,prop,backend='mock');base=base.merge(frame,on='material_id',validate='one_to_one')
        write_csv(base,results/EXPERT_FILES['llm_prop'].format(split=split),synthetic=True,backend='explicit_mock')
        for method in ('vector','hybrid','graph'):
            run_expert(index,blind_path,results/EXPERT_FILES[method].format(split=split),method,synthetic=True)
        lexical=results/f'lexical_knn_{split}_full.csv';run_expert(index,blind_path,lexical,'lexical',synthetic=True)
        write_csv(structured_predict(models,blind),results/EXPERT_FILES['structured'].format(split=split),synthetic=True)
        dense=results/EXPERT_FILES['vector'].format(split=split);trigger=results/'hyde_trigger_policy.json'
        if split=='validation':fit_trigger(dense,lexical,trigger,quantile=.5)
        cache=results/f'hyde_{split}_conditional.jsonl'
        generate(blind_path,dense,lexical,trigger,cache,backend='mock')
        import json
        generated=[json.loads(line) for line in cache.read_text(encoding='utf-8').splitlines()]
        run_expert(index,blind_path,results/EXPERT_FILES['hyde'].format(split=split),'hyde',
            hypotheses={r['material_id']:r['hypothesis'] for r in generated},synthetic=True)
        if split=='validation':
            print('Freeze policy using validation only',flush=True)
            freeze(results,paths['validation'],results/'router_policy.json',results/'router_model.joblib',synthetic=True)
    frozen=results/'router_test_blind_predictions.csv'
    predict(results,results/'router_policy.json',frozen,blind=True)
    report=evaluate(frozen,paths['test'],results/'evaluation.json')
    scored=read_rows(frozen).merge(read_rows(paths['test'])[['material_id',*PROPERTIES]].rename(
        columns={p:f'expected_{p}' for p in PROPERTIES}),on='material_id',validate='one_to_one')
    write_csv(scored,results/'router_test_scored.csv',synthetic=True,labels_added_after_prediction=True)
    audit=audit_splits(paths);write_json(results/'split_audit.json',audit)
    summary={'synthetic':True,'not_research_evidence':True,'evaluation':report,'audit':audit,
             'pipeline':'mock LLM-Prop + TF-IDF vector + lexical + RRF hybrid + element graph + ExtraTrees + conditional mock HyDE'}
    write_json(results/'summary.json',summary)
    print('Complete: '+str(results/'summary.json'),flush=True)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();run_demo(a.root)


if __name__=='__main__':main()
