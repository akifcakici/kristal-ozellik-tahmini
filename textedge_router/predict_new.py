"""Predict a new description through all experts using the locally frozen policy."""
import argparse
from pathlib import Path
import tempfile
import json
import joblib
import pandas as pd
from .common import ROOT,PROPERTIES,write_csv,read_json,write_json
from .llmprop_inference import predict_rows
from .retrieval import load_index,run_expert
from .structured_predictor import predict as structured_predict
from .prediction_router_v2 import EXPERT_FILES,predict
from .hyde_generator import generate_hypothesis


def predict_new(formula,description,*,backend,root=ROOT,adapter=None,checkpoint=None,hyde_backend='mock'):
    root=Path(root);policy=root/'results/demo/router_policy.json'
    if not policy.exists():raise FileNotFoundError('Run the reconstructed demo to fit and freeze a policy first')
    row=pd.DataFrame([{'material_id':'new-input','formula':formula,'description':description}])
    index=load_index(root/'data/textedge_protocols/leakage_clean/dense_index')
    model=joblib.load(root/'results/demo/structured_prediction_model.joblib')
    synthetic=read_json(policy).get('synthetic',False) or backend=='mock'
    with tempfile.TemporaryDirectory(prefix='textedge-predict-') as temporary:
        directory=Path(temporary);source=directory/'blind.csv';write_csv(row,source,synthetic=synthetic)
        base=row[['material_id']].copy()
        for prop in PROPERTIES:
            base=base.merge(predict_rows(row,prop,backend=backend,adapter=adapter,checkpoint=checkpoint),on='material_id',validate='one_to_one')
        write_csv(base,directory/EXPERT_FILES['llm_prop'].format(split='test'),synthetic=synthetic)
        for method in ('vector','graph','hybrid'):
            run_expert(index,source,directory/EXPERT_FILES[method].format(split='test'),method,synthetic=synthetic)
        write_csv(structured_predict(model,row),directory/EXPERT_FILES['structured'].format(split='test'),synthetic=synthetic)
        # Conditional HyDE uses the validation-frozen, label-free distance threshold.
        trigger=read_json(root/'results/demo/hyde_trigger_policy.json')
        _,_,distance=index.ranks(row.iloc[0].to_dict(),'vector')
        hypotheses={}
        if distance>trigger['distance_threshold']:
            hypothesis,_=generate_hypothesis(formula,description,backend=hyde_backend)
            if hypothesis:hypotheses={'new-input':hypothesis}
        run_expert(index,source,directory/EXPERT_FILES['hyde'].format(split='test'),'hyde',hypotheses=hypotheses,synthetic=synthetic)
        selected=predict(directory,policy,directory/'prediction.csv').iloc[0]
        experts={}
        for method,pattern in EXPERT_FILES.items():
            df=pd.read_csv(directory/pattern.format(split='test'))
            experts[method]={p:None if pd.isna(df.iloc[0]['prediction_'+p]) else float(df.iloc[0]['prediction_'+p]) for p in PROPERTIES}
        return {'synthetic':synthetic,'not_research_evidence':synthetic,'formula':formula,'description':description,
            'properties':{p:{'prediction':float(selected['router_'+p]),'selected_method':selected['selected_method_'+p]} for p in PROPERTIES},
            'expert_predictions':experts,'hyde_triggered':bool(hypotheses)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--formula',required=True);p.add_argument('--description',required=True)
    p.add_argument('--backend',choices=('mock','adapter'),required=True);p.add_argument('--adapter');p.add_argument('--checkpoint')
    p.add_argument('--hyde-backend',choices=('mock','ollama'),default='mock');p.add_argument('--output');a=p.parse_args()
    result=predict_new(a.formula,a.description,backend=a.backend,adapter=a.adapter,checkpoint=a.checkpoint,hyde_backend=a.hyde_backend)
    if a.output:write_json(a.output,result)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
