import argparse
import json
from pathlib import Path
import pandas as pd
from .common import read_json,read_rows,write_json,write_csv,sha256
from .hyde_generator import generate_hypothesis
from .retrieval import load_index,run_expert


def trigger_ids(dense,lexical,policy):
    policy=read_json(policy) if not isinstance(policy,dict) else policy
    df=pd.read_csv(dense);lex=pd.read_csv(lexical).set_index('material_id')
    distance=df.get('nearest_distance',pd.Series(1.,index=df.index))
    counts=df.material_id.map(lex.get('neighbor_count',pd.Series(dtype=float))).fillna(0)
    return set(df.loc[(distance>policy.get('distance_threshold',1.)) | counts.eq(0),'material_id'])


def fit_trigger(dense,lexical,output,quantile=.9):
    if not 0<=quantile<=1: raise ValueError('Invalid quantile')
    df=pd.read_csv(dense)
    return write_json(output,{'distance_threshold':float(df.nearest_distance.quantile(quantile)),
                             'selection_uses_target_values':False,'dense_sha256':sha256(dense)})


def generate(evaluation,dense,lexical,policy,output,*,backend,model='qwen3:4b',max_tokens=128):
    requested=trigger_ids(dense,lexical,policy);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    signature={'evaluation_sha256':sha256(evaluation),'policy_sha256':sha256(policy),
               'dense_sha256':sha256(dense),'lexical_sha256':sha256(lexical),
               'backend':backend,'model':model,'max_tokens':max_tokens}
    manifest=Path(str(output)+'.manifest.json')
    if output.exists() and (not manifest.exists() or read_json(manifest)!=signature):
        raise ValueError('HyDE resume inputs changed; choose a new cache path')
    write_json(manifest,signature)
    cached={}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row=json.loads(line);cached[row['material_id']]=row
    with output.open('a',encoding='utf-8') as stream:
        for row in read_rows(evaluation).to_dict('records'):
            if row['material_id'] not in requested or row['material_id'] in cached: continue
            hypothesis,note=generate_hypothesis(row['formula'],row['description'],backend=backend,model=model,max_tokens=max_tokens)
            stream.write(json.dumps({'material_id':row['material_id'],'hypothesis':hypothesis,'status':note or 'valid',
                                     'synthetic':backend=='mock'},ensure_ascii=False)+'\n');stream.flush()


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    fit=s.add_parser('fit-trigger');fit.add_argument('--dense',required=True);fit.add_argument('--lexical',required=True)
    fit.add_argument('--output',required=True);fit.add_argument('--quantile',type=float,default=.9)
    gen=s.add_parser('generate')
    for arg in ('evaluation','dense','lexical','trigger-policy','output'): gen.add_argument('--'+arg,required=True)
    gen.add_argument('--backend',choices=('mock','ollama'),default='ollama');gen.add_argument('--model',default='qwen3:4b');gen.add_argument('--max-tokens',type=int,default=128)
    pred=s.add_parser('predict')
    for arg in ('index-uri','evaluation','cache','output'):pred.add_argument('--'+arg,required=True)
    pred.add_argument('--neighbors',type=int,default=8);pred.add_argument('--llmprop-root');pred.add_argument('--checkpoint');a=p.parse_args()
    if a.command=='fit-trigger':fit_trigger(a.dense,a.lexical,a.output,a.quantile)
    elif a.command=='generate':generate(a.evaluation,a.dense,a.lexical,a.trigger_policy,a.output,backend=a.backend,model=a.model,max_tokens=a.max_tokens)
    else:
        rows=[json.loads(line) for line in Path(a.cache).read_text(encoding='utf-8').splitlines() if line.strip()]
        run_expert(load_index(a.index_uri),a.evaluation,a.output,'hyde',a.neighbors,
                   {r['material_id']:r['hypothesis'] for r in rows if r.get('hypothesis')},synthetic=any(r.get('synthetic') for r in rows))


if __name__=='__main__':main()
