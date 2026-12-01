"""Real pretrained MiniLM vectors and an OpenAI-compatible embedding API."""
from pathlib import Path
from functools import lru_cache
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,json,time
import joblib,lancedb,numpy as np,pandas as pd,yaml
from semantic_encoder import encode as semantic_encode, cached_encode, encoder, NAME, DIM, MODEL_ID, REVISION, MODEL_PATH
from textedge_router.common import ROOT,write_json,sha256

OUTPUT=ROOT/'mof_graphrag_expanded/output'
def database_path(output=OUTPUT):
    manifest=Path(output)/'embedding_manifest.json'
    semantic=manifest.exists() and json.loads(manifest.read_text())['backend']=='sentence_transformers'
    return Path(output)/('lancedb_semantic' if semantic else 'lancedb')


def encode(texts):
    return semantic_encode(texts).tolist()


def build():
    start=time.monotonic();entities=pd.read_parquet(OUTPUT/'entities.parquet')
    selected=entities.loc[entities.type.isin(['MOF','MOF_ALIAS'])].sort_values('id')
    texts=(selected.title+': '+selected.description).tolist()
    vectors=cached_encode(texts,OUTPUT/'entity_minilm384.npy')
    from graphrag_vectors.lancedb import LanceDBVectorStore
    from graphrag_vectors.vector_store import VectorStoreDocument
    store=LanceDBVectorStore(db_uri=str(OUTPUT/'lancedb_semantic'),index_name='entity_description',vector_size=DIM)
    store.connect();store.create_index()
    for offset in range(0,len(selected),1024):
        ids=selected.id.iloc[offset:offset+1024].astype(str)
        store.load_documents([VectorStoreDocument(id=i,vector=v.tolist()) for i,v in zip(ids,vectors[offset:offset+1024])])
    relations=pd.read_parquet(OUTPUT/'relationships.parquet');units=pd.read_parquet(OUTPUT/'text_units.parquet').set_index('id')
    relations=relations.loc[relations.source.str.startswith('MOF::')&relations.target.str.startswith(('EXPERIMENTAL_OBSERVATION::','APPLICATION_OBSERVATION::','SYNTHESIS_OBSERVATION::'))]
    rich=[]
    for row in relations.itertuples():
        tid=row.text_unit_ids[0]
        rich.append({'id':str(tid),'source':row.source,'target':row.target,'relationship_id':row.id,
                     'text':row.description+' Literature evidence: '+str(units.loc[tid,'text'])})
    db=lancedb.connect(OUTPUT/'lancedb_semantic')
    for name,rows in [('rich_evidence',rich),('rich_source',[{'id':source,'source':source,'text':' '.join(frame.text)[:12000]}
                                         for source,frame in pd.DataFrame(rich).groupby('source')])]:
        embeddings=encode([r['text'] for r in rows])
        for row,vector in zip(rows,embeddings):row['vector']=vector
        db.create_table(name,rows,mode='overwrite')
    manifest={'synthetic':False,'model':NAME,'backend':'sentence_transformers','vector_size':DIM,
              'entity_vectors':len(selected),'mof_vectors':int(selected.type.eq('MOF').sum()),
              'alias_vectors':int(selected.type.eq('MOF_ALIAS').sum()),'rich_evidence_rows':len(rich),
              'model_id':MODEL_ID,'revision':REVISION,'vectors_sha256':sha256(OUTPUT/'entity_minilm384.npy'),'elapsed_seconds':round(time.monotonic()-start,2),
              'inference_backend':'onnx_O3_fp32','model_sha256':sha256(MODEL_PATH/'onnx/model_O3.onnx'),
              'not_original_embeddinggemma_run':True}
    write_json(OUTPUT/'embedding_manifest.json',manifest)
    config_path=OUTPUT.parent/'settings.yaml';config=yaml.safe_load(config_path.read_text())
    config['embedding_models']['default_embedding_model'].update(model=NAME,api_base='http://127.0.0.1:11436/v1')
    config['vector_store']['vector_size']=DIM
    config['vector_store']['db_uri']=str(OUTPUT/'lancedb_semantic')
    config['completion_models']['default_completion_model']['model']='qwen3:4b-instruct-2507-q4_K_M'
    config['completion_models']['default_completion_model']['call_args']={'temperature':0,'max_tokens':256}
    config['local_search'].update(top_k_entities=5,top_k_relationships=10,max_context_tokens=2000)
    config_path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)


def verify():
    manifest=json.loads((OUTPUT/'embedding_manifest.json').read_text())
    assert manifest['model']==NAME
    vectors=np.load(OUTPUT/'entity_minilm384.npy',mmap_mode='r')
    assert vectors.shape==(51158,DIM)
    assert np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=1e-5)
    assert sha256(OUTPUT/'entity_minilm384.npy')==manifest['vectors_sha256']
    if 'model_sha256' not in manifest:
        cache_meta=json.loads((OUTPUT/'entity_minilm384.npy.json').read_text())
        assert cache_meta['backend']=='onnx_O3_fp32'
        manifest.update(inference_backend='onnx_O3_fp32',model_sha256=sha256(MODEL_PATH/'onnx/model_O3.onnx'))
        write_json(OUTPUT/'embedding_manifest.json',manifest)
    assert sha256(MODEL_PATH/'onnx/model_O3.onnx')==manifest['model_sha256']
    db=lancedb.connect(database_path());table=db.open_table('entity_description')
    assert table.count_rows()==51158
    query=encode(['water stable metal organic framework'])[0]
    hits=table.search(query).limit(5).to_list();assert len(hits)==5
    result={'verified':True,'model':NAME,'dimension':DIM,'entity_rows':table.count_rows(),
            'rich_evidence_rows':db.open_table('rich_evidence').count_rows(),
            'sample_hit_ids':[r['id'] for r in hits]}
    write_json(ROOT/'results/real_research/semantic_v2/mof_vector_verification.json',result)
    print(json.dumps(result,indent=2),flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            request=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))))
            if request.get('model')!=NAME:raise ValueError('This endpoint only serves '+NAME)
            inputs=request['input'];inputs=[inputs] if isinstance(inputs,str) else inputs
            vectors=encode(inputs)
            result={'object':'list','model':NAME,'data':[{'object':'embedding','index':i,'embedding':v} for i,v in enumerate(vectors)],
                    'usage':{'prompt_tokens':sum(len(t.split()) for t in inputs),'total_tokens':sum(len(t.split()) for t in inputs)}}
            if self.path=='/api/embed':result={'model':NAME,'embeddings':vectors}
            data=json.dumps(result).encode();self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        except Exception as exc:self.send_error(400,str(exc))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['build','serve','verify']);args=p.parse_args()
    if args.command=='build':build()
    elif args.command=='verify':verify()
    else:
        encoder();print('Real MiniLM API at 127.0.0.1:11436',flush=True);ThreadingHTTPServer(('127.0.0.1',11436),Handler).serve_forever()
