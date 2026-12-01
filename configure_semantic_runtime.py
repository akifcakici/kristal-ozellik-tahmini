from textedge_router.common import ROOT
import yaml
path=ROOT/'mof_graphrag_expanded/settings.yaml'
config=yaml.safe_load(path.read_text(encoding='utf-8'))
config['completion_models']['default_completion_model'].update(model='qwen3:4b',api_base='http://127.0.0.1:11438/v1',
    call_args={'temperature':0,'max_tokens':4096,'extra_body':{'think':False}})
config['embedding_models']['default_embedding_model'].update(model='minilm_l6_chunked384',api_base='http://127.0.0.1:11436/v1')
config['vector_store'].update(vector_size=384,db_uri=str(ROOT/'mof_graphrag_expanded/output/lancedb_semantic'))
path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
