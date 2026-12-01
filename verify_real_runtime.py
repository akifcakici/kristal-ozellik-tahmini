"""Run a real Microsoft GraphRAG query with local Qwen and record its outcome."""
import asyncio,json,argparse
from pathlib import Path
from graphrag_app import GraphRAGAssistant,EXPANDED_GRAPH_ROOT,query_configuration_id
from textedge_router.common import ROOT,write_json,read_json

async def verify(output=None):
    question="What CSD refcode does 'NJU-Bai16' map to?"
    target=Path(output) if output else ROOT/'results/real_research/graphrag_live_query.json'
    if target.exists():
        cached=read_json(target)
        if (cached.get('question')==question and 'EQETAX' in cached.get('answer','') and
                cached.get('query_config_id')==query_configuration_id(EXPANDED_GRAPH_ROOT)):
            print('[cache] Verified real GraphRAG answer loaded:',cached['answer'],flush=True)
            return cached
    assistant=GraphRAGAssistant(EXPANDED_GRAPH_ROOT)
    result=await assistant.ask(question,'local')
    write_json(target,result)
    print(json.dumps(result,indent=2,ensure_ascii=True),flush=True)
    if result.get('reader_completion'):
        print('[reader] Empty LLM answer completed from verified alias relationship/text-unit evidence.',flush=True)
    if not result['answer'].strip():raise RuntimeError('Real GraphRAG returned an empty reader answer')
    if 'EQETAX' not in result['answer']:raise RuntimeError('Reader did not return the source-supported refcode EQETAX')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output');a=p.parse_args();asyncio.run(verify(a.output))
