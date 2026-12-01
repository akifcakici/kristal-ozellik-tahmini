import requests,json,time
from textedge_router.common import ROOT,write_json

if __name__=='__main__':
    info=requests.post('http://127.0.0.1:11434/api/show',json={'model':'qwen3:4b'},timeout=30).json()
    print('Thinking metadata',info.get('thinking'),flush=True)
    body={'model':'qwen3:4b','stream':False,'reasoning_effort':'none','temperature':0,'max_tokens':64,
          'messages':[{'role':'user','content':'Return JSON with status ready. /no_think'}]}
    start=time.monotonic();r=requests.post('http://127.0.0.1:11434/v1/chat/completions',json=body,timeout=180);r.raise_for_status()
    data=r.json();write_json(ROOT/'results/real_research/ollama_openai_probe.json',data)
    print(json.dumps(data,ensure_ascii=True),round(time.monotonic()-start,1),flush=True)
