import argparse,requests,json,time
from textedge_router.common import ROOT,write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');a=p.parse_args();last=0
    with requests.post('http://127.0.0.1:11434/api/pull',json={'name':a.name,'stream':True},stream=True,timeout=(20,600)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:continue
            item=json.loads(line)
            if 'error' in item:raise RuntimeError(item['error'])
            if time.monotonic()-last>10 or item.get('status')=='success':
                print(a.name,item,flush=True);last=time.monotonic()
    data=requests.get('http://127.0.0.1:11434/api/tags',timeout=10).json()
    write_json(ROOT/'results/real_research/ollama_models.json',data)
