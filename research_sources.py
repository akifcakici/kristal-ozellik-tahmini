"""Inspect pinned upstream repositories and retain download provenance."""
from pathlib import Path
import json
import requests

ROOT=Path(__file__).resolve().parent
REPOSITORIES={'mof_chemunity':('karunabal/mof_chemunity','a01304ca91ef020a349d7e353d67435394dc04e6'),
              'LLM-Prop':('vertaix/LLM-Prop','main')}

def inspect():
    output=ROOT/'external/source_metadata';output.mkdir(parents=True,exist_ok=True)
    for name,(repo,ref) in REPOSITORIES.items():
        response=requests.get(f'https://api.github.com/repos/{repo}/git/trees/{ref}',params={'recursive':1},timeout=60)
        response.raise_for_status();data=response.json()
        (output/f'{name}_tree.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        print(repo,data.get('sha'),flush=True)
        for item in data['tree']:
            path=item['path']
            if item['type']=='blob' and (path.endswith(('.csv','.json','.md','.py','.yml','.yaml','.txt')) or 'checkpoint' in path):
                print(path,item.get('size',0),flush=True)

if __name__=='__main__':inspect()
