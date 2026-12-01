"""Download pinned public scientific inputs, enforcing original MOF checksums."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,shutil
import requests
from textedge_router.common import ROOT,write_json,sha256

MOF_COMMIT='a01304ca91ef020a349d7e353d67435394dc04e6'
MOF_FILES={
 'data/MOF_names_and_CSD_codes.csv':'fd95f5de7c12500112e6b4022346b9d7ac582473a84d69387a427b56d77e4dd0',
 'data/water_stability_chemunity_v0.1.0.csv':'a01cfe309b454fc52aea2dc8afc371db9a5b0b58c5c2a9f0f6deab9b847e44c5',
 'data/demo.json':'a579c5a5e398630ab4d5d9beb50bf769dc78737ba1b2f0f1398c47fe039a7b09',
 'src/Examples/KG_Data/computational_properties.csv':'f218f1bfc6d0457e7237d9406cf744f96e914bbc2e59dcde53fdcee51182fcc0',
 'src/Examples/KG_Data/descriptors.csv':'155e296015279ecc38951587c36553304b5227adce45ebcf7d52b3300435d8e8',
}

def download(url,destination,expected=None):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() and (expected is None or sha256(destination)==expected):
        return {'url':url,'path':str(destination),'sha256':sha256(destination),'cached':True}
    temporary=destination.with_name(destination.name+'.download')
    with requests.get(url,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with temporary.open('wb') as output:
            for block in response.iter_content(1024*1024):output.write(block)
    digest=sha256(temporary)
    if expected and digest!=expected:raise ValueError(f'Checksum mismatch: {destination.name}: {digest}')
    temporary.replace(destination)
    print('Downloaded '+destination.name+' '+str(destination.stat().st_size),flush=True)
    return {'url':url,'path':str(destination),'sha256':digest}

def restore():
    tasks=[]
    for path,digest in MOF_FILES.items():
        tasks.append((f'https://raw.githubusercontent.com/karunabal/mof_chemunity/{MOF_COMMIT}/{path}',
                      ROOT/'data/mof_chemunity'/Path(path).name,digest))
    tree=json.loads((ROOT/'external/source_metadata/LLM-Prop_tree.json').read_text())
    commit=tree['sha']
    for item in tree['tree']:
        path=item['path']
        if item['type']=='blob' and ('stopwords/' in path or 'tokenizers/' in path or path.endswith(('.py','.md','.txt','.csv'))):
            tasks.append((f'https://raw.githubusercontent.com/vertaix/LLM-Prop/{commit}/{path}',ROOT/'external/LLM-Prop/upstream'/path,None))
    with ThreadPoolExecutor(max_workers=6) as pool:
        outputs=list(pool.map(lambda args:download(*args),tasks))
    return write_json(ROOT/'results/real_research/public_downloads.json',{'mof_commit':MOF_COMMIT,'llmprop_commit':commit,
         'synthetic':False,'files':outputs})

if __name__=='__main__':restore()
