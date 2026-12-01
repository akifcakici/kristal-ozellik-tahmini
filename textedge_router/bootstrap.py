"""Deterministic synthetic fixtures. Never overwrite historical files."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,PROPERTIES,read_json,write_csv,write_json
from .canonicalize import canonicalize_splits
from .index import build_index


def bootstrap(root=ROOT):
    root=Path(root);marker=root/'data/SYNTHETIC_MANIFEST.json'
    if marker.exists():
        if read_json(marker).get('kind')!='synthetic_reconstruction':raise ValueError('Unknown existing assets')
        return read_json(marker)
    samples=root/'external/LLM-Prop/data/samples'
    protocols=root/'data/textedge_protocols'
    targets=[samples/f'textedge_prop_mp22_{name}.csv' for name in ('train','valid','test')]
    protected=[*targets,*[protocols/'leakage_clean'/f'{s}.csv' for s in ('train','validation','test')]]
    if any(p.exists() for p in protected):raise FileExistsError('Refusing to overwrite existing data')
    rng=np.random.default_rng(17)
    cations=['Na','K','Li','Ca','Mg','Al','Si','Ti','Fe','Co'];anions=['O','F','Cl','Br','S','N','P']
    systems=['cubic','tetragonal','orthorhombic','hexagonal'];groups=['Fm-3m','P4/mmm','Pnma','P63/mmc']
    all_rows=[]
    for i in range(70):
        formula=cations[i%10]+(str(1+i//35) if i//35 else '')+anions[i//10]+str(1+i%3)
        description=f'{formula} crystallizes in the {systems[i%4]} {groups[i%4]} space group. Synthetic fixture number {i}; atoms form connected coordination polyhedra.'
        all_rows.append({'material_id':'mp-759684' if i==0 else f'synthetic-{i:04}',
            'formula':formula,'description':description,
            'band_gap':0. if i==0 else round(float(.4+(i%7)*.35+rng.uniform(0,.1)),5),
            'volume':round(float(60+(i%10)*30+(i%4)*45+rng.uniform(0,5)),4),
            'is_gap_direct':int(i%3==0),'synthetic':True})
    paths={}
    for split,name,start,end in [('train','train',0,50),('validation','valid',50,60),('test','test',60,70)]:
        path=samples/f'textedge_prop_mp22_{name}.csv';paths[split]=path
        write_csv(pd.DataFrame(all_rows[start:end]),path,synthetic=True)
    canonicalize_splits(paths,protocols)
    clean={s:protocols/'leakage_clean'/f'{s}.csv' for s in paths}
    build_index(clean,protocols/'leakage_clean/textedge.sqlite')
    for directory in ('results','mof_graphrag_expanded','external'):
        (root/directory).mkdir(parents=True,exist_ok=True)
    write_json(root/'mof_graphrag_expanded/RECONSTRUCTED.json',{'status':'original_mof_snapshot_unavailable',
        'replacement':'data/textedge_protocols/leakage_clean/textedge.sqlite',
        'note':'No fake official graph tables or LanceDB directories have been created.'})
    default={'schema_version':'reconstructed-1','synthetic':True,'test_labels_used':False,
             'routes':{p:{'selected':'safe_baseline','activated':False} for p in PROPERTIES}}
    write_json(root/'results/default_router_policy.json',default)
    write_json(root/'results/conservative_router_policy_template.json',{
        **default,'historical_policy_recovered':False,'validated':False,
        'routes':{'band_gap':{'selected':'safe_baseline'},'volume':{'selected':'structured','disagreement_threshold':80.},
                  'is_gap_direct':{'selected':'structured'}}})
    return write_json(marker,{'kind':'synthetic_reconstruction','rows':70,'train':50,'validation':10,'test':10,
                              'not_research_evidence':True})


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();print(bootstrap(a.root))


if __name__=='__main__':main()
