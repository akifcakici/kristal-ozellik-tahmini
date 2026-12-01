import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from .common import TARGETS,read_rows,write_csv,write_json,sha256
from .split_keys import composition_key,prototype_core_key


def historical_index(paths):
    ids=set();compositions=set();prototypes=set()
    for path in paths:
        df=read_rows(path);ids.update(df.material_id)
        for row in df.itertuples():
            compositions.add(composition_key(row.formula));prototypes.add(prototype_core_key(row.formula,row.description))
    return {'material_ids':ids,'compositions':compositions,'prototypes':prototypes}


def record_description(row):
    sym=row.get('symmetry') or {}
    return f"{row.get('formula_pretty','')} crystallizes in the {sym.get('crystal_system','unknown')} {sym.get('symbol','unknown')} space group."


def eligible_external_records(records,historical,selection_tier='id_disjoint'):
    if selection_tier not in ('strict','id_disjoint'):raise ValueError('Unknown selection tier')
    seen=set();result=[]
    for row in records:
        mid=row.get('material_id')
        if not mid or mid in historical['material_ids'] or mid in seen:continue
        formula=row.get('formula_pretty',row.get('formula',''))
        if selection_tier=='strict' and (composition_key(formula) in historical['compositions'] or
            prototype_core_key(formula,record_description(row)) in historical['prototypes']):continue
        seen.add(mid);result.append(row)
    return result


def deterministic_sample(records,size,salt):
    if len(records)<size:raise ValueError('Not enough eligible external records')
    return sorted(records,key=lambda r:hashlib.sha256((salt+str(r['material_id'])).encode()).hexdigest())[:size]


def write_lockbox(selected,output,database_version,inventory_path,historical_paths,requested_size):
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    features=[];labels=[]
    for row in selected:
        features.append({'material_id':row['material_id'],'formula':row.get('formula_pretty',row.get('formula','')),
                         'description':row.get('description',record_description(row))})
        labels.append({'material_id':row['material_id'],**{p:row.get(p) for p in TARGETS}})
    feature_path=root/'external_features.csv';label_path=root/'external_labels_sealed.csv'
    write_csv(pd.DataFrame(features),feature_path);write_csv(pd.DataFrame(labels),label_path)
    return write_json(root/'manifest.json',{'selected_rows':len(selected),'requested_size':requested_size,
        'database_version':database_version,'selection_uses_target_values':False,
        'features':{'path':str(feature_path),'sha256':sha256(feature_path)},
        'sealed_labels':{'path':str(label_path),'sha256':sha256(label_path)},
        'inventory_sha256':sha256(inventory_path),'historical_sha256':{str(p):sha256(p) for p in historical_paths},
        'temporal_creation_date_split':False})


def main():
    p=argparse.ArgumentParser();p.add_argument('--historical',action='append',required=True);p.add_argument('--inventory',required=True)
    p.add_argument('--output-root',required=True);p.add_argument('--sample-size',type=int,default=500)
    p.add_argument('--selection-tier',choices=('strict','id_disjoint'),default='strict');p.add_argument('--database-version',default='unknown');a=p.parse_args()
    records=[json.loads(line) for line in Path(a.inventory).read_text(encoding='utf-8').splitlines() if line.strip()]
    selected=deterministic_sample(eligible_external_records(records,historical_index(a.historical),a.selection_tier),a.sample_size,'reconstructed-v1')
    write_lockbox(selected,a.output_root,a.database_version,a.inventory,a.historical,a.sample_size)


if __name__=='__main__':main()
