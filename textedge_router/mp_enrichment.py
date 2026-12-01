import argparse
import json
from pathlib import Path
from .common import read_rows,write_csv,write_json

EXTRA_PROPERTIES=('formation_energy_per_atom','energy_per_atom','energy_above_hull')


def write_enriched_splits(paths,output,cache,database_version):
    counts={}
    for split,path in paths.items():
        df=read_rows(path)
        for prop in EXTRA_PROPERTIES:df['current_'+prop]=df.material_id.map(lambda mid:cache.get(mid,{}).get(prop))
        write_csv(df,Path(output)/f'{split}.csv',database_version=database_version)
        counts[split]=len(df)
    return write_json(Path(output)/'manifest.json',{'database_version':database_version,'rows':counts,
         'warning':'Current snapshot; not reconstructed 2022 labels. Original targets are preserved.'})


def main():
    p=argparse.ArgumentParser();[p.add_argument('--'+s,required=True) for s in ('train','validation','test')]
    p.add_argument('--cache',required=True);p.add_argument('--output-root',required=True);p.add_argument('--database-version',default='unknown');a=p.parse_args()
    cache={}
    for line in Path(a.cache).read_text(encoding='utf-8').splitlines():
        row=json.loads(line);cache[row['material_id']]=row
    write_enriched_splits({s:getattr(a,s) for s in ('train','validation','test')},a.output_root,cache,a.database_version)


if __name__=='__main__':main()
