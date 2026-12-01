"""Cache-based Robocrys compatibility layer. Does not invent crystal descriptions."""
import argparse
import json
from .common import read_rows,write_csv,write_json
from pathlib import Path


def write_enriched_features(source,output,descriptions,manifest,minimum_coverage=.95,limit=None,output_limit=None,offset=0):
    df=read_rows(source).iloc[offset:offset+limit if limit is not None else None].copy()
    good=[];counts={}
    for row in df.to_dict('records'):
        item=descriptions.get(row['material_id'],{});status=item.get('status','pending')
        counts[status]=counts.get(status,0)+1
        if status=='usable' and item.get('description'):
            row['description']=item['description'];good.append(row)
    coverage=len(good)/len(df) if len(df) else 0
    report={'candidate_rows':len(df),'usable_rows':len(good),'coverage':coverage,'status_counts':counts,
            'requested_output_rows':output_limit,'output_rows':min(len(good),output_limit) if output_limit else len(good),
            'selection_bias_note':'Selection conditions on successful description generation.'}
    write_json(manifest,report)
    if coverage<minimum_coverage or (output_limit is not None and len(good)<output_limit):
        raise ValueError('Insufficient usable Robocrys descriptions; see manifest')
    import pandas as pd
    write_csv(pd.DataFrame(good[:output_limit],columns=df.columns),output)
    return report


def main():
    p=argparse.ArgumentParser()
    for arg in ('features','description-cache','output','manifest'):p.add_argument('--'+arg,required=True)
    p.add_argument('--structure-cache');p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int)
    p.add_argument('--output-limit',type=int);p.add_argument('--minimum-coverage',type=float,default=.95)
    p.add_argument('--per-structure-timeout',type=int,default=35);p.add_argument('--parallel-workers',type=int,default=1)
    p.add_argument('--finalize-limit',action='store_true');a=p.parse_args()
    cached={}
    for line in Path(a.description_cache).read_text(encoding='utf-8').splitlines():
        row=json.loads(line);cached[row['material_id']]=row
    write_enriched_features(a.features,a.output,cached,a.manifest,a.minimum_coverage,a.limit,a.output_limit,a.offset)


if __name__=='__main__':main()
