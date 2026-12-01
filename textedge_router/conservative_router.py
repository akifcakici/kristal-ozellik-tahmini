import argparse
import numpy as np
from .common import PROPERTIES,read_rows,read_json,write_csv,sha256


def apply(predictions,policy,output):
    df=read_rows(predictions);rules=read_json(policy)
    for prop in PROPERTIES:
        base=df[f'safe_baseline_{prop}'].to_numpy(dtype=float)
        rule=rules['routes'][prop];selected=rule['selected']
        if selected=='safe_baseline':
            df[f'router_{prop}']=base;df[f'selected_method_{prop}']='safe_baseline';continue
        field=f'prediction_{selected}_{prop}'
        # Never assume an earlier router output is the requested expert's prediction.
        if field not in df:raise ValueError(f'Missing explicit expert values: {field}')
        expert=df[field].to_numpy(dtype=float);mask=np.isfinite(expert)
        if 'disagreement_threshold' in rule:mask &= np.abs(expert-base)>rule['disagreement_threshold']
        df[f'router_{prop}']=np.where(mask,expert,base)
        df[f'selected_method_{prop}']=np.where(mask,selected,'safe_baseline')
    write_csv(df,output,policy_sha256=sha256(policy),synthetic=rules.get('synthetic',False),labels_used_in_routing=False)
    return df


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['apply']);p.add_argument('--predictions',required=True);p.add_argument('--policy',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    apply(a.predictions,a.policy,a.output)


if __name__=='__main__':main()
