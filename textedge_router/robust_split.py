import argparse
import hashlib
import os
from pathlib import Path
import pandas as pd
from .common import read_rows, write_csv, write_json
from .split_keys import composition_key, prototype_key


def build_robust_splits(paths, output, seed=7):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1':
        raise ValueError('Do not reshuffle pretrained checkpoint training rows into a publication test')
    df=pd.concat([read_rows(p) for p in paths.values()], ignore_index=True).drop_duplicates('material_id')
    report={'strategies':{}}
    for strategy in ('composition_disjoint','prototype_disjoint'):
        def assign(row):
            key = composition_key(row.formula) if strategy.startswith('composition') else prototype_key(row.formula,row.description)
            bucket=int(hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()[:8],16)%100
            return 'train' if bucket<80 else 'validation' if bucket<90 else 'test'
        assignments=df.apply(assign,axis=1); counts={}
        for split in ('train','validation','test'):
            subset=df.loc[assignments.eq(split)]; counts[split]=len(subset)
            write_csv(subset,Path(output)/strategy/f'{split}.csv')
        report['strategies'][strategy]={'rows':counts,'requires_retraining':True}
    return write_json(Path(output)/'manifest.json', report)


def main():
    p=argparse.ArgumentParser(); [p.add_argument('--'+s,required=True) for s in ('train','validation','test')]
    p.add_argument('--output','--output-root',dest='output',required=True); p.add_argument('--seed',type=int,default=7); a=p.parse_args()
    build_robust_splits({s:getattr(a,s) for s in ('train','validation','test')},a.output,a.seed)


if __name__=='__main__': main()
