import argparse
from pathlib import Path
from .common import read_rows, write_csv, write_json
from .split_keys import composition_key, prototype_key


def build_all_ood_holdouts(paths, output):
    report={'strategies':{}}
    for strategy in ('composition_ood','prototype_ood'):
        seen=set(); splits={}
        for split in ('train','validation','test'):
            df=read_rows(paths[split])
            keys=df.apply(lambda r:composition_key(r.formula) if strategy.startswith('composition') else prototype_key(r.formula,r.description),axis=1)
            subset=df if split=='train' else df.loc[~keys.isin(seen)]
            seen.update(keys.loc[subset.index])
            write_csv(subset,Path(output)/strategy/f'{split}.csv')
            splits[split]={'written_rows':len(subset)}
        report['strategies'][strategy]={'splits':splits}
    return write_json(Path(output)/'manifest.json',report)


def main():
    p=argparse.ArgumentParser(); [p.add_argument('--'+s,required=True) for s in ('train','validation','test')]
    p.add_argument('--output','--output-root',dest='output',required=True); a=p.parse_args()
    build_all_ood_holdouts({s:getattr(a,s) for s in ('train','validation','test')},a.output)


if __name__=='__main__': main()
