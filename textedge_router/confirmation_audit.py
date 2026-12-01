import argparse
from .common import read_rows, TARGETS, write_json


def audit_confirmation_input(path, prior_paths, output, expected_rows=150):
    df=read_rows(path)
    targets={p:int(df[p].astype(str).str.strip().ne('').sum()) for p in TARGETS if p in df}
    targets.update({c:int(df[c].astype(str).str.strip().ne('').sum()) for c in df if c.startswith(('expected_','target_'))})
    overlaps={str(p):len(set(df.material_id)&set(read_rows(p).material_id)) for p in prior_paths}
    report={'rows':len(df),'unique_ids':df.material_id.nunique(),
            'target_nonempty_counts':targets,'prior_overlap_counts':overlaps}
    write_json(output,report)
    if len(df)!=expected_rows or any(targets.values()) or any(overlaps.values()):
        raise ValueError('Confirmation input is not blind, unique, disjoint or correctly sized')
    return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True);p.add_argument('--prior-predictions',action='append',default=[])
    p.add_argument('--output',required=True);p.add_argument('--expected-rows',type=int,default=150);a=p.parse_args()
    audit_confirmation_input(a.input,a.prior_predictions,a.output,a.expected_rows)


if __name__=='__main__':main()
