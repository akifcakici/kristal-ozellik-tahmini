import argparse
import hashlib
from .common import read_rows, write_json
from .split_keys import composition_key, prototype_key


def audit_splits(paths, chunksize=10000):
    sets = {kind: {} for kind in ("ids", "description", "composition", "prototype")}
    counts = {}
    for split, path in paths.items():
        df = read_rows(path); counts[split] = len(df)
        sets["ids"][split] = set(df.material_id)
        sets["description"][split] = {hashlib.sha256(" ".join(str(s).lower().split()).encode()).hexdigest()
                                           for s in df.description if str(s).strip()}
        sets["composition"][split] = {composition_key(s) for s in df.formula if s}
        sets["prototype"][split] = {prototype_key(r.formula, r.description) for r in df.itertuples() if r.formula}
    def disjoint(kind):
        values = list(sets[kind].values())
        return all(not (a & b) for i, a in enumerate(values) for b in values[i + 1:])
    return {"total_rows": sum(counts.values()), "splits": counts, "cross_split": {
        "leakage_free_ids": disjoint("ids"), "leakage_free_descriptions": disjoint("description"),
        "composition_disjoint": disjoint("composition"), "prototype_disjoint": disjoint("prototype")}}


def main():
    p = argparse.ArgumentParser(); [p.add_argument('--' + s, required=True) for s in ('train','validation','test')]
    p.add_argument('--output', required=True); a=p.parse_args()
    write_json(a.output, audit_splits({s:getattr(a,s) for s in ('train','validation','test')}))


if __name__ == '__main__': main()
