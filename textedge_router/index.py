"""Split-aware SQLite store and lexical FTS. Prediction readers select train only."""
import argparse
import json
import re
import sqlite3
import os
from pathlib import Path
from .common import PROPERTIES, numeric, read_rows, write_json, sha256


def build_index(paths, database, chunksize=10000):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1' and any(s!='train' for s in paths):
        raise ValueError('Publication prediction store cannot ingest heldout target rows')
    Path(database).parent.mkdir(parents=True, exist_ok=True)
    counts = {}; synthetic = False
    with sqlite3.connect(database) as con:
        con.executescript('DROP TABLE IF EXISTS materials; DROP TABLE IF EXISTS descriptions; '
            'CREATE TABLE materials(material_id TEXT PRIMARY KEY, split TEXT, formula TEXT, description TEXT, properties TEXT);'
            'CREATE VIRTUAL TABLE descriptions USING fts5(material_id UNINDEXED, description);')
        for split, path in paths.items():
            df = read_rows(path); counts[split] = len(df)
            synthetic = synthetic or bool('synthetic' in df and df.synthetic.astype(str).str.lower().eq('true').any())
            for prop in PROPERTIES:
                if prop in df: df[prop] = numeric(df[prop])
            for row in df.to_dict('records'):
                props = {p:float(row[p]) for p in PROPERTIES if p in row and row[p] == row[p]}
                con.execute('INSERT INTO materials VALUES(?,?,?,?,?)',
                            (row['material_id'], split, row['formula'], row['description'], json.dumps(props)))
                con.execute('INSERT INTO descriptions VALUES(?,?)', (row['material_id'], row['description']))
    write_json(str(database)+'.manifest.json',{'rows':counts,'synthetic':synthetic,
        'source_sha256':{s:sha256(p) for s,p in paths.items()},'prediction_corpus_split':'train'})
    return counts


def lookup_material(database, material_id, *, split='train'):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1' and split!='train':
        raise ValueError('Publication prediction lookup must be train-only')
    with sqlite3.connect(database) as con:
        con.row_factory = sqlite3.Row
        row = con.execute('SELECT * FROM materials WHERE material_id=?'+(' AND split=?' if split else ''),
                          (material_id,split) if split else (material_id,)).fetchone()
    if row is None: return None
    result = dict(row); result['properties'] = json.loads(result['properties'])
    return result


def lexical_search(database, query, limit=8, split='train'):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1' and split!='train':
        raise ValueError('Publication lexical retrieval must be train-only')
    terms = re.findall(r'\w+', query)
    if not terms: return []
    safe = ' OR '.join('"' + t + '"' for t in terms)
    with sqlite3.connect(database) as con:
        ids = [r[0] for r in con.execute('SELECT d.material_id FROM descriptions d JOIN materials m '
            'ON m.material_id=d.material_id WHERE descriptions MATCH ? ' + ('AND m.split=? ' if split else '') +
            'ORDER BY bm25(descriptions), d.material_id LIMIT ?', (safe, split, limit) if split else (safe,limit))]
    return [lookup_material(database, material_id, split=split) for material_id in ids]


def main():
    p=argparse.ArgumentParser(); [p.add_argument('--'+s,required=True) for s in ('train','validation','test')]
    p.add_argument('--output',required=True); a=p.parse_args()
    print(build_index({s:getattr(a,s) for s in ('train','validation','test')},a.output))


if __name__ == '__main__': main()
