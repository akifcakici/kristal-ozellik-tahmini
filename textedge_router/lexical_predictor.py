import argparse
import re
import sqlite3
import pandas as pd
from .retrieval import RetrievalIndex,run_expert
from .composition import parse_formula


def retrieval_query(formula,description):
    return ' '.join([*map(str.lower,parse_formula(formula)), *re.findall(r'\w+',description.lower())])


def index_from_database(database):
    import json
    from pathlib import Path
    from .common import read_json
    with sqlite3.connect(database) as con: df=pd.read_sql_query("SELECT * FROM materials WHERE split='train'",con)
    props=pd.json_normalize(df.pop('properties').map(json.loads))
    manifest=Path(str(database)+'.manifest.json')
    if manifest.exists():df['synthetic']=read_json(manifest).get('synthetic',False)
    return RetrievalIndex(pd.concat([df,props],axis=1))


def main():
    p=argparse.ArgumentParser();p.add_argument('--database',required=True);p.add_argument('--evaluation',required=True)
    p.add_argument('--output',required=True);p.add_argument('--neighbors',type=int,default=8);p.add_argument('--evaluation-split');a=p.parse_args()
    run_expert(index_from_database(a.database),a.evaluation,a.output,'lexical',a.neighbors)


if __name__=='__main__':main()
