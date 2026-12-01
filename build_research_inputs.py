"""Recover real input fixtures and generate source-derived entity regression cases."""
from pathlib import Path
import hashlib,json,shutil,re,unicodedata
import pandas as pd
from textedge_router.common import ROOT,write_json,sha256
from textedge_router.canonicalize import canonicalize_splits

def heldout_entities():
    aliases=pd.read_parquet(ROOT/'mof_graphrag_expanded/output/normalized/aliases.parquet')
    # Gold comes from source relationships, never from EntityLinker outputs.
    def key(value):
        text=unicodedata.normalize('NFKC',str(value)).replace('\u200b','').replace('\ufeff','')
        return re.sub(r'\s+',' ',text).strip().casefold()
    # Case/Unicode variants are the same published name. Union their source
    # refcodes before defining ambiguity; do not use a case-sensitive gold set.
    aliases['alias_key']=aliases.alias.map(key)
    groups=aliases.groupby('alias_key')['refcode'].apply(lambda values:sorted(set(values))).to_dict()
    ordered=sorted(groups,key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    cases=[];counts={'unique_alias':0,'ambiguous_alias':0}
    for alias in ordered:
        if len(alias)<4 or len(alias)>150 or '\n' in alias:continue
        refs=groups[alias];category='unique_alias' if len(refs)==1 else 'ambiguous_alias'
        if counts[category]>=100:continue
        cases.append({'id':f'REGENERATED-{len(cases)+1}','category':category,
                      'question':f"Which CSD refcodes correspond to the published name '{alias}'?",
                      'expected':{'canonical_csd_refcodes':refs}})
        counts[category]+=1
    computational=pd.read_parquet(ROOT/'mof_graphrag_expanded/output/normalized/computational_properties.parquet')
    for code in sorted(computational.refcode.astype(str))[:25]:
        cases.append({'id':f'REGENERATED-{len(cases)+1}','category':'computational_property',
                      'question':f'What is the band gap of CSD {code}?',
                      'expected':{'canonical_csd_refcodes':[code]}})
    cases.append({'id':'REGENERATED-UNANSWERABLE','category':'unanswerable',
                  'question':'What is the density of completely-unpublished-material-987654321?',
                  'expected':{'canonical_csd_refcodes':[]}})
    return write_json(ROOT/'data/expanded_benchmark_v2.json',{
        'provenance':'New regression cases regenerated from real public aliases and computational tables; not recovered historical questions.',
        'gold_from_linker':False,'synthetic':False,'question_count':len(cases),'cases':cases})

def prepare_textedge():
    # Preserve earlier synthetic fixtures, then replace only their documented sample inputs.
    source=ROOT/'external/LLM-Prop/upstream/data/samples';target=ROOT/'external/LLM-Prop/data/samples'
    for path in source.glob('*.csv'):
        destination=target/path.name
        if destination.exists() and sha256(destination)!=sha256(path):
            backup=ROOT/'data/synthetic_backup/llmprop_samples'/path.name;backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():shutil.copy2(destination,backup)
        shutil.copy2(path,destination)
        write_json(str(destination)+'.manifest.json',{'synthetic':False,'source':'vertaix/LLM-Prop pinned public sample',
            'sha256':sha256(destination),'rows':len(pd.read_csv(destination))})
    raw=ROOT/'external/LLM-Prop/official_artifacts/extracted/TextEdge_v.1'
    paths={s:raw/f'{s}.csv' for s in ('train','validation','test')}
    output=ROOT/'data/textedge_real'
    if not (output/'manifest.json').exists():
        canonicalize_splits(paths,output)
    return write_json(output/'provenance.json',{'synthetic':False,'source':'vertaix/LLM-Prop public TextEdge v1',
        'raw_sha256':{s:sha256(p) for s,p in paths.items()}})

if __name__=='__main__':
    print('Entity regression cases:',heldout_entities()['question_count'],flush=True)
    print('Preparing full TextEdge data',flush=True);prepare_textedge();print('Real TextEdge ready',flush=True)
