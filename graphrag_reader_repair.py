"""Complete an empty refcode-only answer from verified alias edges, with provenance."""
import re
from entity_linker import normalize_alias

def complete_refcode_answer(question,link,tables):
    if link is None or not link.matched or link.ambiguous or len(link.canonical_refcodes)!=1:
        return None
    if not re.search(r'refcode|\bcsd\b|ref\s*code',question,re.I):return None
    if re.search(r'band\s*gap|\bBET\b|volume|hacim|stability|kararl|uptake|synthesis|sentez|\bDOI\b|publication|uygulama|application|how many|kaç',question,re.I):return None
    refcode=link.canonical_refcodes[0];canonical='MOF::'+refcode
    entities=tables['entities'];relations=tables['relationships'];units=tables['text_units']
    if not entities.title.eq(canonical).any():return None
    mentioned={normalize_alias(m.surface) for m in link.mentions}
    hits=[]
    for row in relations.loc[relations.target.eq(canonical)].itertuples():
        source=str(row.source)
        if not source.startswith('ALIAS::') or not str(row.description).startswith('[ALIAS_OF]'):continue
        alias=source[len('ALIAS::'):].rsplit('::',1)[0]
        if normalize_alias(alias) not in mentioned:continue
        text_ids=list(getattr(row,'text_unit_ids',[]))
        evidence=units.loc[units.id.isin(text_ids)]
        if evidence.empty or not any(refcode in str(t) and normalize_alias(alias) in normalize_alias(t) for t in evidence.text):continue
        hits.append((alias,row,text_ids))
    if not hits:return None
    alias=hits[0][0]
    ids=[str(getattr(row,'human_readable_id',row.id)) for _,row,_ in hits]
    return {
        'answer':f'{alias}; CSD refcode = {refcode}; [Data: Relationships ({", ".join(ids)})]',
        'completion_mode':'verified_alias_graph_evidence',
        'canonical_refcode':refcode,'relationship_ids':[str(row.id) for _,row,_ in hits],
        'text_unit_ids':sorted({str(t) for _,_,items in hits for t in items}),
        'reader_was_empty':True,'llm_generated':False,
    }
