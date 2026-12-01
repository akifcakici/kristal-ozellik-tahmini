"""Input-only exposure census and cached crystallographic equivalence checks.

No target columns are read. Unknown/failed structure comparisons fail closed.
"""
from pathlib import Path
import csv,hashlib,json,re,sqlite3,unicodedata,warnings
import pandas as pd
from tqdm import tqdm
from textedge_router.common import ROOT,sha256,write_json,read_json
from textedge_router.split_keys import composition_key

INPUT_COLUMNS=['material_id','formula','description','cif_structure']
MATCH_SETTINGS=dict(ltol=.1,stol=.1,angle_tol=2,primitive_cell=True,scale=False,
                    attempt_supercell=True,allow_subset=False)

def normalized(value):return ' '.join(unicodedata.normalize('NFKC',str(value)).casefold().split())
def text_key(value):return hashlib.sha256(normalized(value).encode()).hexdigest()

def input_frame(path,allow_duplicate_ids=False):
    frame=pd.read_csv(path,usecols=lambda c:c in INPUT_COLUMNS,keep_default_na=False)
    if not {'material_id','formula','description','cif_structure'}.issubset(frame):
        raise ValueError('Strict structure audit requires material_id, formula, description and cif_structure: '+str(path))
    if frame.material_id.eq('').any() or (not allow_duplicate_ids and frame.material_id.duplicated().any()):raise ValueError('Invalid/duplicate candidate IDs')
    return frame[INPUT_COLUMNS]

def target_text_present(description):
    return bool(re.search(r'\b(?:unit.?cell\s+)?volume\b|\bband\s*gap\b|\bis_gap_direct\b|\b(?:direct|indirect)\s+(?:band\s*)?gap\b|Å\s*(?:³|\^?3)|angstroms?\s*(?:cubed|\^?3)',str(description),re.I))

def exposure_census(output,source_test,train_path):
    """Conservative: count prepared rows, model outputs, Qwen cache and screened pools."""
    output=Path(output);existing=output/'exposure_ledger.json'
    if existing.exists() and (output/'selection_config.json').exists():return read_json(existing)
    ids=set();real_ids=set();files={};unparseable=[]
    for base in (ROOT/'results',ROOT/'data/textedge_protocols'):
        if not base.exists():continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or output==path or output in path.parents:continue
            if path.suffix.lower()=='.csv':
                with path.open(encoding='utf-8-sig',newline='') as stream:
                    header=next(csv.reader(stream),[])
                if 'material_id' not in header:continue
                values=pd.read_csv(path,usecols=['material_id'],dtype=str,keep_default_na=False).material_id
                ids.update(values[values.ne('')]);files[str(path.relative_to(ROOT))]=sha256(path)
                manifest=Path(str(path)+'.manifest.json')
                synthetic=read_json(manifest).get('synthetic') if manifest.exists() else None
                if synthetic is False or ('real_research' in path.parts and synthetic is not True):real_ids.update(values[values.ne('')])
            elif path.suffix.lower()=='.jsonl':
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        if not line.strip():continue
                        try:item=json.loads(line)
                        except ValueError:
                            unparseable.append(str(path.relative_to(ROOT)));continue
                        if isinstance(item,dict) and item.get('material_id'):
                            ids.add(str(item['material_id']))
                            if item.get('synthetic') is False or 'real_research' in path.parts:real_ids.add(str(item['material_id']))
                files[str(path.relative_to(ROOT))]=sha256(path)
    qwen=ROOT/'results/real_research/qwen_responses.sqlite3'
    if qwen.exists():
        with sqlite3.connect(qwen.as_uri()+'?mode=ro',uri=True) as db:
            tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
            if 'crystals' in tables:
                for mid,result in db.execute('select material_id,result from crystals'):
                    ids.add(str(mid))
                    if json.loads(result).get('synthetic') is False:real_ids.add(str(mid))
    # Reconstruct the ENTIRE v3 screening pool, not only its selected 300 rows.
    screened=set();v3=ROOT/'results/real_research/semantic_v3/high_volume_assets/selection.json'
    if v3.exists():
        if read_json(v3)['source_sha256']!=sha256(source_test):raise ValueError('Historical screening source changed; exposure census cannot be reconstructed')
        train=pd.read_csv(train_path,usecols=['formula'],keep_default_na=False)
        from semantic_sample_audit import composition_key as old_key
        known={old_key(f) for f in train.formula.unique()}
        raw=input_frame(source_test);old_excluded=set()
        for split in ('test','confirmation','composition_ood'):
            path=ROOT/f'results/real_research/semantic_v2/{split}_blind.csv'
            old_excluded.update(pd.read_csv(path,usecols=['material_id']).material_id)
        mask=~raw.formula.map(old_key).isin(known)&~raw.material_id.isin(old_excluded)&raw.description.str.strip().str.len().ge(80)
        screened.update(raw.loc[mask,'material_id'])
        files[str(v3.relative_to(ROOT))]=sha256(v3)
    if existing.exists():
        previous=output/('exposure_ledger.previous.'+sha256(existing)[:12]+'.json')
        if not previous.exists():previous.write_bytes(existing.read_bytes())
    return write_json(existing,{'prediction_or_prepared_ids':sorted(ids),'input_screened_ids':sorted(screened),
        'real_exposed_ids':sorted(real_ids|screened),
        'exclude_ids':sorted(ids|screened),'files':files,'strict_input_novelty':True,
        'unparseable_artifacts':sorted(set(unparseable)),
        'note':'This conservative local census cannot prove absence of exposure outside this workspace.'})

class StructureRegistry:
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=60)
        self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS structures(owner TEXT, mid TEXT, comp TEXT, desc_hash TEXT, cif_hash TEXT,
                cif TEXT, parsed TEXT, error TEXT, PRIMARY KEY(owner,mid));
            CREATE INDEX IF NOT EXISTS ix_comp ON structures(comp);
            CREATE INDEX IF NOT EXISTS ix_desc ON structures(desc_hash);
            CREATE INDEX IF NOT EXISTS ix_cif ON structures(cif_hash);
            CREATE TABLE IF NOT EXISTS sources(owner TEXT PRIMARY KEY, digest TEXT);
            CREATE TABLE IF NOT EXISTS comparisons(a TEXT,b TEXT,settings TEXT,result INTEGER,PRIMARY KEY(a,b,settings));''')
        try:
            from pymatgen.core.structure_matcher import StructureMatcher,ElementComparator
        except ImportError:
            from pymatgen.analysis.structure_matcher import StructureMatcher,ElementComparator
        self.matcher=StructureMatcher(**MATCH_SETTINGS,comparator=ElementComparator())
        self.settings=json.dumps({**MATCH_SETTINGS,'comparator':'ElementComparator'},sort_keys=True)

    def close(self):self.db.close()

    def add_source(self,path,owner,only_ids=None):
        digest=sha256(path);done=self.db.execute('select digest from sources where owner=?',(owner,)).fetchone()
        if done:
            if done[0]!=digest:raise ValueError('Structure reference changed: '+owner)
            return
        frame=input_frame(path,allow_duplicate_ids=True)
        if only_ids is not None:frame=frame.loc[frame.material_id.isin(only_ids)]
        duplicated_ids=bool(frame.material_id.duplicated(keep=False).any())
        for i,row in enumerate(tqdm(frame.itertuples(index=False),total=len(frame),desc='Structure references: '+owner)):
            row_owner=owner+':'+text_key(row.cif_structure) if duplicated_ids else owner
            self.add_row(row,row_owner)
            if i%1000==0:self.db.commit()
        self.db.execute('insert into sources values (?,?)',(owner,digest));self.db.commit()

    def add_row(self,row,owner):
        self.db.execute('insert or ignore into structures values (?,?,?,?,?,?,NULL,NULL)',
            (owner,str(row.material_id),composition_key(row.formula),text_key(row.description),text_key(row.cif_structure),str(row.cif_structure)))

    def _parse(self,cif):
        from pymatgen.core import Structure
        if not str(cif).strip():raise ValueError('Empty CIF')
        if len(re.findall(r'^\s*data_',str(cif),flags=re.M))!=1:raise ValueError('Ambiguous or missing CIF data block')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return Structure.from_str(str(cif),fmt='cif')

    def accept(self,row):
        comp=composition_key(row.formula);desc=text_key(row.description);ch=text_key(row.cif_structure)
        duplicate=self.db.execute('select mid from structures where mid=? OR desc_hash=? OR cif_hash=? limit 1',
                                  (str(row.material_id),desc,ch)).fetchone()
        if duplicate:return False,'id_or_exact_input_duplicate',duplicate[0]
        if target_text_present(row.description):return False,'explicit_target_in_description',None
        try:query=self._parse(row.cif_structure)
        except Exception as exc:return False,'candidate_structure_unreadable:'+type(exc).__name__,None
        # The declared composition must match the parsed crystallographic input.
        actual=''.join(str(e)+str(n) for e,n in query.composition.get_el_amt_dict().items())
        if composition_key(actual)!=comp:return False,'formula_structure_mismatch',None
        refs=self.db.execute('select owner,mid,cif_hash,cif,parsed,error from structures where comp=?',(comp,)).fetchall()
        from pymatgen.core import Structure
        for owner,mid,other_hash,cif,parsed,error in refs:
            if error:return False,'reference_structure_unreadable',mid
            cached=self.db.execute('select result from comparisons where a=? and b=? and settings=?',
                                   (ch,other_hash,self.settings)).fetchone()
            if cached:
                if cached[0]:return False,'equivalent_structure',mid
                continue
            try:
                reference=Structure.from_dict(json.loads(parsed)) if parsed else self._parse(cif)
                if not parsed:self.db.execute('update structures set parsed=? where owner=? and mid=?',(json.dumps(reference.as_dict()),owner,mid))
                match=bool(self.matcher.fit(query,reference) or self.matcher.fit(reference,query))
            except Exception as exc:
                self.db.execute('update structures set error=? where owner=? and mid=?',(type(exc).__name__,owner,mid));self.db.commit()
                return False,'unresolved_structure_comparison',mid
            self.db.execute('insert or replace into comparisons values (?,?,?,?)',(ch,other_hash,self.settings,int(match)))
            if match:self.db.commit();return False,'equivalent_structure',mid
        return True,'accepted',None

def strict_model_inputs(frame):
    allowed={'material_id','formula','description'}
    if set(frame)-allowed:raise ValueError('Publication model inputs may only contain ID, formula and description')
    if frame.material_id.duplicated().any() or frame.material_id.eq('').any():raise ValueError('Invalid blind IDs')
    if frame.formula.str.strip().eq('').any() or frame.description.str.strip().eq('').any():raise ValueError('Missing scientific model inputs')
    if frame.description.map(target_text_present).any():raise ValueError('Explicit target value/text in model description')
    return frame
