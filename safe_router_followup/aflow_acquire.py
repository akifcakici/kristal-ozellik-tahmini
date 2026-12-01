"""AFLOW geometry-only cohort planning. Target retrieval is a separate phase."""
from collections import Counter
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from urllib.parse import quote

import requests

from v9_pure_equal_router.common import ROOT, key, read, save, sha, verify
from .run import DATA

OUT = Path(__file__).resolve().parent / 'aflow_study'
API = 'https://aflow.org/API/aflux/?'
BLIND = '$Egap(*),$Egap_type(*),$volume_cell(*),catalog(ICSD),geometry,positions_fractional,species,composition'
FIELDS = {'compound','auid','aurl','spacegroup_relax','Pearson_symbol_relax','catalog',
          'geometry','positions_fractional','species','composition'}
REGIMES = ('seen','novel','stress')
QUOTA = {'validation':40,'guard':40,'final':100}  # per input stratum
PAGE_SIZE, MAX_PAGES, SEED = 100, 80, 'aflow-safe-router-preregistered-01'
PROBES = {'aflow:00004d02b3df6ec5','aflow:00020519cafb4ce1','aflow:00b4d04d74833514',
          'aflow:00b47a9f8d66232f','aflow:00b4ba59a046dc4d','aflow:00b4c16987c3e675','aflow:00b43697fca50909'}
REFERENCES = [
    ROOT/'results/real_research/fair_router_v6/selected_structure_audit.sqlite3',
    ROOT/'results/real_research/jarvis_lockbox_600/structure_audit_quota.sqlite3',
    ROOT/'results/real_research/publication_benchmark_mp_fresh/structure_audit.sqlite3',
    ROOT/'results/real_research/jarvis_external_lockbox/structure_audit_cohort_v2.sqlite3',
]
ROBO = ROOT/'.venv_robocrys_lockbox/Scripts/python.exe'
WORKER = ROOT/'jarvis_lockbox_worker.py'


class AfluxUnavailable(RuntimeError):
    """The remote response could not be used. No row or page may be skipped."""


def get(query):
    url=API+quote(query,safe="(),*:$'_-")
    for i in range(4):
        try:
            r=requests.get(url,timeout=(10,30))
            r.raise_for_status()
            try:
                data=r.json()
            except ValueError as exc:
                body=r.text.strip()
                reason='DB Fail!null' if body=='DB Fail!null' else (
                    'empty body' if not body else 'invalid JSON body')
                raise AfluxUnavailable(f'HTTP {r.status_code}: {reason}') from exc
            if not isinstance(data,dict) or not data:
                raise ValueError('Unexpected AFLUX response shape: '+query)
            return data
        except (requests.RequestException,AfluxUnavailable) as exc:
            reason=str(exc) if isinstance(exc,AfluxUnavailable) else type(exc).__name__
            print(f'[AFLOW source] Attempt {i+1}/4 failed: {reason}',flush=True)
            if i==3:
                raise AfluxUnavailable(f'AFLOW returned no usable response after 4 attempts ({reason}). '
                                       'Keep checkpoints and retry the same phase after the source recovers.') from None
            time.sleep(2**(i+1))


def input_page(page):
    path=OUT/'pages'/f'{page:05d}.json'
    query=f'{BLIND},paging({page},{PAGE_SIZE})'
    if path.exists():
        result=read(path)
        if result['query']!=query or result['content_key']!=key(result['rows']):
            raise ValueError('Cached AFLOW inventory page changed.')
        rows,total=result['rows'],result['total']
    else:
        try:
            d=get(query)
        except AfluxUnavailable as exc:
            save(OUT/'transport_stop.json',{'status':'aflow_unavailable','page':page,
                 'request':query,'reason':str(exc),'page_skipped':False,
                 'time_utc':datetime.now(timezone.utc).isoformat()})
            raise
        ranked=[]
        for k,v in d.items():
            match=re.fullmatch(r'(\d+) of (\d+)',k)
            if not match or not isinstance(v,dict) or set(v)-FIELDS:
                raise ValueError('AFLOW mute/geometry projection violated; stopped before accepting candidates.')
            ranked.append((int(match[1]),int(match[2]),v))
        ranked.sort(key=lambda x:x[0])
        total=ranked[0][1]
        offset=(page-1)*PAGE_SIZE
        if any(number!=offset+i+1 or count!=total for i,(number,count,_) in enumerate(ranked)):
            raise ValueError('AFLUX pagination is not consistent.')
        rows=[r for _,_,r in ranked]
        save(path,{'query':query,'total':total,'rows':rows,'content_key':key(rows),
                   'retrieved_utc':datetime.now(timezone.utc).isoformat()})
    if any(set(r)-FIELDS for r in rows):
        raise ValueError('Unexpected fields in blind inventory.')
    return rows,total


def role(group):
    x=int(key([SEED,group])[:8],16)%100
    return 'validation' if x<28 else 'guard' if x<56 else 'final'


def structure(row):
    import numpy as np
    from pymatgen.core import Lattice, Structure, Composition
    sp=row['species']
    ns=row['composition']
    xyz=np.array(row['positions_fractional'],float)
    geometry=np.array(row['geometry'],float)
    if (geometry.shape!=(6,) or not np.isfinite(geometry).all() or
            len(sp)!=len(ns) or not all(float(c).is_integer() and c>0 for c in ns) or
            xyz.shape!=(sum(map(int,ns)),3) or not np.isfinite(xyz).all()):
        raise ValueError('Invalid source geometry or composition.')
    s=Structure(Lattice.from_parameters(*geometry),[e for e,n in zip(sp,ns) for _ in range(int(n))],xyz)
    if s.composition.reduced_composition!=Composition(row['compound']).reduced_composition:
        raise ValueError('AFLOW reported composition differs from geometry.')
    if not math.isfinite(s.volume) or s.volume<=0:
        raise ValueError('Invalid lattice volume.')
    return s


def describe(s):
    with TemporaryDirectory(prefix='description-',dir=OUT) as t:
        x,y=Path(t)/'in.json',Path(t)/'out.json'
        save(x,{'lattice_mat':s.lattice.matrix.tolist(),'elements':[str(i.specie) for i in s],
                'coords':s.frac_coords.tolist(),'cartesian':False})
        p=subprocess.run([str(ROBO),'-B',str(WORKER),'describe',str(x),str(y)],
                         capture_output=True,timeout=75)
        if p.returncode!=0 or not y.exists():
            raise ValueError('Robocrys failed: '+p.stderr.decode(errors='replace')[-300:])
        return read(y)['description']


def old_inputs():
    datasets=read(DATA)['datasets']
    masked, groups, ids=set(),set(),set()
    for name,spec in datasets.items():
        path=Path(spec['packet_path'])
        if sha(path)!=spec['packet_sha256']:
            raise ValueError('Reference input changed: '+name)
        with path.open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                ids.add(row['material_id'])
                masked.add(hashlib.sha256(row['masked_description'].encode()).digest())
                if name=='train':
                    groups.add(row['composition_group'])
    return masked,groups,ids


def prepare(pins, register_only=False):
    from jarvis_quota_selection import QuotaRegistry, MATCH
    from publication_integrity import composition_key
    from pymatgen.io.cif import CifWriter
    from v9_pure_equal_router.inputs import Canonicalizer
    from .run import BASE

    if not ROBO.is_file():
        raise FileNotFoundError('Existing Robocrys runtime missing: '+str(ROBO))
    source=OUT/'input_protocol.json'
    files={str(p):sha(p) for p in [*REFERENCES,DATA,WORKER,Path(__file__)]}
    config={'source':'AFLOW ICSD AFLUX geometry projection; live API, cached pages',
            'query':BLIND,'page_size':PAGE_SIZE,'max_pages':MAX_PAGES,
            'seed':SEED,'per_role_per_stratum':QUOTA,'reference_sha256':files,
            'probe_ids_excluded':sorted(PROBES),'structure_matcher':MATCH,
            'model_and_policy_code_pins':pins,
            'selection':'masked length and TRAIN composition only; roles assigned by source composition hash',
            'label_scope':'availability only; values muted. Binary directness assessed only for positive gaps with explicit type.'}
    if source.exists() and read(source)!=config:
        raise ValueError('Input protocol or pinned reference changed.')
    if not source.exists(): save(source,config)
    if register_only:
        print('[lock] Study protocol registered; no candidate or target request.',flush=True)
        return
    done=OUT/'cohorts_blind.json'
    if done.exists():
        data=read(done)
        if data['input_protocol_sha256']!=sha(source) or data['cohorts_key']!=key(data['cohorts']):
            raise ValueError('Blind cohort lock changed.')
        print('[cache] Blind AFLOW cohorts are locked.',flush=True)
        return
    masked, groups, ids=old_inputs()
    canonical=Canonicalizer()
    stress_cut=read(BASE/'prepared/complete.json')['train_text_stress_cut']
    _,total=input_page(1)  # page one is a pilot; never select from it
    pages=sorted(range(2,math.ceil(total/PAGE_SIZE)+1),key=lambda i:key([SEED,i]))[:MAX_PAGES]
    counts=Counter()
    cohorts={r:[] for r in QUOTA}
    checked=set()
    loaded_groups=set()
    def filled():
        return all(counts[(r,s)]>=q for r,q in QUOTA.items() for s in REGIMES)

    with ExitStack() as stack:
        refs=[stack.enter_context(closing(sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True))) for p in REFERENCES]
        registry=stack.enter_context(closing(QuotaRegistry(OUT/'structure_audit.sqlite3')))
        journal=stack.enter_context(closing(sqlite3.connect(OUT/'input_checkpoints.sqlite3')))
        journal.execute('create table if not exists decisions(mid text primary key, payload text not null)')
        # Rebuild accepted input bookkeeping in the original deterministic order.
        for mid,payload in journal.execute('select mid,payload from decisions order by rowid'):
            checked.add(mid)
            item=json.loads(payload)
            if item.get('accepted'):
                counts[(item['role'],item['stratum'])]+=1
                cohorts[item['role']].append(item)
                masked.add(bytes.fromhex(item['masked_sha256']))
        print('[AFLOW resume]',len(checked),'checkpointed decisions;',sum(counts.values()),
              'accepted.',flush=True)
        for page in pages:
            if filled(): break
            print('[AFLOW page]',page,'cached' if (OUT/'pages'/f'{page:05d}.json').exists() else 'requesting',
                  flush=True)
            docs,now=input_page(page)
            if now!=total: raise ValueError('AFLOW inventory count changed; no mixing inventories.')
            for raw in docs:
                if filled(): break
                mid=raw['auid']
                if not re.fullmatch(r'aflow:[0-9a-f]{16}',mid): raise ValueError('Unexpected AFLOW identifier.')
                if mid in checked or mid in ids or mid in PROBES: continue
                checked.add(mid)
                if len(checked)%10==0:
                    print('[AFLOW candidates]',len(checked),'encountered;',sum(counts.values()),
                          'accepted;',sum(counts[(r,'stress')] for r in QUOTA),'stress.',flush=True)
                group=composition_key(raw['compound'])
                dst=role(group)
                if all(counts[(dst,s)]>=QUOTA[dst] for s in REGIMES): continue
                try:
                    s=structure(raw)
                    cif=str(CifWriter(s))
                    if group not in loaded_groups:
                        for i,db in enumerate(refs):
                            rows=db.execute('select owner,mid,comp,desc_hash,cif_hash,cif,parsed,error from structures where comp=?',(group,))
                            registry.db.executemany('insert or ignore into structures values (?,?,?,?,?,?,?,?)',
                                                    (('reference'+str(i)+':'+r[0],*r[1:]) for r in rows))
                        registry.db.commit()
                        loaded_groups.add(group)
                    # Structural rejection does not depend on the generated text.
                    # Use the source ID only for this geometry probe; the real
                    # description is still audited below before accepting a row.
                    probe=SimpleNamespace(material_id=mid,formula=raw['compound'],
                                          description=mid,cif_structure=cif)
                    ok,reason,witness=registry.accept(probe)
                    if not ok:
                        registry.db.commit()
                        journal.execute('insert into decisions values (?,?)',(mid,json.dumps({
                            'accepted':False,'reason':reason,'witness':witness,'stage':'before_description'})))
                        journal.commit()
                        continue
                    text=describe(s)
                    packet=canonical.packet(mid,text)
                except (ValueError, KeyError, subprocess.TimeoutExpired) as ex:
                    journal.execute('insert into decisions values (?,?)',(mid,json.dumps({'accepted':False,'reason':str(ex)})))
                    journal.commit()
                    continue
                stratum='stress' if len(packet['masked_description'])>=stress_cut else (
                    'seen' if packet['composition_group'] in groups and packet['reduced_formula'] else 'novel')
                if counts[(dst,stratum)]>=QUOTA[dst]: continue
                token=hashlib.sha256(packet['masked_description'].encode()).digest()
                if token in masked:
                    journal.execute('insert into decisions values (?,?)',(mid,json.dumps({'accepted':False,'reason':'masked_text_duplicate'})))
                    journal.commit()
                    continue
                query=SimpleNamespace(material_id=mid,formula=raw['compound'],description=text,cif_structure=cif)
                accepted,reason,witness=registry.accept(query)
                item={'accepted':accepted,'reason':reason,'witness':witness}
                if accepted:
                    item.update(role=dst,stratum=stratum,source_group=group,packet=packet,geometry_key=key(raw),
                                lattice=raw['geometry'],volume_check=s.volume,masked_sha256=token.hex(),source_page=page)
                    registry.add_row(query,'aflow-study')
                    counts[(dst,stratum)]+=1
                    cohorts[dst].append(item)
                    masked.add(token)
                # Reconcile in favour of fail-closed rejection if interrupted
                # after recording a reference but before registering its row.
                registry.db.commit()
                journal.execute('insert into decisions values (?,?)',(mid,json.dumps(item,ensure_ascii=False)))
                journal.commit()
            print('[AFLOW blind]',page,len(checked),dict(counts),flush=True)
    if not filled():
        save(OUT/'eligibility_stop.json',{'status':'quota_not_met','counts':{r:{s:counts[(r,s)] for s in REGIMES} for r in QUOTA}})
        raise ValueError('Input-only quotas not met in the predeclared scan. Do not loosen rules after scoring.')
    verify(files)
    save(done,{'cohorts':cohorts,'cohorts_key':key(cohorts),'input_protocol_sha256':sha(source)})
    print('[lock] AFLOW input cohorts fixed before target retrieval.',flush=True)
