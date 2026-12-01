"""Checkpointed, label-blind input screening for the registered band-gap study."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from filelock import FileLock
from pymatgen.io.cif import CifWriter

import aflow_rest_safe_router as archive
import router_transfer_benchmark as transfer
from jarvis_quota_selection import QuotaRegistry
from publication_integrity import composition_key
from register_router_prospective import OUT, QUOTA
from v9_pure_equal_router.common import key, read, save, sha, verify
from v9_pure_equal_router.inputs import Canonicalizer


def reference(path):
    return closing(archive.read_archive(path))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--max-new-entries',type=int,default=None)
    args=ap.parse_args()
    if args.max_new_entries is not None and args.max_new_entries<1:
        raise ValueError('Use a positive checkpoint budget.')
    with (FileLock(str(OUT/'run.lock'),timeout=0),
          FileLock(str(archive.PRIOR/'study.lock'),timeout=0),
          FileLock(str(transfer.AFROOT/'study.lock'),timeout=0)):
        screen(args.max_new_entries)


def screen(budget):
    status=read(OUT/'registration_status.json')
    if status['status']!='policy_and_candidate_order_frozen':
        raise ValueError('Development policy was not accepted.')
    verify(status['artifacts'])
    protocol=read(OUT/'protocol.json')
    plan=read(OUT/'candidate_plan.json')
    verify({str(transfer.AFROOT/'input_checkpoints.sqlite3'):plan['rest_decisions_sha256'],
            str(transfer.AFROOT/'archive_inventory.json'):plan['inventory_sha256']})
    marker=OUT/'input_screen_started.json'
    refs=[*archive.geometry.REFERENCES, archive.PRIOR/'structure_audit.sqlite3',
          transfer.AFROOT/'structure_audit.sqlite3']
    for f in refs:archive.require_standalone_archive(f)
    screening={'registration_sha256':sha(OUT/'registration_status.json'),
               'screen_code_sha256':sha(Path(__file__)),
               'reference_sha256':{str(f):sha(f) for f in refs},
               'target_access':False,'mask_version':'registered V9 Canonicalizer'}
    if marker.exists() and read(marker)!=screening:
        raise ValueError('Screening protocol/reference changed.')
    if not marker.exists():save(marker,screening)
    if (OUT/'cohorts_blind.json').exists():
        q=read(OUT/'cohorts_blind.json')
        if q['screening_sha256']!=sha(marker) or q['cohorts_key']!=key(q['cohorts']):
            raise ValueError('Existing cohort lock changed.')
        print('Prospective inputs already locked:',len(q['cohorts']['final']),flush=True)
        return
    exposed=set(plan['legacy_ids'])|set(plan['development_ids'])
    with reference(transfer.AFROOT/'input_checkpoints.sqlite3') as old:
        exposed.update(r['mid'] for (s,) in old.execute('select data from decisions')
                       for r in [json.loads(s)] if r.get('mid'))
    forbidden_comp=set(plan['development_compositions'])
    old_masks,_,known=archive.geometry.old_inputs()
    for rows in read(transfer.AFROOT/'cohorts_blind.json')['cohorts'].values():
        old_masks.update(bytes.fromhex(r['masked_sha256']) for r in rows)
        forbidden_comp.update(r['source_group'] for r in rows)
    exposed.update(known)
    canonical=Canonicalizer()
    with reference(transfer.AUDIT) as tr:
        train_groups={s for (s,) in tr.execute("select distinct comp from structures where owner='v6_train'")}
    fixed_order=plan['ordered_paths'][:protocol['max_paths']]
    with ExitStack() as stack:
        db=stack.enter_context(closing(sqlite3.connect(OUT/'input_checkpoints.sqlite3')))
        reg=stack.enter_context(closing(QuotaRegistry(OUT/'structure_audit.sqlite3')))
        rf=[stack.enter_context(reference(p)) for p in refs]
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=5))
        stack.enter_context(patch.object(archive.geometry,'OUT',OUT))
        db.execute('create table if not exists decisions (entry text primary key, data text not null)')
        rows=list(db.execute('select entry,data from decisions order by rowid'))
        if [e for e,_ in rows]!=fixed_order[:len(rows)]:raise ValueError('Prospective candidate order changed.')
        accepted=[]
        for _,raw in rows:
            item=json.loads(raw)
            if item.get('accepted'):
                accepted.append(item)
                old_masks.add(bytes.fromhex(item['masked_sha256']))
            if item.get('mid'):exposed.add(item['mid'])
        counts=Counter(x['stratum'] for x in accepted)
        loaded=set()
        def inspect(entry):
            mid=archive.input_entry(entry,archive.blind_request)
            fail={'accepted':False,'mid':mid}
            if mid in exposed:return {**fail,'reason':'exposed_identity'}
            form=archive.blind_request(tuple(entry.split('/')),'compound')
            group=composition_key(form)
            if group in forbidden_comp:return {**fail,'reason':'development_composition'}
            which='train_formula_seen' if group in train_groups else 'train_formula_unseen'
            if counts[which]>=QUOTA[which]:return {**fail,'reason':'stratum_full'}
            keys=archive.available_fields(entry,archive.blind_request)
            if not {'Egap',*archive.GEOMETRY_FIELDS}<=keys:return {**fail,'reason':'required_fields_unavailable'}
            raw=archive.input_geometry(entry,mid,pool,archive.blind_request)
            if raw['compound']!=form:raise ValueError('The same archive field changed during screening.')
            try:
                s=archive.geometry.structure(raw)
                cif=str(CifWriter(s))
                if group not in loaded:
                    for j,src in enumerate(rf):
                        reference_rows=src.execute('select owner,mid,comp,desc_hash,cif_hash,cif,parsed,error '
                                                   'from structures where comp=?',(group,))
                        reg.db.executemany('insert or ignore into structures values (?,?,?,?,?,?,?,?)',
                            ((f'ref{j}:'+r[0],*r[1:]) for r in reference_rows))
                    reg.db.commit();loaded.add(group)
                reg.db.execute('delete from structures where owner=? and mid=?',('prospective',mid))
                reg.db.commit()
                probe=SimpleNamespace(material_id=mid,formula=form,description=mid,cif_structure=cif)
                ok,reason,witness=reg.accept(probe)
                if not ok:return {**fail,'reason':reason,'witness':witness}
                desc=archive.geometry.describe(s)
                packet=canonical.packet(mid,desc)
            except (ValueError,KeyError,subprocess.TimeoutExpired) as exc:
                return {**fail,'reason':str(exc)}
            token=hashlib.sha256(packet['masked_description'].encode()).digest()
            if token in old_masks:return {**fail,'reason':'exact_masked_description'}
            query=SimpleNamespace(material_id=mid,formula=form,description=desc,cif_structure=cif)
            ok,reason,witness=reg.accept(query)
            if not ok:return {**fail,'reason':reason,'witness':witness}
            reg.add_row(query,'prospective')
            old_masks.add(token)
            return {'accepted':True,'mid':mid,'entry':entry,'packet':packet,'stratum':which,
                    'source_group':group,'geometry_key':key(raw),'masked_sha256':token.hex()}

        n=len(rows)
        window=fixed_order[n:] if budget is None else fixed_order[n:n+budget]
        for entry in window:
            if all(counts[k]==v for k,v in QUOTA.items()):break
            print('[blind screening]',n+1,entry,dict(counts),flush=True)
            try:
                item=inspect(entry)
            except archive.RecordUnavailable as exc:
                item={'accepted':False,'reason':'confirmed_archive_record_unavailable','field':exc.field,
                      'http':exc.statuses}
            if item.get('mid'):exposed.add(item['mid'])
            if item['accepted']:
                accepted.append(item);counts[item['stratum']]+=1
            reg.db.commit()
            db.execute('insert into decisions values (?,?)',(entry,json.dumps(item,ensure_ascii=False)))
            db.commit();n+=1
            print('[checkpoint]',n,'accepted',len(accepted),item.get('reason','eligible'),flush=True)
        done=all(counts[k]==v for k,v in QUOTA.items())
        if done:
            verify(screening['reference_sha256'])
            out={'cohorts':{'final':accepted},'screening_sha256':sha(marker)}
            out['cohorts_key']=key(out['cohorts'])
            save(OUT/'cohorts_blind.json',out)
        save(OUT/'input_screen_status.json',{'checked':n,'accepted':dict(counts),
            'completed':done,'inventory_exhausted':n==len(fixed_order) and not done,'target_access':False})
        if n==len(fixed_order) and not done:
            raise ValueError('Registered quotas could not be met; no rows will be substituted.')


if __name__=='__main__':
    try:
        main()
    except archive.ArchiveUnavailable as exc:
        print('[AFLOW transport paused]',exc,flush=True)
        raise SystemExit(75)
