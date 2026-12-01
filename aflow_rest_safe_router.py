"""Independent AFLOW ICSD study using the official entry REST archive, not AFLUX."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.parse import quote

import requests
from filelock import FileLock

from safe_router_followup import aflow_acquire as geometry
from v9_pure_equal_router.common import ROOT, key, read, save, sha, verify

PRIOR = geometry.OUT
OUT = ROOT / 'safe_router_followup/aflow_rest_study'
URL = 'https://aflowlib.duke.edu/AFLOWDATA/ICSD_WEB/'
MIRROR = 'https://aflow.org/AFLOWDATA/ICSD_WEB/'
SEED = 'aflow-icsd-rest-blind-01'
QUOTA = {'validation': 30, 'guard': 30, 'final': 90}  # per composition stratum
STRATA = ('seen', 'novel')
MAX_CANDIDATES = 16000
TARGET_FIELDS = ('Egap', 'Egap_type', 'volume_cell')
GEOMETRY_FIELDS = ('compound', 'geometry', 'positions_fractional', 'species', 'composition')
ID = re.compile(r'aflow:[0-9a-f]{16}')
SEGMENT = re.compile(r'[A-Za-z0-9_.+:\-]+')
PROBE_ENTRY = 'FCC/Fe1_ICSD_185748'
PROBE_ID = 'aflow:2c054f1a3430dd20'
HTTP = threading.local()
ROW_ERRORS = {404, 410, 500}
RECOVERY_V1_SHA = '5ad79b7f32999f1b179c65188c8a9ca3f116d2171304d91459d985e7dd2d6895'
RECOVERY_V2 = 'input_protocol_rest_recovery_v2.json'
PREVIOUS_PINS = {
    'aflow_rest_safe_router.py': '36d5bfb5cf5ba0bf9a615e3787b0812fc63dec7a2936b2e1f3b884ce097549a8',
    'run_aflow_rest_safe_router.ps1': '91c00f79d7c6ca9e8992846c17fc4cf5b83a98c5a0772be95c1d66916e11e433',
}


class ArchiveUnavailable(RuntimeError):
    pass


class RecordUnavailable(ArchiveUnavailable):
    def __init__(self, entry, field, statuses):
        self.entry, self.field, self.statuses = entry, field, statuses
        super().__init__(f'{entry}/{field}: confirmed record-level failures {statuses}')


def request(relative, field, origin=URL, retries=3, row_failures_required=None):
    if any(not SEGMENT.fullmatch(p) or p in ('.', '..') for p in relative):
        raise ValueError('Unexpected archive directory name.')
    url = origin + ''.join(quote(p, safe='')+'/' for p in relative) + '?' + field
    if not hasattr(HTTP, 'session'):
        HTTP.session = requests.Session()
    statuses = []
    for i in range(retries):
        status = None
        try:
            with HTTP.session.get(url, timeout=(8, 18), allow_redirects=False) as r:
                status = r.status_code
                if r.status_code != 200:
                    raise ArchiveUnavailable(f'HTTP {r.status_code}')
                value = r.json()
                if value is None:
                    raise ArchiveUnavailable('empty JSON value')
                return value
        except (requests.RequestException, ValueError, ArchiveUnavailable) as exc:
            statuses.append(status)
            if i == retries-1:
                required = retries if row_failures_required is None else row_failures_required
                if (sum(s in ROW_ERRORS for s in statuses) >= required
                        and all(s is None or s in ROW_ERRORS for s in statuses)):
                    raise RecordUnavailable('/'.join(relative),field,statuses) from exc
                detail = str(exc) if isinstance(exc, ArchiveUnavailable) else type(exc).__name__
                raise ArchiveUnavailable(f'{url}: {detail}; attempts={statuses}; no archive entry was skipped.') from exc
            print(f'[REST retry] {"/".join(relative) or "ICSD"}/{field} '
                  f'({i+1}/{retries}); status={status if status is not None else "transport"}', flush=True)
            time.sleep(i+1)


def blind_request(relative, field):
    if field not in ('auid', 'keywords', *GEOMETRY_FIELDS):
        raise ValueError('Non-input field requested before the prediction lock.')
    try:
        return request(relative,field,retries=3,row_failures_required=2)
    except ArchiveUnavailable as primary:
        try:
            return request(relative,field,origin=MIRROR,retries=1)
        except ArchiveUnavailable as mirror:
            if not (isinstance(primary,RecordUnavailable) and isinstance(mirror,RecordUnavailable)):
                raise ArchiveUnavailable(f'AFLOW request not resolved on either official URL. '
                                         f'Primary: {primary}; alternate: {mirror}. '
                                         'Candidate not consumed.') from mirror
            # Same field, known-good control. If the service is down or rate
            # limited we stop without consuming any candidate in the sequence.
            probe = tuple(PROBE_ENTRY.split('/'))
            try:
                request(probe,field,retries=1)
                request(probe,field,origin=MIRROR,retries=1)
            except ArchiveUnavailable as outage:
                raise ArchiveUnavailable('AFLOW health control failed; candidate not consumed.') from outage
            raise RecordUnavailable(primary.entry,field,
                                    {'duke':primary.statuses, 'aflow.org':mirror.statuses,
                                     'same_field_health_controls':[200,200]}) from mirror


def entries(relative):
    value = request(relative, 'aflowlib_entries')
    if (not isinstance(value, list) or not value or
            not all(isinstance(x, str) and SEGMENT.fullmatch(x)
                    and x not in ('.', '..') for x in value) or len(set(value)) != len(value)):
        raise ValueError('Invalid archive directory listing.')
    return sorted(value)


def inventory():
    path = OUT/'archive_inventory.json'
    if path.exists():
        data = read(path)
        if data['catalog_key'] != key(data['entries']) or data['source'] != URL:
            raise ValueError('Archive inventory lock changed.')
        print('[REST cache] Directory snapshot:', len(data['entries']), 'paths.', flush=True)
        return data
    roots = OUT/'archive_catalog'/'root.json'
    if not roots.exists():
        save(roots, entries(()))

    def branch(lattice):
        part = OUT/'archive_catalog'/f'{lattice}.json'
        if not part.exists():
            save(part, entries((lattice,)))
        rows = read(part)
        print('[REST catalog]', lattice, len(rows), flush=True)
        return [lattice+'/'+row for row in rows]

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = [entry for batch in pool.map(branch, read(roots)) for entry in batch]
    result.sort(key=lambda entry: (key([SEED, entry]), entry))
    data = {'source': URL, 'entries': result, 'catalog_key': key(result)}
    save(path, data)
    return data


def require_standalone_archive(path):
    wal = path.with_name(path.name+'-wal')
    try:
        size = wal.stat().st_size
    except FileNotFoundError:
        return
    if size:
        raise ValueError(f'Pinned SQLite archive has a nonempty WAL ({size} bytes): {path}. '
                         'Close the archive writer and let SQLite checkpoint; no files were removed.')


def read_archive(path):
    # The protocol pins the main DB file. An empty WAL or a shared-memory
    # sidecar left by a reader contains no data and is not a writer lock.
    # Do not let SQLite consume a nonempty WAL outside the pinned main file.
    require_standalone_archive(path)
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)


def prior_exposure(pages, journal):
    mids, paths = set(geometry.PROBES) | {PROBE_ID}, {PROBE_ENTRY}
    for page in pages:
        raw = read(page)
        if raw['content_key'] != key(raw['rows']) or any(set(x)-geometry.FIELDS for x in raw['rows']):
            raise ValueError('Prior blind inventory changed.')
        for item in raw['rows']:
            mids.add(item['auid'])
            path = item['aurl'].partition('ICSD_WEB/')[2].strip('/')
            if not path:
                raise ValueError('Unrecognized prior archive path.')
            paths.add(path)
    with closing(read_archive(journal)) as db:
        decisions = {mid for (mid,) in db.execute('select mid from decisions')}
    if not decisions <= mids:
        raise ValueError('A prior audited AUID is missing from the exposure ledger.')
    return mids, paths, len(decisions)


def role(group):
    pct = int(key([SEED, group])[:8], 16) % 100
    return 'validation' if pct < 28 else 'guard' if pct < 56 else 'final'


def input_entry(entry, getter=request):
    bits = tuple(entry.split('/'))
    mid = getter(bits, 'auid')
    if not isinstance(mid, str) or not ID.fullmatch(mid):
        raise ValueError('Invalid AFLOW archive AUID: '+entry)
    return mid


def available_fields(entry, getter=request):
    fields = getter(tuple(entry.split('/')), 'keywords')
    if (not isinstance(fields, list) or not fields or
            not all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9_]+', x) for x in fields)):
        raise ValueError('Unexpected AFLOW field availability response: '+entry)
    return set(fields)


def input_geometry(entry, mid, pool, getter=request):
    bits = tuple(entry.split('/'))
    values = pool.map(lambda field: getter(bits, field), GEOMETRY_FIELDS)
    return {'auid': mid, 'entry': entry, **dict(zip(GEOMETRY_FIELDS, values))}


def bind_protocol(protocol):
    original = OUT/'input_protocol.json'
    previous = OUT/'input_protocol_rest_recovery_v1.json'
    active = OUT/RECOVERY_V2
    markers = ('cohorts_blind.json','development_labels_opened.json',
               'final_prediction_lock.json','final_labels_opened.json','sealed_targets')
    if not original.exists():
        if (OUT/'input_checkpoints.sqlite3').exists() or previous.exists() or active.exists():
            raise ValueError('Missing original blind protocol; cannot bind existing checkpoints.')
        save(original,protocol)
    old = read(original)
    new_pins = protocol['model_and_policy_code_pins']
    if old != protocol:
        old_pins = dict(new_pins)
        old_pins.update({str(ROOT/name):value for name,value in PREVIOUS_PINS.items()})
        if old != {**protocol,'model_and_policy_code_pins':old_pins}:
            raise ValueError('Unexpected archive protocol change; existing results preserved.')
    prior_sha = sha(previous) if previous.exists() else None
    if prior_sha is not None and prior_sha != RECOVERY_V1_SHA:
        raise ValueError('Unexpected previous availability protocol; cannot rebind existing decisions.')
    amendment = {**protocol,'original_protocol_sha256':sha(original),
                 'previous_recovery_sha256':prior_sha,
                 'sqlite_snapshot_rule':'Read pinned main databases without sidecars; empty WALs are '
                     'permitted, nonempty WALs stop the study. Keep the legacy AFLOW run lock.',
                 'availability_rule':'Prepare only: exclude and journal a path when the same blind field '
                     'repeatedly returns HTTP 404/410/500 on Duke and also fails on aflow.org, '
                     'and the same field works on the control entry at both URLs. '
                     'Up to three Duke attempts; at least two matching-class HTTP failures must be '
                     'observed. A network error alone is not exclusion evidence. '
                     'Unresolved transport failures retry the phase without consuming the candidate. '
                     'No changes to ordering, split, quotas, matching, inference or label handling.'}
    if active.exists():
        if read(active) != amendment:
            raise ValueError('Pinned archive availability amendment changed.')
    else:
        if any((OUT/name).exists() for name in markers):
            raise ValueError('Cohorts or labels already locked; this recovery cannot change the study.')
        save(active,amendment)
        print('[REST amendment] Logged transport recovery; saved candidate order unchanged.',flush=True)
    return original,active


def prepare(expected, register_only=False):
    from jarvis_quota_selection import QuotaRegistry, MATCH
    from publication_integrity import composition_key
    from pymatgen.io.cif import CifWriter
    from v9_pure_equal_router.inputs import Canonicalizer
    from safe_router_followup.run import BASE

    done = OUT/'cohorts_blind.json'
    pages = sorted((PRIOR/'pages').glob('*.json'))
    old_journal = PRIOR/'input_checkpoints.sqlite3'
    refs = [*geometry.REFERENCES, PRIOR/'structure_audit.sqlite3']
    if not pages or not old_journal.is_file() or not refs[-1].is_file():
        raise FileNotFoundError('Previous AFLOW exposure records are required; not starting without them.')
    archives = [old_journal,*refs]
    for p in archives:
        require_standalone_archive(p)
    reference_files = [*pages, old_journal, *refs, geometry.DATA, geometry.WORKER,
                       BASE/'prepared/complete.json']
    protocol = {'source': URL, 'strategy': 'official ICSD entry archive; separate from AFLUX pagination',
                'seed': SEED, 'quota_per_role_per_composition_stratum': QUOTA,
                'strata': list(STRATA), 'max_candidate_paths': MAX_CANDIDATES,
                'stress': 'report inherited TRAIN masked-length threshold descriptively; no stress quota',
                'source_group_split': 'hash of reduced source composition before any labels',
                'prior_exclusion': 'all cached AFLUX AUIDs and paths plus prior audit identities',
                'rest_probe_excluded': {'entry': PROBE_ENTRY, 'auid': PROBE_ID},
                'targets': 'presence-only via keyword names; official values after separate locks',
                'structure_matcher': MATCH, 'model_and_policy_code_pins': expected,
                'reference_sha256': {str(p): sha(p) for p in reference_files}}
    original,path = bind_protocol(protocol)
    if register_only:
        print('[lock] AFLOW REST protocol fixed before any archive requests.', flush=True)
        return
    if done.exists():
        read_plan(expected)
        print('[REST cache] Blind cohorts already locked.', flush=True)
        return
    blocked, old_paths, n_old = prior_exposure(pages, old_journal)
    print(f'[REST prior] {n_old} previous decisions preserved; {len(old_paths)} archive paths and '
          f'{len(blocked)} previous AUIDs excluded.', flush=True)
    masked, train_groups, prior_ids = geometry.old_inputs()
    canonical = Canonicalizer()
    stress_cut = read(BASE/'prepared/complete.json')['train_text_stress_cut']
    catalog = inventory()
    candidates = [p for p in catalog['entries'] if p not in old_paths][:MAX_CANDIDATES]
    plan_context = key([sha(original), catalog['catalog_key'], key(candidates)])
    cohorts, counts, seen, excluded = {r: [] for r in QUOTA}, Counter(), set(), []
    print(f'[REST blind] Scan at most {len(candidates)} paths; stop as soon as quotas fill.', flush=True)

    def filled():
        return all(counts[r,s] == q for r,q in QUOTA.items() for s in STRATA)

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=5))
        ref_dbs = [stack.enter_context(closing(read_archive(p))) for p in refs]
        reg = stack.enter_context(closing(QuotaRegistry(OUT/'structure_audit.sqlite3')))
        db = stack.enter_context(closing(sqlite3.connect(OUT/'input_checkpoints.sqlite3')))
        db.execute('create table if not exists context (signature text primary key)')
        db.execute('create table if not exists decisions (entry text primary key, data text not null)')
        old = db.execute('select signature from context').fetchall()
        if old and old != [(plan_context,)]:
            raise ValueError('Checkpoints came from a different blind candidate plan.')
        db.execute('insert or ignore into context values (?)', (plan_context,))
        db.commit()
        loaded = set()
        for i, (entry, payload) in enumerate(db.execute('select entry,data from decisions order by rowid')):
            if i >= len(candidates) or candidates[i] != entry:
                raise ValueError('Archive decisions are not a prefix of the frozen plan.')
            seen.add(entry)
            row = json.loads(payload)
            if row.get('reason') == 'archive_record_unavailable':
                excluded.append({'entry':entry,'field':row['field'],'http':row['http']})
            if row.get('mid'):
                blocked.add(row['mid'])
            if row['accepted']:
                cohorts[row['role']].append(row)
                counts[row['role'], row['composition_stratum']] += 1
                masked.add(bytes.fromhex(row['masked_sha256']))
        print(f'[REST resume] {len(seen)} new archive decisions; {sum(counts.values())} accepted.', flush=True)

        def audit(entry):
            mid = input_entry(entry,blind_request)
            reject = {'accepted': False, 'mid': mid}
            if mid in blocked or mid in prior_ids:
                return {**reject, 'reason': 'previously_seen_auid'}
            # Key names only. No Egap/Egap_type/volume_cell request in prepare.
            available = available_fields(entry,blind_request)
            if not set(TARGET_FIELDS + GEOMETRY_FIELDS) <= available:
                return {**reject, 'reason': 'required_field_unavailable'}
            raw = input_geometry(entry, mid, pool, blind_request)
            group = composition_key(raw['compound'])
            dst = role(group)
            if all(counts[dst,s] == QUOTA[dst] for s in STRATA):
                return {**reject, 'reason': 'role_full'}
            try:
                s = geometry.structure(raw)
                cif = str(CifWriter(s))
                if group not in loaded:
                    for i, source in enumerate(ref_dbs):
                        rows = source.execute('select owner,mid,comp,desc_hash,cif_hash,cif,parsed,error '
                                              'from structures where comp=?', (group,))
                        reg.db.executemany('insert or ignore into structures values (?,?,?,?,?,?,?,?)',
                                           (('reference'+str(i)+':'+r[0],*r[1:]) for r in rows))
                    reg.db.commit()
                    loaded.add(group)
                # Only an uncommitted copy of this entry may exist after a crash.
                reg.db.execute('delete from structures where owner=? and mid=?', ('rest-study', mid))
                reg.db.commit()
                probe = SimpleNamespace(material_id=mid, formula=raw['compound'],
                                        description=mid, cif_structure=cif)
                ok, reason, witness = reg.accept(probe)
                if not ok:
                    return {**reject, 'reason': reason, 'witness': witness}
                text = geometry.describe(s)
                packet = canonical.packet(mid, text)
            except (ValueError, KeyError, subprocess.TimeoutExpired) as exc:
                return {**reject, 'reason': str(exc)}
            stratum = 'seen' if packet['composition_group'] in train_groups and packet['reduced_formula'] else 'novel'
            if counts[dst,stratum] == QUOTA[dst]:
                return {**reject, 'reason': 'composition_stratum_full'}
            token = hashlib.sha256(packet['masked_description'].encode()).digest()
            if token in masked:
                return {**reject, 'reason': 'masked_text_duplicate'}
            query = SimpleNamespace(material_id=mid, formula=raw['compound'],
                                    description=text, cif_structure=cif)
            ok, reason, witness = reg.accept(query)
            if not ok:
                return {**reject, 'reason': reason, 'witness': witness}
            reg.add_row(query, 'rest-study')
            counts[dst,stratum] += 1
            masked.add(token)
            item = {'accepted': True, 'mid': mid, 'entry': entry, 'role': dst,
                    'composition_stratum': stratum, 'source_group': group, 'packet': packet,
                    'stratum': 'stress' if len(packet['masked_description']) >= stress_cut else stratum,
                    'geometry_key': key(raw), 'volume_check': s.volume, 'masked_sha256': token.hex()}
            cohorts[dst].append(item)
            return item

        for i, entry in enumerate(candidates[len(seen):], start=len(seen)+1):
            if filled():
                break
            if i == len(seen)+1 or i % 10 == 0:
                print(f'[REST input] {i}/{len(candidates)} {entry}; accepted {sum(counts.values())}/300.',
                      flush=True)
            try:
                row = audit(entry)
            except RecordUnavailable as exc:
                receipt = {'entry':entry,'field':exc.field,'http':exc.statuses}
                excluded.append(receipt)
                row = {'accepted':False,'reason':'archive_record_unavailable',**receipt}
                print(f'[REST exclude] {entry}/{exc.field}: field unavailable on both URLs; '
                      'health controls passed. Recorded before labels.',flush=True)
            if row.get('mid'):
                blocked.add(row['mid'])
            reg.db.commit()
            db.execute('insert into decisions values (?,?)', (entry,json.dumps(row,ensure_ascii=False)))
            db.commit()
    save(OUT/'archive_availability_audit.json',{'unavailable_count':len(excluded),
         'entries':excluded,'original_order_preserved':True,'labels_requested':False})
    if not filled():
        save(OUT/'eligibility_stop.json', {'status':'quota_not_met',
             'counts':{r:{s:counts[r,s] for s in STRATA} for r in QUOTA}})
        raise ValueError('Predeclared archive quotas were not met. No substitution or target access.')
    for p in archives:
        require_standalone_archive(p)
    verify(protocol['reference_sha256'])
    save(done, {'cohorts': cohorts, 'cohorts_key': key(cohorts), 'input_protocol_sha256': sha(path),
                'catalog_key': catalog['catalog_key']})
    print('[REST lock] 300 input identities frozen; no target values requested.', flush=True)


def read_plan(expected):
    path = OUT/RECOVERY_V2
    protocol = read(path)
    plan = read(OUT/'cohorts_blind.json')
    if not (OUT/'archive_inventory.json').is_file():
        raise ValueError('Locked archive directory snapshot is missing.')
    if (protocol['model_and_policy_code_pins'] != expected or plan['input_protocol_sha256'] != sha(path)
            or protocol['original_protocol_sha256'] != sha(OUT/'input_protocol.json')
            or plan['cohorts_key'] != key(plan['cohorts'])
            or plan['catalog_key'] != inventory()['catalog_key']):
        raise ValueError('Archive study context changed.')
    roles = plan['cohorts']
    ids = [r['packet']['material_id'] for batch in roles.values() for r in batch]
    groups = [{x['source_group'] for x in roles[n]} for n in QUOTA]
    if (set(roles) != set(QUOTA) or len(set(ids)) != len(ids)
            or any(a & b for i,a in enumerate(groups) for b in groups[:i])
            or any(role(r['source_group']) != n for n in QUOTA for r in roles[n])
            or any(sum(x['composition_stratum'] == s for x in roles[n]) != QUOTA[n] for n in QUOTA for s in STRATA)
            or any(len(roles[n]) != 2*QUOTA[n] for n in QUOTA)):
        raise ValueError('Archive cohort membership violates quota or disjointness.')
    return plan


def fetch_labels(role_name, rows, access_pin):
    marker = OUT/('final_labels_opened.json' if role_name == 'final' else 'development_labels_opened.json')
    if role_name not in QUOTA or sha(marker) != access_pin:
        raise ValueError('Official target access requires the appropriate frozen prediction marker.')
    with ThreadPoolExecutor(max_workers=5) as pool:
        return fetch_locked_labels(role_name, rows, access_pin, pool)


def fetch_locked_labels(role_name, rows, access_pin, pool):
    result = {}
    for i,row in enumerate(rows, 1):
        mid, entry = row['packet']['material_id'], row['entry']
        path = OUT/'sealed_targets'/role_name/(mid.split(':',1)[1]+'.json')
        sig = key([access_pin, entry, mid, row['geometry_key']])
        if path.exists():
            record = read(path)
            if record['context'] != sig or record['target_key'] != key(record['targets']):
                raise ValueError('Archive target checkpoint context changed.')
            result[mid] = record['targets']
            continue
        if input_entry(entry) != mid or key(input_geometry(entry, mid, pool)) != row['geometry_key']:
            raise ValueError('Archive AUID or geometry changed after the input lock: '+entry)
        bits = tuple(entry.split('/'))
        gap = float(request(bits, 'Egap'))
        vol = float(request(bits, 'volume_cell'))
        typ = request(bits, 'Egap_type')
        if (not math.isfinite(gap) or gap < 0 or not math.isfinite(vol) or vol <= 0
                or not isinstance(typ, str)
                or not math.isclose(vol, row['volume_check'], rel_tol=.002, abs_tol=.02)):
            raise ValueError('Official archive targets or cell volume are inconsistent: '+entry)
        typ = typ.strip().lower().replace('_','-')
        direct = {'insulator-direct':1,'insulator-indirect':0}.get(typ) if gap > 0 else None
        result[mid] = {'volume':vol,'band_gap':gap,'is_gap_direct':direct,'source_gap_type':typ}
        save(path, {'context':sig, 'target_key':key(result[mid]), 'targets':result[mid]})
        if i == 1 or i % 10 == 0:
            print(f'[REST labels] {role_name}: {i}/{len(rows)}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('check','register','prepare','dev-predict','dev-freeze',
                                         'final-predict','final-score'))
    args = parser.parse_args()
    if args.phase == 'check':
        lattices = entries(())
        available = available_fields(PROBE_ENTRY)
        if not set(TARGET_FIELDS + GEOMETRY_FIELDS) <= available:
            raise ValueError('Probe did not advertise the required archive fields.')
        print(f'[REST OK] {len(lattices)} catalog branches; blind geometry and target field names available.', flush=True)
        return
    from unittest.mock import patch
    from safe_router_followup import aflow_inference as inference, aflow_study_run as study

    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(PRIOR/'study.lock'),timeout=0), ExitStack() as stack:
        for module in (geometry, inference, study):
            stack.enter_context(patch.object(module, 'OUT', OUT))
        stack.enter_context(patch.object(study, 'prepare', prepare))
        stack.enter_context(patch.object(study, 'read_plan', read_plan))
        stack.enter_context(patch.object(study, 'fetch_labels', fetch_labels))
        legacy_pins = inference.pins
        sources = (Path(__file__).resolve(), ROOT/'run_aflow_rest_safe_router.ps1')
        stack.enter_context(patch.object(study, 'pins', lambda:
                                        {**legacy_pins(), **{str(p):sha(p) for p in sources}}))
        sys.argv = [sys.argv[0], args.phase]
        study.main()


if __name__ == '__main__':
    try:
        main()
    except ArchiveUnavailable as exc:
        print('[REST transport paused]',exc,flush=True,file=sys.stderr)
        raise SystemExit(75)
