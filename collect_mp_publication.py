"""Acquire real MP inputs, checkpoint every response, and seal labels separately.

No model is run here. Sampling is fixed using IDs before target fields are
downloaded. The publication audit, not this collector, certifies eligibility.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time

import pandas as pd
import requests
from filelock import FileLock
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
API = 'https://api.materialsproject.org'
DEFAULT = ROOT / 'data/materials_project_publication'
OLD = ROOT / 'data/textedge_real/leakage_clean/test.csv'
INPUTS = ['material_id', 'formula', 'description', 'cif_structure']
TARGETS = ['material_id', 'volume', 'band_gap', 'is_gap_direct']
VERSION = 'mp-publication-acquisition-v1'
LEGACY_COLLECTOR_SHA256 = 'da507a91879bfa17118a8ff8622d9c469bcbd02c462a7118a0b5abc719729274'
ALPHA_ONLY_COLLECTOR_SHA256 = 'ca8997ea34a0a0ca2f9e1384bb9c9d9039b390c3b5da2c0618acfaeb50df2ba4'
MVC_REPAIRED_COLLECTOR_SHA256 = 'e84ee586d7746daaeb12fa9dc01e062644e545a5bb353cdb69398092466ffac7'
MP_ID_RULE = {
    'version': 'mp-alpha-identity-v1',
    'legacy_cutoff': 3347529,
    'alpha_padding': 8,
    'alphabet': 'abcdefghijklmnopqrstuvwxyz',
    'source': 'https://github.com/materialsproject/emmet/blob/main/emmet-core/emmet/core/mpid.py',
    'meaning': 'Equivalent numeric/zero-padded base-26 IDs share one identity; new IDs retain official alpha form.',
}
REFERENCE_ID_RULE = {
    'version': 'historical-reference-namespaces-v1',
    'mp': 'Canonical numeric/AlphaID identity under material_id_rule.',
    'mvc': 'Preserve the legacy mvc- namespace and numeric identity; never replace mvc- with mp-.',
    'renamed_materials': 'No cross-namespace mapping is inferred; the full historical structure audit remains mandatory.',
    'source': 'https://docs.materialsproject.org/frequently-asked-questions',
}
ROBOCRYS_DOCUMENT_RULE = {
    'version': 'source-document-resolution-v1',
    'identical_description': 'Keep one actual API row; newest valid source timestamp, then stable row hash.',
    'different_descriptions': 'Use the unique newest source description only when all timestamps are valid.',
    'ambiguous_newest_or_missing_timestamps': 'Quarantine the material as an input ambiguity; preserve every raw row.',
    'unexpected_id': 'Stop; never attach another material to the requested ID.',
    'summary_duplicates': 'Stop; no label averaging or target-based record selection.',
    'uses_targets_or_model_scores': False,
}


def canonical_mp_id(value):
    """Match MP's documented AlphaID identity; a=0, b=1, ..., z=25.

    Emmet AlphaID.string keeps integers through _cut_point=3347529 and
    returns alphabetic identifiers above it. A new alpha ID is not an error.
    No new material identity is created by changing its display format.
    """
    if not isinstance(value, str) or re.fullmatch(r'mp-(?:[0-9]+|[a-z]+)', value) is None:
        raise RuntimeError('Invalid MP material identifier in API/reference inputs: ' + repr(value)[:100])
    body = value[3:]
    if body.isascii() and body.isdigit():
        number = int(body)
    else:
        number = 0
        for char in body:
            number = number * 26 + ord(char) - ord('a')
    if number <= MP_ID_RULE['legacy_cutoff']:
        return f'mp-{number}'
    letters = []
    while number:
        number, remainder = divmod(number, 26)
        letters.append(chr(ord('a') + remainder))
    return 'mp-' + ''.join(reversed(letters)).rjust(MP_ID_RULE['alpha_padding'], 'a')


def canonical_reference_id(value):
    """Historical TextEdge includes old MVC IDs alongside current MP IDs.

    MVC and MP numeric suffixes are different namespaces, not an alias rule.
    Retain all historical records so publication's structure audit can reject
    a renamed material even when equality of its literal IDs is unavailable.
    """
    if isinstance(value, str) and re.fullmatch(r'mvc-[0-9]+', value):
        return 'mvc-' + str(int(value[4:]))
    return canonical_mp_id(value)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(encoded(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def frozen(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError('Acquisition protocol/source changed. Preserve this snapshot and use a new --output directory.')
    else:
        save(path, value)


def migrate_robocrys_parser(output, previous, config):
    """Repair response cardinality without modifying the already frozen ID plan."""
    expected = {**previous, 'collector_sha256': config['collector_sha256'],
                'robocrys_document_rule': ROBOCRYS_DOCUMENT_RULE}
    if expected != config:
        raise RuntimeError('Only the documented Robocrys parser repair is allowed; source/sampling parameters changed.')
    for name in ('source_manifest.json', 'candidates.csv', 'labels.csv'):
        if (output / name).exists():
            raise RuntimeError('Cannot change acquisition parsing after export. Preserve the completed snapshot.')
    plan_path = output / 'new_id_plan.json'
    if not plan_path.exists():
        raise RuntimeError('The original frozen candidate ID plan is required for this repair.')
    plan = read(plan_path)
    ids = plan['material_ids']
    if (plan['seed'] != previous['seed'] or plan['fixed_max_new'] != previous['max_new'] or
            plan.get('uses_target_values') is not False or len(set(ids)) != len(ids)):
        raise RuntimeError('Frozen ID plan does not match the acquisition protocol.')
    database = output / 'acquisition.sqlite3'
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as db:
        processed = db.execute('select count(*) from materials').fetchone()[0]
        queries = [json.loads(row[0]) for row in db.execute('select request from responses')]
    if processed:
        raise RuntimeError('This known repair is limited to a snapshot with zero processed materials.')
    planned = set(ids)
    for query in queries:
        route, params = query.get('route'), query.get('params', {})
        inventory_only = route == '/materials/summary/' and params.get('_fields') == 'material_id' and not params.get('material_ids')
        real_robocrys = (route == '/materials/robocrys/' and
            params.get('_fields') == 'material_id,description,last_updated,robocrys_version' and
            bool(params.get('material_ids')) and set(params['material_ids'].split(',')).issubset(planned))
        if not (inventory_only or real_robocrys):
            raise RuntimeError('Parser repair requires an input-only snapshot; unexpected/target download found.')
    source_backup = output / ('collector_original.' + MVC_REPAIRED_COLLECTOR_SHA256 + '.py')
    if not source_backup.is_file() or sha(source_backup) != MVC_REPAIRED_COLLECTOR_SHA256:
        raise RuntimeError('Original source backup is required to record the parser repair.')
    config_path = output / 'acquisition_config.json'
    original_bytes = config_path.read_bytes()
    original_digest = hashlib.sha256(original_bytes).hexdigest()
    backup = output / ('acquisition_config.original.' + original_digest + '.json')
    if backup.exists():
        if backup.read_bytes() != original_bytes:
            raise RuntimeError('Original configuration backup changed.')
    else:
        temporary = backup.with_name(backup.name + '.tmp')
        temporary.write_bytes(original_bytes)
        temporary.replace(backup)
    migration = {'reason': 'Resolve multiple actual Robocrys source documents without changing candidate identities.',
        'from_collector_sha256': MVC_REPAIRED_COLLECTOR_SHA256, 'to_collector_sha256': config['collector_sha256'],
        'original_config_sha256': original_digest, 'source_backup': str(source_backup),
        'preserved_id_plan_sha256': sha(plan_path), 'preserved_id_count': len(ids),
        'preserved_response_count': len(queries), 'processed_materials': processed,
        'sampling_source_seed_unchanged': True, 'targets_previously_downloaded': False,
        'robocrys_document_rule': ROBOCRYS_DOCUMENT_RULE}
    frozen(output / ('acquisition_code_migration.' + MVC_REPAIRED_COLLECTOR_SHA256 + '.json'), migration)
    save(config_path, config)
    print(f'[repair] Robocrys response parser updated; frozen {len(ids)}-ID plan and all {len(queries)} responses preserved.', flush=True)


def freeze_acquisition_config(output, config):
    """Admit only recorded ID/response repairs before target acquisition.

    ID-rule changes require pre-sampling state. The known Robocrys cardinality
    repair preserves the existing ID plan and requires zero processed materials.
    Other code changes stop resume; raw responses and source release stay fixed.
    """
    path = output / 'acquisition_config.json'
    if not path.exists() or read(path) == config:
        frozen(path, config)
        return
    previous = read(path)
    previous_source_sha = previous.get('collector_sha256')
    if previous_source_sha == MVC_REPAIRED_COLLECTOR_SHA256:
        migrate_robocrys_parser(output, previous, config)
        return
    known_filters = {
        LEGACY_COLLECTOR_SHA256: 'non-deprecated summary; new legacy ID; actual Robocrys >=80 chars; valid structure/formula',
        ALPHA_ONLY_COLLECTOR_SHA256: 'non-deprecated summary; new canonical MP ID; actual Robocrys >=80 chars; valid structure/formula',
    }
    expected = {**previous, 'collector_sha256': config['collector_sha256'],
                'input_filters': config['input_filters'], 'material_id_rule': MP_ID_RULE,
                'historical_reference_id_rule': REFERENCE_ID_RULE,
                'robocrys_document_rule': ROBOCRYS_DOCUMENT_RULE}
    if (previous_source_sha not in known_filters or
            previous.get('input_filters') != known_filters[previous_source_sha] or
            (previous_source_sha == ALPHA_ONLY_COLLECTOR_SHA256 and previous.get('material_id_rule') != MP_ID_RULE) or
            expected != config):
        frozen(path, config)  # Unrecognized parameter/source/code change: stop.
    for name in ('new_id_plan.json', 'source_manifest.json', 'candidates.csv', 'labels.csv'):
        if (output / name).exists():
            raise RuntimeError('Cannot migrate ID rules after candidate sampling/export. Preserve the existing snapshot.')
    database = output / 'acquisition.sqlite3'
    if not database.exists():
        raise RuntimeError('Known ID repair requires the original inventory cache.')
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as db:
        processed = db.execute('select count(*) from materials').fetchone()[0]
        requests_seen = [json.loads(row[0]) for row in db.execute('select request from responses')]
    if processed or any(query.get('route') != '/materials/summary/' or
                        query.get('params', {}).get('_fields') != 'material_id' or
                        query.get('params', {}).get('material_ids') for query in requests_seen):
        raise RuntimeError('Known ID repair is limited to an input-only inventory with zero material/target downloads.')
    source_backup = output / ('collector_original.' + previous_source_sha + '.py')
    if not source_backup.is_file() or sha(source_backup) != previous_source_sha:
        raise RuntimeError('Original collector source backup is required to record the ID repair.')
    original_bytes = path.read_bytes()
    original_digest = hashlib.sha256(original_bytes).hexdigest()
    backup = output / ('acquisition_config.original.' + original_digest + '.json')
    if backup.exists():
        if backup.read_bytes() != original_bytes:
            raise RuntimeError('Original acquisition configuration backup changed.')
    else:
        temporary = backup.with_name(backup.name + '.tmp')
        temporary.write_bytes(original_bytes)
        temporary.replace(backup)
    migration = {'reason': 'Support MP AlphaIDs and preserve historical MVC namespaces before candidate sampling.',
        'from_collector_sha256': previous_source_sha, 'to_collector_sha256': config['collector_sha256'],
        'original_config_sha256': original_digest, 'original_source_backup': str(source_backup),
        'inventory_pages_preserved': len(requests_seen), 'processed_materials': processed,
        'candidate_plan_previously_frozen': False, 'material_id_rule': MP_ID_RULE,
        'historical_reference_id_rule': REFERENCE_ID_RULE,
        'parameters_and_source_checksums_unchanged': True,
        'completed_publication_policy_or_cohort_changed': False}
    migration_name = ('acquisition_code_migration.json' if previous_source_sha == LEGACY_COLLECTOR_SHA256
                      else 'acquisition_code_migration.' + previous_source_sha + '.json')
    frozen(output / migration_name, migration)
    save(path, config)
    print(f"[repair] Official MP ID support recorded; {len(requests_seen)} cached inventory pages preserved.", flush=True)


class MPClient:
    def __init__(self, db, release, key, output):
        self.db, self.release = db, release
        self.output = output
        self.session = requests.Session()
        self.session.headers.update({'X-API-KEY': key, 'User-Agent': VERSION})
        self.last_version_check = 0.0
        self.cache_hits = 0
        self.downloaded_pages = 0

    def online(self, route, params=None):
        # Headers/authentication are never persisted or included in messages.
        for attempt in range(6):
            try:
                response = self.session.get(API + route, params=params, timeout=(20, 180))
            except requests.RequestException as exc:
                if attempt == 5:
                    raise RuntimeError('MP network request failed; completed responses are preserved.') from exc
                time.sleep(min(2 ** attempt, 30))
                continue
            if response.status_code in (429, 500, 502, 503, 504):
                if attempt == 5:
                    raise RuntimeError('MP API remained unavailable/rate limited; resume with the same command.')
                try:
                    delay = float(response.headers.get('Retry-After', 2 ** attempt))
                except ValueError:
                    delay = 2 ** attempt
                print(f'[retry] HTTP {response.status_code}; cached work is safe.', flush=True)
                time.sleep(min(max(delay, 1), 60))
                continue
            if response.status_code in (401, 403):
                raise RuntimeError('MP authentication/access denied. Check your own account key and access terms locally.')
            if response.status_code != 200:
                raise RuntimeError(f'MP {route} returned HTTP {response.status_code}; no replacement data will be invented.')
            try:
                return response.json()
            except ValueError as exc:
                raise RuntimeError('MP returned invalid JSON; resume later. No damaged response was committed.') from exc
        raise RuntimeError('MP request could not complete')

    def check_release(self, force=False):
        if not force and time.monotonic() - self.last_version_check < 60:
            return
        heartbeat = self.online('/heartbeat')
        current = heartbeat.get('db_version')
        if not current:
            raise RuntimeError('MP heartbeat omitted db_version; source release cannot be certified.')
        if self.release is not None and current != self.release:
            raise RuntimeError('MP release changed during/resuming acquisition. Keep this cache; do not mix database releases.')
        self.release = current
        self.last_version_check = time.monotonic()
        return heartbeat

    def get(self, route, params):
        query = {'release': self.release, 'route': route, 'params': params}
        key = hashlib.sha256(encoded(query).encode()).hexdigest()
        cached = self.db.execute('select payload,sha256 from responses where key=?', (key,)).fetchone()
        if cached:
            if hashlib.sha256(cached[0].encode()).hexdigest() != cached[1]:
                raise RuntimeError('An acquisition cache checksum is invalid; original entry was preserved.')
            self.cache_hits += 1
            return json.loads(cached[0])
        self.check_release()
        result = self.online(route, params)
        if not isinstance(result, dict) or not isinstance(result.get('data'), list):
            raise RuntimeError('Unexpected MP response schema; no incomplete page was committed.')
        meta_release = result.get('meta', {}).get('db_version')
        if meta_release and str(meta_release) != str(self.release):
            raise RuntimeError('Response release differs from the pinned MP heartbeat.')
        payload = encoded(result)
        self.db.execute('insert into responses values (?,?,?,?,?)',
                        (key, encoded(query), payload, hashlib.sha256(payload.encode()).hexdigest(),
                         datetime.now(timezone.utc).isoformat()))
        self.db.commit()
        self.downloaded_pages += 1
        return result


def historical_sources():
    paths = sorted((ROOT / 'data/textedge_real').glob('*/*.csv'))
    paths = [p for p in paths if p.stem in ('train', 'validation', 'test')]
    if not paths or OLD not in paths:
        raise RuntimeError('Existing TextEdge reference inputs could not be located.')
    return paths


def historical_identities(paths, output, config):
    """Preflight EVERY reference ID locally before any network request.

    Cache uses input file checksums, not target values; API inventory pages are
    independent of this audit. Duplicate source copies need only one ID read.
    """
    audit_path = output / 'historical_identity_audit.json'
    signature = {'historical_sources': config['historical_sources'],
                 'material_id_rule': MP_ID_RULE, 'historical_reference_id_rule': REFERENCE_ID_RULE}
    if audit_path.exists():
        audit = read(audit_path)
        if audit['signature'] != signature:
            raise RuntimeError('Historical reference identity audit source/rules changed.')
        print('[cache] Historical identity audit restored; MVC references retained.', flush=True)
        return set(audit['canonical_ids'])
    ids, checked_sources, seen_source_hashes = set(), {}, set()
    for path in paths:
        digest = config['historical_sources'][str(path)]
        if digest in seen_source_hashes:
            continue
        seen_source_hashes.add(digest)
        values = pd.read_csv(path, usecols=['material_id'], dtype=str, keep_default_na=False).material_id
        counts = {}
        for value in values:
            mid = canonical_reference_id(value)
            ids.add(mid)
            prefix = mid.partition('-')[0]
            counts[prefix] = counts.get(prefix, 0) + 1
        checked_sources[str(path)] = {'rows': len(values), 'namespace_counts': counts}
    legacy_ids = sorted(mid for mid in ids if mid.startswith('mvc-'))
    save(audit_path, {'signature': signature, 'checked_sources': checked_sources,
        'canonical_ids': sorted(ids), 'legacy_mvc_ids': legacy_ids,
        'historical_rows_dropped': 0, 'mvc_to_mp_prefix_substitution': False,
        'uses_target_values': False, 'structure_audit_still_required': True})
    print(f'[references] {len(ids)} historical identities checked, including {len(legacy_ids)} MVC IDs; none dropped.', flush=True)
    return ids


def inventory(client, page_size, output):
    route = '/materials/summary/'
    ids = set()
    total = None
    offset = 0
    cached_at_start, downloaded_at_start = client.cache_hits, client.downloaded_pages
    numeric_count = alpha_count = 0
    format_changes = []
    with tqdm(desc='[1/3] MP input-only inventory', unit='material') as progress:
        while total is None or offset < total:
            result = client.get(route, {'_fields': 'material_id', '_all_fields': 'false',
                '_skip': offset, '_limit': page_size, '_sort_fields': 'material_id',
                'deprecated': 'false', 'id_format': 'legacy'})
            reported = result.get('meta', {}).get('total_doc')
            if not isinstance(reported, int) or reported < 0:
                raise RuntimeError('MP inventory lacks a reliable total_doc pagination count.')
            if total is not None and reported != total:
                raise RuntimeError('MP inventory size changed within the pinned release; no mixed inventory was exported.')
            total = reported
            progress.total = total
            rows = result['data']
            if not rows and offset < total:
                raise RuntimeError('MP inventory pagination ended before total_doc.')
            for row in rows:
                api_mid = row.get('material_id')
                mid = canonical_mp_id(api_mid)
                if api_mid[3:].isdigit():
                    numeric_count += 1
                else:
                    alpha_count += 1
                if mid != api_mid:
                    format_changes.append({'api_material_id': api_mid, 'canonical_material_id': mid})
                if mid in ids:
                    raise RuntimeError('Duplicate ID across inventory pages; pagination is not stable.')
                ids.add(mid)
            offset += len(rows)
            progress.update(len(rows))
    if len(ids) != total:
        raise RuntimeError('MP inventory count mismatch')
    save(output / 'inventory_identity_audit.json', {'raw_rows': total, 'unique_canonical_ids': len(ids),
        'numeric_api_ids': numeric_count, 'alpha_api_ids': alpha_count,
        'canonical_format_changes': format_changes, 'material_id_rule': MP_ID_RULE,
        'uses_target_values': False})
    print(f'[cache] Inventory: {client.cache_hits - cached_at_start} cached pages, '
          f'{client.downloaded_pages - downloaded_at_start} downloaded pages; '
          f'{numeric_count} numeric + {alpha_count} alpha IDs.', flush=True)
    return ids


def _source_time(row):
    value = row.get('last_updated')
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except ValueError:
        return None


def _row_digest(row):
    return hashlib.sha256(encoded(row).encode()).hexdigest()


def resolve_robocrys_rows(mid, rows):
    """Select an actual description by source metadata; never synthesize text."""
    entry = {'material_id': mid, 'source_rows': len(rows),
        'source_documents': [{'row_sha256': _row_digest(row), 'api_material_id': row['material_id'],
            'last_updated': row.get('last_updated'), 'robocrys_version': row.get('robocrys_version'),
            'description_sha256': hashlib.sha256(encoded(row.get('description')).encode()).hexdigest()}
            for row in rows]}
    descriptions = {encoded(row.get('description')) for row in rows}
    stamps = [_source_time(row) for row in rows]
    entry['distinct_descriptions'] = len(descriptions)
    if len(rows) == 1:
        candidates, resolution = rows, 'single_source_document'
    elif len(descriptions) == 1:
        candidates, resolution = rows, 'identical_description_deduplicated'
    elif any(stamp is None for stamp in stamps):
        candidates, resolution = [], 'ambiguous_description_missing_timestamp'
    else:
        newest = max(stamps)
        candidates = [row for row, stamp in zip(rows, stamps) if stamp == newest]
        if len({encoded(row.get('description')) for row in candidates}) != 1:
            candidates, resolution = [], 'ambiguous_conflicting_newest_descriptions'
        else:
            resolution = 'unique_newest_source_description'
    entry['resolution'] = resolution
    if not candidates:
        entry['selected_row_sha256'] = None
        return {'material_id': mid, 'input_status': resolution}, entry
    # A hash only breaks ties among identical descriptions. It never chooses
    # between conflicting scientific text at the same latest source timestamp.
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    selected = max(candidates, key=lambda row: (_source_time(row) or oldest, _row_digest(row)))
    entry['selected_row_sha256'] = _row_digest(selected)
    return {**selected, 'material_id': mid, 'api_material_id': selected['material_id'],
            'document_resolution': entry}, entry


def batch_docs(client, route, mids, fields):
    if not mids:
        return {}
    response = client.get(route, {'material_ids': ','.join(mids), '_fields': ','.join(fields),
        '_all_fields': 'false', '_limit': 1000, 'id_format': 'legacy'})
    total = response.get('meta', {}).get('total_doc')
    if total != len(response['data']):
        raise RuntimeError('Filtered MP batch was truncated; refusing to silently lose records.')
    groups = {}
    for row in response['data']:
        mid = canonical_mp_id(row.get('material_id'))
        if mid not in mids:
            raise RuntimeError(f'Filtered {route} returned unrequested ID {mid}; source records were preserved.')
        groups.setdefault(mid, []).append(row)
    result, audit = {}, []
    for mid, rows in groups.items():
        if route == '/materials/robocrys/':
            result[mid], entry = resolve_robocrys_rows(mid, rows)
            audit.append(entry)
        else:
            if len(rows) != 1:
                raise RuntimeError(f'Filtered summary returned {len(rows)} documents for {mid}; no target record was chosen or averaged.')
            result[mid] = {**rows[0], 'material_id': mid, 'api_material_id': rows[0]['material_id']}
    if route == '/materials/robocrys/':
        request = {'release': client.release, 'route': route, 'params': {'material_ids': ','.join(mids),
            '_fields': ','.join(fields), '_all_fields': 'false', '_limit': 1000, 'id_format': 'legacy'}}
        key = hashlib.sha256(encoded(request).encode()).hexdigest()
        directory = client.output / 'robocrys_batch_audit'
        directory.mkdir(parents=True, exist_ok=True)
        report = {'response_cache_key': key, 'raw_response_sha256': _row_digest(response),
            'requested_ids': mids, 'raw_document_count': len(response['data']), 'returned_unique_ids': len(groups),
            'missing_ids': sorted(set(mids) - set(groups)), 'document_rule': ROBOCRYS_DOCUMENT_RULE,
            'materials': audit, 'uses_targets_or_model_scores': False}
        frozen(directory / (key + '.json'), report)
        duplicate_count = sum(len(rows) - 1 for rows in groups.values())
        ambiguous_count = sum(entry['selected_row_sha256'] is None for entry in audit)
        if duplicate_count:
            tqdm.write(f'[source] Robocrys: {duplicate_count} extra source rows; {ambiguous_count} ambiguous materials quarantined.')
    return result


def collect_rows(client, mids, batch_size, minimum_description_chars):
    db = client.db
    done = {r[0] for r in db.execute('select material_id from materials')}
    if not done.issubset(set(mids)):
        raise RuntimeError('Processed material IDs do not match the frozen acquisition plan.')
    print(f'[cache] Finished candidate records: {len(done)}/{len(mids)}', flush=True)
    with tqdm(total=len(mids), initial=len(done), desc='[2/3] Real MP/Robocrys records', unit='material') as progress:
        # Keep original batch boundaries on resume so partially committed
        # batches reuse the exact cached HTTP requests rather than shifting IDs.
        for offset in range(0, len(mids), batch_size):
            chunk = mids[offset:offset + batch_size]
            remaining = [mid for mid in chunk if mid not in done]
            if not remaining:
                continue
            descriptions = batch_docs(client, '/materials/robocrys/', chunk,
                                       ['material_id', 'description', 'last_updated', 'robocrys_version'])
            usable = [mid for mid in chunk if isinstance(descriptions.get(mid, {}).get('description'), str)
                      and len(descriptions[mid]['description'].strip()) >= minimum_description_chars]
            summaries = batch_docs(client, '/materials/summary/', usable,
                ['material_id', 'formula_pretty', 'structure', 'volume', 'band_gap',
                 'is_gap_direct', 'last_updated', 'origins'])
            for mid in remaining:
                inputs = labels = provenance = None
                status = descriptions.get(mid, {}).get('input_status', 'missing_or_short_real_robocrys')
                if mid in usable:
                    summary = summaries.get(mid)
                    status = 'missing_summary'
                    if summary is not None:
                        try:
                            structure = Structure.from_dict(summary['structure'])
                            cif = str(CifWriter(structure, symprec=None))
                            formula = summary['formula_pretty']
                            if not isinstance(formula, str) or not formula.strip() or not len(structure):
                                raise ValueError('Empty scientific inputs')
                        except (ValueError, TypeError, KeyError) as exc:
                            status = 'invalid_structure_input:' + type(exc).__name__
                        else:
                            inputs = dict(zip(INPUTS, (mid, formula, descriptions[mid]['description'].strip(), cif)))
                            # Copy labels without computing errors or using values for selection.
                            # Missing labels remain missing. The scorer uses a common label mask.
                            labels = {key: summary.get(key) for key in TARGETS}
                            labels['material_id'] = mid
                            if isinstance(labels['is_gap_direct'], bool):
                                labels['is_gap_direct'] = int(labels['is_gap_direct'])
                            provenance = {'material_id': mid, 'source': 'Materials Project',
                                'summary_api_material_id': summary['api_material_id'],
                                'robocrys_api_material_id': descriptions[mid]['api_material_id'],
                                'material_id_rule': MP_ID_RULE['version'],
                                'release': client.release, 'summary_last_updated': summary.get('last_updated'),
                                'robocrys_last_updated': descriptions[mid].get('last_updated'),
                                'robocrys_version': descriptions[mid].get('robocrys_version'),
                                'robocrys_document_resolution': descriptions[mid]['document_resolution'],
                                'origins': summary.get('origins'), 'structure_transform': 'CifWriter(symprec=None)',
                                'description_source': '/materials/robocrys/; unaltered except surrounding whitespace'}
                            status = 'ready'
                db.execute('insert into materials values (?,?,?,?,?)',
                    (mid, status, encoded(inputs), encoded(labels), encoded(provenance)))
                db.commit()  # Each accepted/rejected record survives interruption.
                done.add(mid)
                progress.update(1)


def export(db, output, release, plan, config):
    print('[3/3] Exporting blind inputs, separate sealed labels, and row provenance.', flush=True)
    # The old test inventory contributes unused standard candidates. The existing
    # publication exposure/structure audit still excludes every previously used row.
    # No old labels are examined for acquisition or cohort selection.
    inputs = pd.read_csv(OLD, usecols=INPUTS, keep_default_na=False)[INPUTS]
    labels = pd.read_csv(OLD, usecols=TARGETS, keep_default_na=False)[TARGETS]
    new_inputs, new_labels, provenance = [], [], []
    for mid, raw_input, raw_labels, raw_provenance in db.execute(
            "select material_id,inputs,labels,provenance from materials where status='ready' order by material_id"):
        new_inputs.append(json.loads(raw_input))
        new_labels.append(json.loads(raw_labels))
        provenance.append(json.loads(raw_provenance))
    existing = set(inputs.material_id)
    if {canonical_reference_id(mid) for mid in existing}.intersection(r['material_id'] for r in new_inputs):
        raise RuntimeError('Old/new ID collision; no duplicate inventory exported.')
    inputs = pd.concat([inputs, pd.DataFrame(new_inputs, columns=INPUTS)], ignore_index=True)
    labels = pd.concat([labels, pd.DataFrame(new_labels, columns=TARGETS)], ignore_index=True)
    if inputs.material_id.duplicated().any() or labels.material_id.duplicated().any():
        raise RuntimeError('Duplicate acquisition IDs')
    for name, frame in (('candidates.csv', inputs), ('labels.csv', labels)):
        temporary = output / (name + '.tmp')
        frame.to_csv(temporary, index=False, encoding='utf-8', lineterminator='\n')
        temporary.replace(output / name)
    row_provenance = output / 'row_provenance.jsonl'
    temporary = row_provenance.with_name(row_provenance.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        for mid in sorted(existing):
            stream.write(encoded({'material_id': mid, 'source': 'existing real TextEdge clean test inventory',
                'source_path': str(OLD), 'source_sha256': config['historical_sources'][str(OLD)]}) + '\n')
        for record in provenance:
            stream.write(encoded(record) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(row_provenance)
    counts = dict(db.execute('select status,count(*) from materials group by status'))
    report = {'status': 'acquisition_complete_not_yet_eligibility_certified', 'mp_release': release,
        'input_only_id_plan_size': len(plan), 'new_mp_rows_with_real_inputs': len(new_inputs),
        'old_inventory_rows_before_exposure_exclusion': len(existing), 'combined_candidates': len(inputs),
        'input_quality_status_counts': counts, 'selection_uses_test_targets_or_errors': False,
        'next_step': 'publication_benchmark.py prepare performs unchanged exposure and structure checks',
        'required_cohort_sizes_guaranteed': False}
    save(output / 'acquisition_report.json', report)
    manifest = {'source_release': {'Materials_Project': release,
            'existing_TextEdge_inventory_sha256': config['historical_sources'][str(OLD)]},
        'source_url': API, 'candidate_sha256': sha(output / 'candidates.csv'),
        'labels_sha256': sha(output / 'labels.csv'), 'volume_units': 'angstrom^3',
        'volume_definition': 'input_unit_cell', 'band_gap_units': 'eV', 'positive_class': 'direct',
        'acquisition_version': VERSION, 'acquisition_config': config,
        'row_provenance_path': str(row_provenance), 'row_provenance_sha256': sha(row_provenance),
        'acquisition_report_sha256': sha(output / 'acquisition_report.json'),
        'label_policy': 'source labels copied separately, including missing values; never used to choose inputs',
        'limitations': ['Mixed TextEdge/current MP source; per-row provenance must be reported.',
            'MP versions and DFT provenance can differ from the old paper; not an exact historical replication.',
            'A new MP ID alone does not establish structural independence; publication prepare must pass.',
            'Robocrys describes a computed structure; this is not a formula-only prospective task.']}
    # This manifest is the final commit marker. Completed snapshots need no API key.
    save(output / 'source_manifest.json', manifest)
    print('[complete] ' + str(output / 'acquisition_report.json'), flush=True)
    print(f'[inputs] {len(new_inputs)} new MP + {len(existing)} old inventory rows; eligibility is still unverified.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--max-new', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    output = args.output.resolve()
    if ROOT not in output.parents or ROOT / 'data' not in output.parents:
        raise RuntimeError('Acquisition output must be a dedicated subdirectory of project/data.')
    if args.max_new < 2000 or not 1 <= args.batch_size <= 100:
        raise RuntimeError('Use max-new >= 2000 and batch-size between 1 and 100.')
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / '.acquisition.lock'), timeout=1):
        commit = output / 'source_manifest.json'
        if commit.exists():
            manifest = read(commit)
            previous = manifest['acquisition_config']
            if any(previous[key] != value for key, value in
                   (('max_new', args.max_new), ('seed', args.seed), ('batch_size', args.batch_size))):
                raise RuntimeError('This completed snapshot has a different acquisition protocol; it cannot be silently resampled.')
            for name, key in (('candidates.csv', 'candidate_sha256'), ('labels.csv', 'labels_sha256'),
                              ('row_provenance.jsonl', 'row_provenance_sha256'),
                              ('acquisition_report.json', 'acquisition_report_sha256')):
                if not (output / name).is_file() or sha(output / name) != manifest[key]:
                    raise RuntimeError('Committed acquisition snapshot changed: ' + name)
            print('[cache] Complete acquisition snapshot verified; no downloads repeated.', flush=True)
            return
        paths = historical_sources()
        config = {'version': VERSION, 'max_new': args.max_new, 'seed': args.seed, 'batch_size': args.batch_size,
            'inventory_page_size': 1000, 'minimum_description_chars': 80,
            'historical_sources': {str(p): sha(p) for p in paths},
            'candidate_order': 'sha256(seed, material_id); fixed before target download',
            'collector_sha256': sha(__file__),
            'input_filters': 'non-deprecated summary; new canonical MP ID; actual Robocrys >=80 chars; valid structure/formula',
            'material_id_rule': MP_ID_RULE,
            'historical_reference_id_rule': REFERENCE_ID_RULE,
            'robocrys_document_rule': ROBOCRYS_DOCUMENT_RULE,
            'targets_never_filter_candidates': True}
        freeze_acquisition_config(output, config)
        historical = historical_identities(paths, output, config)
        key = os.environ.get('MP_API_KEY', '').strip()
        if not key:
            raise RuntimeError('MP_API_KEY is required locally; do not send your API key in chat.')
        db = sqlite3.connect(output / 'acquisition.sqlite3', timeout=60)
        try:
            db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
                CREATE TABLE IF NOT EXISTS responses(key TEXT PRIMARY KEY,request TEXT,payload TEXT,sha256 TEXT,created TEXT);
                CREATE TABLE IF NOT EXISTS materials(material_id TEXT PRIMARY KEY,status TEXT,inputs TEXT,labels TEXT,provenance TEXT);''')
            pin = output / 'mp_release.json'
            client = MPClient(db, read(pin)['db_version'] if pin.exists() else None, key, output)
            heartbeat = client.check_release(force=True)
            if not pin.exists():
                save(pin, {'db_version': client.release, 'heartbeat': heartbeat,
                           'started_utc': datetime.now(timezone.utc).isoformat()})
            print('[source] Pinned Materials Project release: ' + str(client.release), flush=True)
            all_ids = inventory(client, config['inventory_page_size'], output)
            eligible = all_ids - historical
            plan = sorted(eligible, key=lambda mid: hashlib.sha256(encoded([args.seed, mid]).encode()).hexdigest())[:args.max_new]
            frozen(output / 'new_id_plan.json', {'seed': args.seed, 'inventory_count': len(all_ids),
                'inventory_ids_sha256': hashlib.sha256(encoded(sorted(all_ids)).encode()).hexdigest(),
                'historical_ids_excluded': len(all_ids & historical), 'new_id_candidates': len(eligible),
                'fixed_max_new': args.max_new, 'material_ids': plan, 'uses_target_values': False})
            print(f'[plan] {len(plan)} new IDs fixed before labels are requested.', flush=True)
            collect_rows(client, plan, args.batch_size, config['minimum_description_chars'])
            client.check_release(force=True)
            export(db, output, client.release, plan, config)
        finally:
            db.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[paused] Completed pages/records are safe. Resume using the same command.', flush=True)
        sys.exit(130)
    except (RuntimeError, ValueError) as error:
        print('[stopped] ' + str(error), file=sys.stderr, flush=True)
        sys.exit(2)
