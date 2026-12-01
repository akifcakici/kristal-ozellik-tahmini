"""Prospective MP acquisition with a frozen never-seen-ID exclusion snapshot.

This module is an entry point library, not an automatically started experiment.
Input API calls cannot request/return target scalars. Labels can be fetched only
after every selected input and all supplied prediction artifacts are frozen.
Old caches, policies, source datasets and structure registries are read-only.
"""
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import re
import sqlite3

import numpy as np
import pandas as pd
from filelock import FileLock
from tqdm import tqdm

from collect_mp_publication import (MPClient, batch_docs, canonical_mp_id,
    canonical_reference_id, encoded)
from physics_volume_features import cell_metadata
from publication_integrity import StructureRegistry, MATCH_SETTINGS, composition_key

VERSION = 'true-never-seen-mp-lockbox300-v1'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
INPUT_COLUMNS = ('material_id', 'formula', 'description', 'cif_structure')
INPUT_SUMMARY_FIELDS = ('material_id', 'formula_pretty', 'structure', 'last_updated', 'deprecated')
ROBOCRYS_FIELDS = ('material_id', 'description', 'last_updated', 'robocrys_version')
LABEL_FIELDS = ('material_id', 'volume', 'last_updated')
METADATA_FIELDS = {'fields_not_requested'}


class AcquisitionEligibilityError(RuntimeError):
    """Scientific stop: no independent cohort is fabricated or relaxed."""


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(encoded(value) + '\n', encoding='utf-8')
    temporary.replace(path)
    return value


def _freeze(path, value):
    if Path(path).exists():
        if _read(path) != value:
            raise ValueError('Frozen acquisition definition changed: ' + str(path))
    else:
        _save(path, value)
    return value


def _verify(files):
    for path, expected in files.items():
        if not Path(path).is_file() or _sha(path) != expected:
            raise ValueError('Frozen acquisition/artifact checksum changed: ' + str(path))


def _normal(value):
    value = str(value)
    try:
        return canonical_reference_id(value)
    except RuntimeError:
        return value  # Preserve opaque historical IDs as literal exclusions.


def _walk_ids(value):
    result = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('material_id', 'mid') and isinstance(item, str):
                result.add(_normal(item))
            if key in ('material_ids', 'canonical_ids', 'exclude_ids', 'real_exposed_ids',
                       'input_screened_ids', 'prediction_or_prepared_ids') and isinstance(item, list):
                result.update(_normal(mid) for mid in item if isinstance(mid, str))
            result.update(_walk_ids(item))
    elif isinstance(value, list):
        for item in value:
            result.update(_walk_ids(item))
    elif isinstance(value, str):
        result.update(_normal(mid) for mid in re.findall(r'\b(?:mp|mvc)-(?:[0-9]+|[a-z]+)\b', value))
    return result


def _inside(path, directory):
    return path == directory or directory in path.parents


def _seen_snapshot(root, out):
    """Read prior identifiers from inventories, raw API caches and model logs.

    Previous targets may exist in raw archives, but only their identifier
    fields contribute to this exclusion set. No value/error determines it.
    """
    seen, model_seen, reference_csvs, sources = set(), set(), {}, {}
    complete_snapshots = []
    csv_paths = set()
    for base in (root / 'data', root / 'results',
                 root / 'external/LLM-Prop/official_artifacts/extracted/TextEdge_v.1'):
        if base.exists():
            csv_paths.update(path for path in base.rglob('*.csv') if not _inside(path, out))
    ids_by_hash = {}
    for path in tqdm(sorted(csv_paths), desc='Prior seen/prepared CSV identities'):
        header = pd.read_csv(path, nrows=0).columns
        if 'material_id' not in header:
            continue
        digest = _sha(path)
        ids = ids_by_hash.get(digest)
        if ids is None:
            values = pd.read_csv(path, usecols=['material_id'], dtype=str, keep_default_na=False).material_id
            ids = {_normal(value) for value in values if value}
            ids_by_hash[digest] = ids
        seen.update(ids)
        receipt = Path(str(path) + '.manifest.json')
        explicitly_synthetic = receipt.exists() and _read(receipt).get('synthetic') is True
        if 'real_research' in path.parts and not explicitly_synthetic:
            model_seen.update(mid for mid in ids if mid.startswith(('mp-', 'mvc-')))
        if set(INPUT_COLUMNS).issubset(header) and not explicitly_synthetic:
            reference_csvs[str(path.resolve())] = digest
        sources[str(path.resolve())] = {'kind': 'prior_downloaded_or_prepared_csv', 'sha256': digest,
            'ids': len(ids), 'explicitly_synthetic': bool(explicitly_synthetic)}
    json_names = ('new_id_plan.json', 'historical_identity_audit.json', 'inventory_identity_audit.json',
                  'exposure_ledger.json', 'selection.json')
    for base in (root / 'data', root / 'results'):
        if not base.exists():
            continue
        for path in sorted(path for path in base.rglob('*.json') if path.name in json_names and not _inside(path, out)):
            value = _read(path)
            ids = _walk_ids(value)
            seen.update(ids)
            sources[str(path.resolve())] = {'kind': 'prior_inventory_or_exposure_snapshot', 'sha256': _sha(path), 'ids': len(ids)}
    databases = set()
    for base in (root / 'data', root / 'results'):
        if base.exists():
            databases.update(path for path in base.rglob('*.sqlite3') if not _inside(path, out))
    for path in tqdm(sorted(databases), desc='Prior raw API/model cache identities'):
        ids, snapshot_groups = set(), defaultdict(list)
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            db.execute('BEGIN')
            tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
            for table, column in (('materials', 'material_id'), ('crystals', 'material_id'), ('structures', 'mid')):
                if table in tables:
                    columns = {row[1] for row in db.execute('pragma table_info(' + table + ')')}
                    if column in columns:
                        values = {_normal(row[0]) for row in db.execute('select distinct ' + column + ' from ' + table) if row[0]}
                        ids.update(values)
                        if table == 'crystals':
                            model_seen.update(values)
            if 'responses' in tables:
                columns = {row[1] for row in db.execute('pragma table_info(responses)')}
                selected = [column for column in ('request', 'payload', 'response', 'sha256') if column in columns]
                for values in db.execute('select ' + ','.join(selected) + ' from responses'):
                    row = dict(zip(selected, values))
                    parsed = {}
                    for column in ('request', 'payload', 'response'):
                        if column not in row or row[column] is None:
                            continue
                        try:
                            value = json.loads(row[column])
                        except (ValueError, TypeError) as error:
                            raise ValueError('Unparseable prior cache entry; never-seen eligibility cannot be certified: ' + str(path)) from error
                        parsed[column] = value
                        ids.update(_walk_ids(value))
                    if row.get('payload') is not None and row.get('sha256') and hashlib.sha256(row['payload'].encode()).hexdigest() != row['sha256']:
                        raise ValueError('Prior API cache payload checksum changed: ' + str(path))
                    request, payload = parsed.get('request', {}), parsed.get('payload', {})
                    if not isinstance(request, dict):
                        continue
                    params = request.get('params', {}) if isinstance(request, dict) else {}
                    allowed = {'_fields', '_all_fields', '_skip', '_limit', '_sort_fields', 'deprecated', 'id_format'}
                    if (request.get('route') == '/materials/summary/' and params.get('_fields') == 'material_id'
                            and str(params.get('deprecated')).lower() == 'false' and set(params).issubset(allowed)):
                        rows = payload.get('data', [])
                        total = payload.get('meta', {}).get('total_doc')
                        if not isinstance(total, int) or not isinstance(rows, list) or not row.get('sha256'):
                            raise ValueError('Prior complete-inventory cache lacks count/checksum evidence: ' + str(path))
                        key = encoded({'release': request.get('release'), 'params': {k: v for k, v in params.items() if k not in ('_skip', '_limit')}})
                        snapshot_groups[key].append((int(params.get('_skip', 0)), len(rows), total))
            for key, pages in snapshot_groups.items():
                position, total, complete = 0, pages[0][2], True
                for skip, count, reported in sorted(pages):
                    if skip != position or reported != total or count <= 0:
                        complete = False
                        break
                    position += count
                if complete and position == total:
                    info = json.loads(key)
                    complete_snapshots.append({'release': info['release'], 'rows': total,
                        'pages': len(pages), 'source_database': str(path.resolve()),
                        'query_definition': info['params'], 'all_ids_already_counted_as_seen': True})
        seen.update(ids)
        sources[str(path.resolve())] = {'kind': 'read_only_raw_api_or_model_snapshot', 'ids': len(ids),
                                      'id_snapshot_sha256': _digest(sorted(ids))}
    return {'seen_ids': sorted(seen), 'model_exposed_ids': sorted(model_seen),
            'reference_csvs': reference_csvs, 'sources': sources,
            'complete_prior_id_inventories': complete_snapshots,
            'strict_includes_api_inventory_sightings': True,
            'exclusion_does_not_use_targets_or_errors': True}


def freeze_acquisition(root: Path, out: Path, frozenfiles: dict) -> dict:
    root, out = Path(root).resolve(), Path(out).resolve()
    if not out.is_relative_to(root) or out == root:
        raise ValueError('Use a separate lockbox output directory inside the project.')
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'acquisition_protocol.json'
    if destination.exists():
        protocol = _read(destination)
        _verify(protocol['frozen_files'])
        if protocol['root'] != str(root) or protocol['version'] != VERSION:
            raise ValueError('Frozen prospective acquisition protocol differs.')
        return protocol
    files = {str(Path(path).resolve()): value for path, value in frozenfiles.items()}
    for name in ('true_lockbox_acquisition.py', 'collect_mp_publication.py', 'publication_integrity.py',
                 'physics_volume_features.py', 'textedge_router/composition.py', 'textedge_router/split_keys.py'):
        path = root / name
        actual = _sha(path)
        if str(path) in files and files[str(path)] != actual:
            raise ValueError('Caller supplied an inconsistent frozen implementation hash.')
        files[str(path)] = actual
    _verify(files)
    snapshot = _seen_snapshot(root, out)
    seen_path = out / 'seen_ids.json'
    _freeze(seen_path, snapshot)
    train = root / 'data/textedge_real/leakage_clean/train.csv'
    raw = root / 'external/LLM-Prop/official_artifacts/extracted/TextEdge_v.1'
    dev_paths = [train, root / 'data/textedge_real/leakage_clean/validation.csv', raw / 'train.csv', raw / 'validation.csv']
    known, development = set(), set()
    for path in dev_paths:
        formulas = pd.read_csv(path, usecols=['formula'], dtype=str, keep_default_na=False).formula.unique()
        values = {composition_key(formula) for formula in formulas}
        development.update(values)
        if path.name == 'train.csv':
            known.update(values)
        files[str(path)] = _sha(path)
    physics = root / 'results/real_research/physics_v4/train_physics.npz'
    with np.load(physics) as data:
        counts = np.asarray(data['n_atoms'], float)
        valid = counts[np.isfinite(counts) & (counts > 0)]
        if not len(valid):
            raise ValueError('Real input-cell atom counts are required for the train-only stress threshold.')
        cutoff = max(64., float(np.quantile(valid, .75)))
    files[str(physics)] = _sha(physics)
    files[str(seen_path)] = _sha(seen_path)
    compositions = out / 'development_compositions.json'
    _freeze(compositions, {'train': sorted(known), 'train_and_development': sorted(development)})
    files[str(compositions)] = _sha(compositions)
    protocol = {'version': VERSION, 'root': str(root), 'output': str(out), 'seed': 731,
        'requested_cohorts': {name: 100 for name in COHORTS}, 'priority': ['structural_stress', 'composition_ood', 'standard'],
        'stress_minimum_occupied_atoms': cutoff, 'stress_threshold_source': 'max(64, train-input occupied-atom p75)',
        'selection': 'fixed sha256(seed,cohort,canonical_id) order; input-only ID, composition and occupied atoms',
        'prior_seen_snapshot': str(seen_path), 'frozen_files': files,
        'strict_prior_seen_definition': 'Any old downloaded/enumerated/prepared/predicted/model-screened identity counts as seen.',
        'prior_inventory_counted_seen': True, 'labels_requested': False,
        'input_summary_fields': list(INPUT_SUMMARY_FIELDS), 'input_robocrys_fields': list(ROBOCRYS_FIELDS),
        'input_structure_projection': 'Actual lattice matrix/pbc and fractional atom sites/species only; redundant derived lattice/volume scalars removed before cache persistence.',
        'labels_fields_after_prediction_lock': list(LABEL_FIELDS),
        'structure_match_settings': MATCH_SETTINGS, 'created_utc': datetime.now(timezone.utc).isoformat()}
    _freeze(destination, protocol)
    return protocol


def _protocol(out):
    protocol = _read(out / 'acquisition_protocol.json')
    if protocol['version'] != VERSION or protocol['output'] != str(out):
        raise ValueError('Unsupported prospective lockbox protocol/output.')
    _verify(protocol['frozen_files'])
    return protocol


class _StrictClient(MPClient):
    def __init__(self, db, release, key, output, labels_allowed=False):
        super().__init__(db, release, key, output)
        self.labels_allowed = labels_allowed

    def online(self, route, params=None):
        if route != '/heartbeat':
            requested = set((params or {}).get('_fields', '').split(','))
            allowed = set(ROBOCRYS_FIELDS) if route == '/materials/robocrys/' else set(INPUT_SUMMARY_FIELDS)
            if self.labels_allowed:
                allowed = allowed | set(LABEL_FIELDS)
            if not requested or not requested.issubset(allowed) or (params or {}).get('_all_fields') != 'false':
                raise ValueError('Unapproved MP fields or all-fields request; no target data are permitted before the prediction lock.')
        result = super().online(route, params)
        if route != '/heartbeat':
            for row in result.get('data', []):
                unexpected = set(row) - requested - METADATA_FIELDS
                if unexpected:
                    raise ValueError('MP returned unrequested fields; acquisition stopped before caching/using them: ' + ','.join(sorted(unexpected)))
                if 'structure' in row:
                    source = row['structure']
                    if not isinstance(source, dict) or 'matrix' not in source.get('lattice', {}) or not isinstance(source.get('sites'), list):
                        raise ValueError('MP input structure lacks actual lattice/site coordinates.')
                    lattice = {'matrix': source['lattice']['matrix']}
                    if 'pbc' in source['lattice']:
                        lattice['pbc'] = source['lattice']['pbc']
                    # Preserve actual geometry/species for structure comparison.
                    # No redundant a/b/c/angles/density/volume scalar is cached.
                    sites = []
                    for site in source['sites']:
                        if 'species' not in site or 'abc' not in site:
                            raise ValueError('MP atom site lacks species/fractional coordinates.')
                        sites.append({key: site[key] for key in ('species', 'abc', 'label') if key in site})
                    row['structure'] = {'lattice': lattice, 'sites': sites}
                    if 'charge' in source:
                        row['structure']['charge'] = source['charge']
        return result


@contextmanager
def _client(out, labels=False):
    key = os.environ.get('MP_API_KEY', '').strip()
    if not key:
        raise ValueError('MP_API_KEY must be provided locally; it is never written into the cache.')
    db = sqlite3.connect(out / 'acquisition.sqlite3', timeout=60)
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS responses(key TEXT PRIMARY KEY,request TEXT,payload TEXT,sha256 TEXT,created TEXT);
        CREATE TABLE IF NOT EXISTS input_materials(material_id TEXT PRIMARY KEY,status TEXT,inputs TEXT,metadata TEXT);
        CREATE TABLE IF NOT EXISTS label_materials(material_id TEXT PRIMARY KEY,payload TEXT);''')
    pin = out / 'mp_release.json'
    client = _StrictClient(db, _read(pin)['db_version'] if pin.exists() else None, key, out, labels)
    try:
        heartbeat = client.check_release(force=True)
        if not pin.exists():
            _freeze(pin, {'db_version': client.release, 'heartbeat': heartbeat})
        yield client
        client.check_release(force=True)
    finally:
        db.close()


def _stop(out, reason, **details):
    report = {'version': VERSION, 'status': 'unavailable_no_certified_untouched_lockbox',
              'reason': reason, 'selected_rows': 0, 'labels_requested': False,
              'structure_audit_passed': False, **details}
    _save(out / 'eligibility_report.json', report)
    raise AcquisitionEligibilityError(reason + ' See ' + str(out / 'eligibility_report.json'))


def _inventory(client):
    ids, offset, total = set(), 0, None
    with tqdm(desc='Current input-only MP identities', unit='material') as progress:
        while total is None or offset < total:
            response = client.get('/materials/summary/', {'_fields': 'material_id', '_all_fields': 'false',
                'deprecated': 'false', 'id_format': 'legacy', '_sort_fields': 'material_id', '_skip': offset, '_limit': 1000})
            reported = response.get('meta', {}).get('total_doc')
            if not isinstance(reported, int) or (total is not None and total != reported):
                raise ValueError('Current MP inventory size/pagination changed.')
            total = reported
            progress.total = total
            rows = response['data']
            if not rows and offset < total:
                raise ValueError('Current MP inventory ended before its reported count.')
            for row in rows:
                mid = canonical_mp_id(row['material_id'])
                if mid in ids:
                    raise ValueError('Duplicate canonical ID in the current API inventory.')
                ids.add(mid)
            offset += len(rows)
            progress.update(len(rows))
    if len(ids) != total:
        raise ValueError('Current inventory count mismatch.')
    return ids


def _acquire_new_inputs(client, ids, prior_seen):
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    existing = {row[0] for row in client.db.execute('select material_id from input_materials')}
    if not existing.issubset(set(ids)):
        raise ValueError('Input checkpoint is not a subset of the fixed unseen-ID plan.')
    for offset in tqdm(range(0, len(ids), 64), desc='Genuinely unseen real MP inputs'):
        chunk = ids[offset:offset + 64]
        pending = [mid for mid in chunk if mid not in existing]
        if not pending:
            continue
        descriptions = batch_docs(client, '/materials/robocrys/', chunk, list(ROBOCRYS_FIELDS))
        summaries = batch_docs(client, '/materials/summary/', chunk, list(INPUT_SUMMARY_FIELDS))
        for mid in pending:
            if mid in prior_seen:
                raise ValueError('A prior-seen material entered the prospective acquisition plan.')
            description = descriptions.get(mid, {}).get('description')
            status, inputs, metadata = 'missing_or_ambiguous_real_robocrys', None, None
            if isinstance(description, str) and len(description.strip()) >= 80:
                summary = summaries.get(mid)
                status = 'missing_or_deprecated_summary'
                if summary and summary.get('deprecated') is not True:
                    try:
                        cif = str(CifWriter(Structure.from_dict(summary['structure']), symprec=None))
                        cif = '\n'.join(line for line in cif.splitlines() if not line.lstrip().startswith('_cell_volume')) + '\n'
                        formula = summary['formula_pretty']
                        inputs = dict(zip(INPUT_COLUMNS, (mid, formula, description.strip(), cif)))
                        metadata = cell_metadata(formula, cif, description)
                        status = 'ready' if metadata['valid'] else 'unavailable_occupied_atom_metadata'
                    except (KeyError, ValueError, TypeError) as error:
                        status = 'invalid_real_structure:' + type(error).__name__
            client.db.execute('insert into input_materials values (?,?,?,?)',
                              (mid, status, encoded(inputs), encoded(metadata)))
            client.db.commit()
            existing.add(mid)


def _reference_registry(out, protocol, snapshot):
    registry = StructureRegistry(out / 'structure_audit.sqlite3')
    for path, expected in snapshot['reference_csvs'].items():
        if _sha(path) != expected:
            registry.close()
            raise ValueError('A historical structural reference changed: ' + path)
        registry.add_source(path, 'prior:' + str(Path(path).resolve()))
    known = {_normal(row[0]) for row in registry.db.execute('select distinct mid from structures')
             if str(row[0]).startswith(('mp-', 'mvc-'))}
    unresolved = set(snapshot['model_exposed_ids']) - known
    _save(out / 'historical_structure_coverage.json', {'prior_model_exposed_ids': len(snapshot['model_exposed_ids']),
        'resolved_reference_id_count': len(known), 'unresolved_model_exposed_ids': sorted(unresolved),
        'inventory_only_ids_without_downloaded_structures_are_excluded_by_identity': True})
    if unresolved:
        registry.close()
        _stop(out, 'Historical model-exposed structures are not all auditable; no independent cohort is certified.',
              unresolved_model_exposed_count=len(unresolved))
    return registry


def acquire_inputs(out: Path) -> dict:
    out = Path(out).resolve()
    protocol = _protocol(out)
    committed = out / 'lockbox_protocol.json'
    if committed.exists():
        result = _read(committed)
        _verify(result['artifacts'])
        print('[cache] Prospective 300-row input lock restored; no reselection or download.', flush=True)
        return result
    snapshot = _read(protocol['prior_seen_snapshot'])
    prior_seen = set(snapshot['seen_ids'])
    with _client(out) as client:
        same_release = [item for item in snapshot['complete_prior_id_inventories'] if item['release'] == client.release]
        if same_release:
            _stop(out, 'The current pinned MP release was already completely enumerated and all of its IDs count as prior seen. '
                  'There is no certifiably new untouched cohort in that release; a new independent release/source is required.',
                  release=client.release, complete_prior_inventories=same_release,
                  old_inventory_ids_counted_seen=True, selection_uses_test_targets=False)
        inventory = _inventory(client)
        unseen = sorted(inventory - prior_seen, key=lambda mid: _digest([protocol['seed'], 'acquire', mid]))
        _freeze(out / 'unseen_id_plan.json', {'release': client.release, 'material_ids': unseen,
            'inventory_rows': len(inventory), 'prior_seen_overlap': len(inventory & prior_seen),
            'seed': protocol['seed'], 'targets_used': False})
        if len(unseen) < 300:
            _stop(out, 'Fewer than 300 never-seen MP identities exist in the current release.',
                  release=client.release, unseen_id_count=len(unseen))
        _acquire_new_inputs(client, unseen, prior_seen)
        rows, atom_counts = [], {}
        for mid, raw_inputs, raw_meta in client.db.execute("select material_id,inputs,metadata from input_materials where status='ready'"):
            row = json.loads(raw_inputs)
            rows.append(row)
            atom_counts[mid] = json.loads(raw_meta)['n_atoms']
        candidates = pd.DataFrame(rows, columns=INPUT_COLUMNS)
        compositions = _read(out / 'development_compositions.json')
        known, development = set(compositions['train']), set(compositions['train_and_development'])
        if not len(candidates):
            _stop(out, 'No never-seen materials have usable real descriptions and occupied-cell atom metadata.', release=client.release)
        registry = _reference_registry(out, protocol, snapshot)
        try:
            candidates['comp'] = candidates.formula.map(composition_key)
            candidates['n_atoms'] = candidates.material_id.map(atom_counts)
            definitions = {'structural_stress': candidates.n_atoms >= protocol['stress_minimum_occupied_atoms'],
                           'composition_ood': ~candidates.comp.isin(development),
                           'standard': candidates.comp.isin(known)}
            selected, used, rejections = {}, set(), Counter()
            for cohort in protocol['priority']:
                owner = 'true_lockbox:' + cohort
                previous = [row[0] for row in registry.db.execute('select mid from structures where owner=?',(owner,))]
                if len(previous) > 100 or set(previous) & used:
                    raise ValueError('Stored structural selections exceed the fixed cohort size or overlap.')
                ids = sorted(previous, key=lambda mid: _digest([protocol['seed'], cohort, mid]))
                used.update(ids)
                subset = candidates.loc[definitions[cohort]].copy()
                subset['order'] = subset.material_id.map(lambda mid: _digest([protocol['seed'], cohort, mid]))
                for row in tqdm(subset.sort_values('order').itertuples(index=False), total=len(subset), desc='Untouched structure screen ' + cohort):
                    if len(ids) >= 100:
                        break
                    if row.material_id in used:
                        continue
                    accepted, reason, other = registry.accept(row)
                    if not accepted:
                        rejections[reason] += 1
                        continue
                    registry.add_row(row, owner)
                    registry.db.commit()
                    ids.append(row.material_id)
                    used.add(row.material_id)
                selected[cohort] = ids
                _save(out / 'selection_progress.json', {'selected': selected, 'rejections': dict(rejections), 'targets_used': False})
                if len(ids) != 100:
                    _stop(out, 'Insufficient genuinely unseen structure-disjoint inputs for cohort ' + cohort,
                          release=client.release, accepted={name: len(values) for name, values in selected.items()},
                          rejections=dict(rejections))
            files, cohort_info, combined = {}, {}, []
            for cohort in COHORTS:
                rows = candidates.set_index('material_id').loc[selected[cohort], list(INPUT_COLUMNS[1:])].reset_index()
                directory = out / 'cohorts' / cohort
                directory.mkdir(parents=True, exist_ok=True)
                blind, audit = directory / (cohort + '_blind.csv'), directory / 'structure_audit_inputs.csv'
                rows[list(INPUT_COLUMNS[:3])].to_csv(blind, index=False)
                rows[list(INPUT_COLUMNS)].to_csv(audit, index=False)
                files.update({str(path): _sha(path) for path in (blind, audit)})
                cohort_info[cohort] = {'rows': len(rows), 'blind_path': str(blind), 'structure_inputs_path': str(audit)}
                rows['cohort'] = cohort
                combined.append(rows)
            inputs_path = out / 'inputs.csv'
            pd.concat(combined, ignore_index=True).to_csv(inputs_path, index=False)
            _save(out / 'inclusion_audit.json', {'selected_ids': selected, 'rejections': dict(rejections),
                'strict_prior_seen_id_overlap': 0, 'selection_uses_scalar_targets_or_model_predictions': False,
                'structure_audit_passed': True, 'stress_minimum_occupied_atoms': protocol['stress_minimum_occupied_atoms']})
            files.update({str(path): _sha(path) for path in (inputs_path, out / 'inclusion_audit.json',
                Path(protocol['prior_seen_snapshot']), out / 'acquisition_protocol.json', out / 'unseen_id_plan.json')})
            result = {'version': VERSION, 'status': 'inputs_frozen', 'release': client.release,
                'cohorts': cohort_info, 'rows': 300, 'labels_requested': False,
                'strict_prior_seen_id_overlap': 0, 'structure_audit_passed': True,
                'artifacts': files, 'frozen_policy_files': protocol['frozen_files'],
                'frozen_utc': datetime.now(timezone.utc).isoformat()}
            client.check_release(force=True)
            _freeze(committed, result)
            _save(out / 'eligibility_report.json', {'status': 'inputs_frozen', 'rows': 300,
                'selected': {name: 100 for name in COHORTS}, 'labels_requested': False,
                'structure_audit_passed': True, 'strict_prior_seen_id_overlap': 0})
            return result
        finally:
            registry.close()


def fetch_labels(out: Path, prediction_lock: Path) -> Path:
    out, prediction_lock = Path(out).resolve(), Path(prediction_lock).resolve()
    _protocol(out)
    protocol = _read(out / 'lockbox_protocol.json')
    if protocol.get('status') != 'inputs_frozen' or protocol.get('rows') != 300:
        raise ValueError('A complete frozen 300-row input cohort is required before labels.')
    _verify(protocol['artifacts'])
    _verify(protocol['frozen_policy_files'])
    lock = _read(prediction_lock)
    if (lock.get('all_four_models_frozen_before_labels') is not True or
            lock.get('lockbox_labels_read') is not False or set(lock.get('cohorts', {})) != set(COHORTS)):
        raise ValueError('The prediction lock must certify all four models and all three cohorts frozen before labels.')
    _verify(lock['artifacts'])
    required = (out / 'inputs.csv', out / 'lockbox_protocol.json')
    if any(lock['artifacts'].get(str(path)) != _sha(path) for path in required):
        raise ValueError('The prediction lock must bind inputs.csv and lockbox_protocol.json.')
    ids = pd.read_csv(out / 'inputs.csv', usecols=['material_id'], dtype=str, keep_default_na=False).material_id.tolist()
    covered = set()
    method_columns = ['LLM_Prop::volume', 'V3::volume', 'V4::volume', 'llmprop_physics_control::volume']
    for cohort in COHORTS:
        path = (out / 'cohorts' / cohort / 'predictions.csv').resolve()
        declared = lock['cohorts'][cohort]
        if (Path(declared['predictions']).resolve() != path or declared.get('rows') != 100 or
                lock['artifacts'].get(str(path)) != _sha(path)):
            raise ValueError('Each frozen cohort must bind exactly 100 real four-model predictions.')
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        expected_ids = pd.read_csv(out / 'cohorts' / cohort / (cohort + '_blind.csv'),
                                   usecols=['material_id'], dtype=str, keep_default_na=False).material_id.tolist()
        if (len(frame) != 100 or 'material_id' not in frame or not set(method_columns).issubset(frame) or
                frame.material_id.duplicated().any() or frame.material_id.tolist() != expected_ids):
            raise ValueError('Prediction file lacks valid aligned four-model predictions.')
        values = frame[method_columns].apply(pd.to_numeric, errors='raise').to_numpy(float)
        if not np.isfinite(values).all() or covered & set(frame.material_id):
            raise ValueError('Prediction values are incomplete or cohort identities overlap.')
        covered.update(frame.material_id)
    if covered != set(ids) or len(ids) != 300:
        raise ValueError('Prediction artifacts do not cover exactly the frozen 300 IDs.')
    _freeze(out / 'labels_requested.json', {'version': VERSION,
        'prediction_lock_sha256': _sha(prediction_lock),
        'input_protocol_sha256': _sha(out / 'lockbox_protocol.json'),
        'frozen_policy_definition_sha256': _digest(protocol['frozen_policy_files']),
        'release': protocol['release'], 'all_four_models_frozen_before_labels': True,
        'initiated_before_first_label_request': True})
    manifest_path, path = out / 'labels_manifest.json', out / 'labels.csv'
    if manifest_path.exists():
        manifest = _read(manifest_path)
        if (manifest['prediction_lock_sha256'] != _sha(prediction_lock) or manifest['labels_sha256'] != _sha(path) or
                manifest['sha256'] != _sha(path) or manifest['release'] != protocol['release']):
            raise ValueError('Previously committed labels/prediction lock changed.')
        return path
    with _client(out, labels=True) as client:
        if client.release != protocol['release']:
            raise ValueError('MP label release differs from the frozen input release.')
        for offset in tqdm(range(0, len(ids), 64), desc='Open labels AFTER all prediction locks'):
            chunk = ids[offset:offset + 64]
            done = {row[0] for row in client.db.execute('select material_id from label_materials')}
            if set(chunk).issubset(done):
                continue
            result = batch_docs(client, '/materials/summary/', chunk, list(LABEL_FIELDS))
            for mid in chunk:
                # A missing source label remains missing, never a dropped row.
                value = result.get(mid, {}).get('volume')
                client.db.execute('insert or ignore into label_materials values (?,?)', (mid, encoded({'material_id': mid, 'volume': value})))
            client.db.commit()
        labels = {mid: json.loads(payload) for mid, payload in client.db.execute('select material_id,payload from label_materials')}
        temporary = path.with_name(path.name + '.tmp')
        pd.DataFrame([labels[mid] for mid in ids], columns=['material_id', 'volume']).to_csv(temporary, index=False)
        temporary.replace(path)
        client.check_release(force=True)
        _freeze(manifest_path, {'version': VERSION, 'release': client.release,
            'prediction_lock': str(prediction_lock), 'prediction_lock_sha256': _sha(prediction_lock),
            'input_protocol_sha256': _sha(out / 'lockbox_protocol.json'), 'labels_sha256': _sha(path), 'sha256': _sha(path),
            'rows': 300, 'fetched_after_all_predictions_frozen': True,
            'target_definition': 'MP summary volume in angstrom^3 per input unit cell'})
        return path
