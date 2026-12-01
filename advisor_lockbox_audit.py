"""Input-only availability audit for a strictly never-exposed advisor lockbox.

This module never runs a model, reads evaluation targets, selects favorable
errors, or updates earlier exposure ledgers. It conservatively excludes whole
candidate inventories already used by prior publication selection. In that
pipeline every eligible row was model-screened before the final cohorts were
chosen; unselected rows are therefore not a pristine new lockbox.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3

import pandas as pd
from filelock import FileLock

ROOT = Path(__file__).resolve().parent
VERSION = 'strict-untouched-lockbox-availability-v1'
INPUT_COLUMNS = ('material_id', 'formula', 'description', 'cif_structure')
MATCH_SETTINGS = {'ltol': .1, 'stol': .1, 'angle_tol': 2,
                  'primitive_cell': True, 'scale': False,
                  'attempt_supercell': True, 'allow_subset': False,
                  'comparator': 'ElementComparator'}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(_encoded(value) + '\n', encoding='utf-8')
    temporary.replace(path)


def _ids(path, normalize):
    # Only the identifier column is returned; no target/error columns are read.
    header = pd.read_csv(path, nrows=0).columns
    if 'material_id' not in header:
        return set()
    values = pd.read_csv(path, usecols=['material_id'], dtype=str,
                         keep_default_na=False).material_id
    return {normalize(value) for value in values if value}


def _request_ids(value, normalize):
    """Conservatively include IDs from cached Qwen requests, never responses."""
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'material_id' and isinstance(item, str):
                found.add(normalize(item))
            found.update(_request_ids(item, normalize))
    elif isinstance(value, list):
        for item in value:
            found.update(_request_ids(item, normalize))
    elif isinstance(value, str):
        # Prompt strings can embed JSON. Including donor IDs is conservative:
        # those are already excluded as training references.
        found.update(normalize(mid) for mid in re.findall(r'\b(?:mp|mvc)-(?:[0-9]+|[a-z]+)\b', value))
    return found


def _resume_unavailable(publication, output, v4, limit, seed):
    """Reuse a frozen zero-eligibility proof without recensusing later outputs.

    New advisor control/prediction CSVs cannot make an already wholly excluded
    source inventory become untouched. Re-enumerating them would only mutate
    the frozen audit and invalidate prediction-lock artifact hashes on resume.
    """
    path = output / 'untouched_lockbox_audit.json'
    if not path.exists():
        return None
    record = _read(path)
    if (record.get('version') != VERSION or
            record.get('status') != 'unavailable_no_untouched_candidates' or
            record.get('selected') != [] or record.get('selected_rows') != 0 or
            record.get('independent_lockbox_completed') is not False or
            record.get('remaining_never_exposed_before_structure_audit') != 0 or
            record.get('prior_candidate_inventory_excluded_rows') != record.get('candidate_unique_canonical_ids') or
            record.get('structure_audit', {}).get('passed') is not False or
            record.get('structure_audit', {}).get('status') != 'not_run_no_eligible_candidates'):
        raise ValueError('Existing lockbox audit is not the supported frozen zero-eligibility proof; it was preserved.')
    if record.get('requested_rows') != int(limit) or record.get('seed') != int(seed):
        raise ValueError('Frozen lockbox request parameters changed; no automatic reselection is permitted.')
    protocol_path = publication / 'protocol.json'
    if _sha(protocol_path) != record['old_protocol_sha256']:
        raise ValueError('Original publication protocol changed after the lockbox audit.')
    protocol = _read(protocol_path)
    candidate_path = Path(protocol['candidate_source']).resolve()
    if candidate_path != Path(record['candidate_source']).resolve():
        raise ValueError('Frozen lockbox candidate source path changed.')
    if (_sha(candidate_path) != record['candidate_sha256'] or
            protocol['frozen_files'].get(str(candidate_path)) != record['candidate_sha256']):
        raise ValueError('Frozen lockbox candidate inventory changed.')
    if _sha(v4 / 'router_policy_frozen.json') != record['v4_policy_sha256']:
        raise ValueError('Frozen v4 policy changed after the lockbox audit.')
    ledger_path = Path(record['exposure_ledger']).resolve()
    if not ledger_path.is_relative_to(output / 'lockbox_audit_records'):
        raise ValueError('Frozen exposure ledger is outside the advisor audit archive.')
    if _sha(ledger_path) != record['exposure_ledger_sha256']:
        raise ValueError('Frozen exposure ledger changed.')
    ledger = _read(ledger_path)
    source = ledger.get('sources', {}).get(str(candidate_path), {})
    if (source.get('kind') != 'whole_prior_candidate_inventory_conservatively_excluded' or
            source.get('sha256') != record['candidate_sha256']):
        raise ValueError('The immutable ledger does not certify whole-inventory exclusion.')
    identity_fields = {key: value for key, value in record.items() if key != 'recorded_utc'}
    identity = hashlib.sha256(_encoded(identity_fields).encode()).hexdigest()
    archive = output / 'lockbox_audit_records' / (identity + '.audit.json')
    if not archive.is_file() or _read(archive) != record:
        raise ValueError('Frozen lockbox availability archive changed or is missing.')
    print('[cache] Frozen zero-eligibility lockbox audit verified; no recensus or structure/model run.', flush=True)
    return record


def audit_lockbox(publication: Path, output: Path, v4: Path,
                  limit=150, seed=731):
    """Write/return a real availability audit; never pretend leftovers are fresh.

    `publication` is the completed benchmark, not a new candidate acquisition.
    Its candidate inventory was already processed by its selection pipeline.
    A future independent inventory needs a separate preregistered selection
    entry point and a fresh structure audit; this function does not relabel it.
    """
    publication, output, v4 = map(lambda p: Path(p).resolve(), (publication, output, v4))
    if not output.is_relative_to(ROOT) or output in (publication, v4):
        raise ValueError('Use a separate advisor output directory inside the project.')
    if int(limit) < 1:
        raise ValueError('Requested lockbox size must be positive.')
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'lockbox_availability.lock'), timeout=1):
        cached = _resume_unavailable(publication, output, v4, limit, seed)
        if cached is not None:
            return cached
        from collect_mp_publication import canonical_reference_id

        opaque_history_ids = set()

        def normalize(value):
            value = str(value)
            try:
                return canonical_reference_id(value)
            except RuntimeError:
                # Historical mock/third-party IDs remain literal exclusions.
                # They are never converted to invented MP identities.
                opaque_history_ids.add(value)
                return value

        protocol_path = publication / 'protocol.json'
        protocol = _read(protocol_path)
        candidates_path = Path(protocol['candidate_source']).resolve()
        candidate_sha = _sha(candidates_path)
        expected = protocol['frozen_files'].get(str(candidates_path))
        if expected is None or candidate_sha != expected:
            raise ValueError('The completed publication candidate source is not unchanged/frozen.')
        candidates = pd.read_csv(candidates_path, usecols=list(INPUT_COLUMNS),
                                 dtype=str, keep_default_na=False)
        if candidates.material_id.eq('').any():
            raise ValueError('Blank ID in the candidate inventory.')
        candidate_ids = {normalize(mid) for mid in candidates.material_id}
        excluded, sources, warnings = set(), {}, []

        # Include every prepared/prediction CSV in real/legacy result folders.
        # Do not invoke publication_integrity.exposure_census: it writes ledgers.
        for base in (ROOT / 'results', ROOT / 'data/textedge_protocols'):
            if not base.exists():
                continue
            for path in sorted(base.rglob('*.csv')):
                if output == path or output in path.parents:
                    continue
                values = _ids(path, normalize)
                if values:
                    excluded.update(values)
                    sources[str(path)] = {'kind': 'prior_prepared_or_output_ids',
                                          'sha256': _sha(path), 'unique_ids': len(values)}
            for path in sorted(base.rglob('exposure_ledger*.json')):
                if output in path.parents:
                    continue
                ledger = _read(path)
                values = set()
                for key in ('exclude_ids', 'real_exposed_ids', 'input_screened_ids', 'prediction_or_prepared_ids'):
                    values.update(normalize(mid) for mid in ledger.get(key, []))
                excluded.update(values)
                sources[str(path)] = {'kind': 'prior_recorded_exposure_union',
                                      'sha256': _sha(path), 'unique_ids': len(values)}

        reference_paths = [ROOT / 'data/textedge_real/leakage_clean' / (split + '.csv')
                           for split in ('train', 'validation')]
        raw = ROOT / 'external/LLM-Prop/official_artifacts/extracted/TextEdge_v.1'
        reference_paths += [raw / (split + '.csv') for split in ('train', 'validation')]
        for path in reference_paths:
            if not path.is_file():
                raise FileNotFoundError('Original training/development reference inventory is required: ' + str(path))
            values = _ids(path, normalize)
            excluded.update(values)
            sources[str(path)] = {'kind': 'train_or_development_reference',
                                  'sha256': _sha(path), 'unique_ids': len(values)}

        # The old 5,062-row v3 screening history is retained by its ledgers.
        # Importantly, the later publication prepare() also predicted a proxy
        # for its ENTIRE eligible pool (13,301 here), not just its selected 2,000.
        # Conservative whole-inventory exclusion covers that history even if an
        # earlier ledger did not explicitly list the later screened IDs.
        prior_publications = {protocol_path}
        for path in (ROOT / 'results').rglob('protocol.json'):
            if output in path.parents:
                continue
            try:
                metadata = _read(path)
            except (ValueError, OSError):
                warnings.append('Unreadable historical protocol: ' + str(path))
                continue
            if metadata.get('candidate_source'):
                prior_publications.add(path)
        prior_inventory_ids = set()
        for path in sorted(prior_publications):
            previous = _read(path)
            prior_source = Path(previous['candidate_source']).resolve()
            if not prior_source.is_file():
                warnings.append('Unresolved prior candidate inventory: ' + str(prior_source))
                continue
            actual = _sha(prior_source)
            recorded = previous.get('frozen_files', {}).get(str(prior_source))
            if recorded is not None and actual != recorded:
                raise ValueError('Historical candidate inventory changed: ' + str(prior_source))
            values = _ids(prior_source, normalize)
            prior_inventory_ids.update(values)
            excluded.update(values)
            sources[str(prior_source)] = {'kind': 'whole_prior_candidate_inventory_conservatively_excluded',
                'sha256': actual, 'unique_ids': len(values), 'protocol': str(path),
                'rationale': 'Prior selection screened the full eligible pool; leftovers are not strictly never-model-screened.'}

        qwen = ROOT / 'results/real_research/qwen_responses.sqlite3'
        if qwen.exists():
            qwen_ids = set()
            with sqlite3.connect(qwen.as_uri() + '?mode=ro', uri=True) as db:
                db.execute('BEGIN')  # One consistent read-only exposure snapshot.
                tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
                if 'crystals' in tables:
                    qwen_ids.update(normalize(row[0]) for row in db.execute('select material_id from crystals'))
                if 'responses' in tables:
                    for row in db.execute('select request from responses'):
                        try:
                            qwen_ids.update(_request_ids(json.loads(row[0]), normalize))
                        except ValueError:
                            warnings.append('Unparseable historical Qwen request; strict exposure cannot be fully certified.')
            excluded.update(qwen_ids)
            sources[str(qwen)] = {'kind': 'read_only_qwen_crystal_and_request_ids', 'unique_ids': len(qwen_ids)}

        remaining = sorted(candidate_ids - excluded)
        # A completed publication candidate source is wholly excluded by design.
        # No structure matcher/model/predictor is run when there are zero inputs.
        status = ('unavailable_no_untouched_candidates' if not remaining
                  else 'blocked_fresh_structure_audit_required')
        ledger = {'version': VERSION, 'exclude_ids': sorted(excluded), 'sources': sources,
                  'strict_never_prepared_predicted_or_model_screened': True,
                  'whole_prior_candidate_inventory_exclusion': True,
                  'opaque_historical_id_count': len(opaque_history_ids)}
        ledger_signature = hashlib.sha256(_encoded(ledger).encode()).hexdigest()
        ledger_path = output / 'lockbox_audit_records' / (ledger_signature + '.exposure.json')
        if not ledger_path.exists():
            _save(ledger_path, ledger)
        elif _read(ledger_path) != ledger:
            raise ValueError('Immutable lockbox exposure audit record changed.')
        result = {'version': VERSION, 'status': status, 'requested_rows': int(limit), 'seed': int(seed),
            'audit_implementation': str(Path(__file__).resolve()), 'audit_implementation_sha256': _sha(__file__),
            'candidate_source': str(candidates_path), 'candidate_sha256': candidate_sha,
            'candidate_rows': len(candidates), 'candidate_unique_canonical_ids': len(candidate_ids),
            'prior_candidate_inventory_excluded_rows': len(candidate_ids & prior_inventory_ids),
            'remaining_never_exposed_before_structure_audit': len(remaining),
            'selected': [], 'selected_rows': 0, 'independent_lockbox_completed': False,
            'sampling_performed': False, 'targets_or_test_errors_used_for_selection': False,
            'structure_audit': {'status': 'not_run_no_eligible_candidates' if not remaining else 'required_not_run',
                                'passed': False, 'required_settings': MATCH_SETTINGS},
            'exposure_ledger': str(ledger_path), 'exposure_ledger_sha256': _sha(ledger_path),
            'old_protocol_sha256': _sha(protocol_path),
            'v4_policy_sha256': _sha(v4 / 'router_policy_frozen.json'),
            'warnings': sorted(set(warnings)),
            'explanation': 'The current inventory was previously used for publication selection. '
                'All surviving inputs received a train-only model proxy before the old cohorts were chosen. '
                'Unused output rows cannot be renamed as an untouched lockbox under the strict never-screened requirement.',
            'next_action': 'Freeze the final models, then acquire a genuinely independent candidate inventory and run '
                'a new input-only ID/description/structure audit before any prediction or label scoring.',
            'cache_reuse_scope': 'Training corpus, model weights, tokenizers and training embeddings may be reused. '
                'Previously queried/predicted evaluation IDs are excluded from a strictly untouched lockbox.',
            'local_audit_limitation': 'Local records cannot certify unknown external pretraining/human exposure.'}
        identity = hashlib.sha256(_encoded(result).encode()).hexdigest()
        archive = output / 'lockbox_audit_records' / (identity + '.audit.json')
        if archive.exists():
            stored = _read(archive)
            result['recorded_utc'] = stored['recorded_utc']
            if stored != result:
                raise ValueError('Immutable lockbox availability record changed.')
        else:
            result['recorded_utc'] = datetime.now(timezone.utc).isoformat()
            _save(archive, result)
        _save(output / 'untouched_lockbox_audit.json', result)
        print(f"[lockbox audit] {status}: {len(candidate_ids)} candidate IDs, {len(remaining)} strictly unused; no model/scoring run.", flush=True)
        return result
