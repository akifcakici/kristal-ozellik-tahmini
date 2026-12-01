"""Strict HyDE: independent masked-only requests, batched scheduling + cache.
Queries are NOT concatenated into one prompt. Every answer sees only its own
allowed input, preventing cross-query attention/transductive information.
"""
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from tqdm import tqdm
from .common import OUT, key
from .inputs import assert_packet

MODEL = 'qwen3:4b'
URL = 'http://localhost:11434'
NORMALIZATION_VERSION = 'generated-geometry-units-2'

# This applies ONLY to generated HyDE text. The common query packets,
# tokenizer inputs, prompts and frozen development predictions are unchanged.
# Include ranges, scientific notation, English units and a hyphen before units
# (e.g. 2.60-Å). These are redactions, never invented hypotheses or measurements.
_NUMBER = r'[+\-−]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+\-−]?\d+)?'
_RANGE = rf'{_NUMBER}(?:\s*(?:[–—−-]|\bto\b)\s*{_NUMBER})?'
_GEOMETRY = re.compile(
    rf'(?<![\w.]){_RANGE}\s*(?:[-–—]\s*)?'
    r'(?P<unit>angstr[oö]ms?|ångstr[oö]ms?|degrees?|deg\b|radians?|rad\b|'
    r'nanomet(?:er|re)s?|picomet(?:er|re)s?|nm\b|pm\b|[ÅÅ°º])'
    r'(?:[²³]|\^[23])?', re.I)
_OLD_GEOMETRY_GUARD = re.compile(r'\d[\d.]*\s*(?:Å|°|degrees|angstrom)', re.I)
_TARGET_ASSERTION = re.compile(
    r'\b(?:volume|density|band[_ -]?gap|is_gap_direct)\b.{0,12}\d|'
    r'\bis_gap_direct\b.{0,12}\b(?:true|false)\b|'
    r'\b(?:direct|indirect)\s+band[ -]?gap\b', re.I)


def redact_generated_geometry(text):
    def replacement(match):
        unit = match.group('unit').lower()
        angle = unit in ('°', 'º') or unit.startswith(('deg', 'rad'))
        return '[ANG]' if angle else '[NUM]'
    return _GEOMETRY.sub(replacement, text)


def validate_masked_hypothesis(masked):
    """Redact generated quantities; reject unusable real answers inside retry."""
    if not isinstance(masked, str):
        raise ValueError('Real HyDE hypothesis must be a string.')
    masked = redact_generated_geometry(masked)
    if len(masked.replace('[CLS]', '').strip()) < 10:
        raise ValueError('Hypothesis became empty after geometric masking.')
    if _GEOMETRY.search(masked) or _OLD_GEOMETRY_GUARD.search(masked):
        raise ValueError('Hypothesis still contains an unmasked geometric measurement.')
    if _TARGET_ASSERTION.search(masked):
        raise ValueError('Generated HyDE contains a forbidden target-value/label assertion.')
    return masked


def parsed_response(body, canonicalizer):
    if body.get('model') != MODEL or not body.get('done') or body.get('done_reason') == 'length':
        raise ValueError('Wrong model or truncated response; no synthetic completion.')
    raw = re.sub(r'<think>.*?</think>', '', body['message']['content'], flags=re.S).strip()
    raw = re.sub(r'^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$', '', raw).strip()
    value = json.loads(raw)
    text = value.get('hypothesis') if isinstance(value, dict) else None
    if not isinstance(text, str) or len(text.strip()) < 15:
        raise ValueError('Empty real masked-query HyDE response.')
    if _TARGET_ASSERTION.search(text):
        raise ValueError('Generated HyDE contains a forbidden target-value/label assertion.')
    # Pure string preprocessing is thread-safe; no shared tokenizer is used.
    # Protect alternate unit spellings before stopwords can remove their units.
    protected = redact_generated_geometry(text.strip())
    return validate_masked_hypothesis(canonicalizer.preprocess(protected, canonicalizer.words))


def digest():
    response = requests.get(URL + '/api/tags', timeout=30)
    response.raise_for_status()
    found = [x for x in response.json()['models'] if x.get('name') == MODEL or x.get('model') == MODEL]
    if len(found) != 1 or not found[0].get('digest'):
        raise ValueError('Real local qwen3:4b is required for strict masked HyDE.')
    return found[0]['digest']


def request_one(record, canonicalizer, archive_attempt):
    prompt = ('Write ONE short hypothetical retrieval description for this masked crystal, 18-28 words. '
              'Use only its supplied masked information and generic crystallographic knowledge. '
              'Never invent measurement values, cell size, volume, band gap or direct/indirect labels. '
              'Return JSON with exactly one nonempty string field hypothesis. /no_think\n'
              + json.dumps({'query': record['masked_description'][:900],
                            'reduced_formula': record['reduced_formula']}, ensure_ascii=False))
    schema = {'type': 'object', 'properties': {'hypothesis': {'type': 'string'}},
              'required': ['hypothesis'], 'additionalProperties': False}
    error = None
    for attempt in range(3):
        try:
            response = requests.post(URL + '/api/chat', json={'model': MODEL, 'stream': False,
                'think': False, 'keep_alive': '10m', 'messages': [{'role': 'user', 'content': prompt}],
                'format': schema, 'options': {'temperature': 0, 'seed': 92026, 'num_predict': 256,
                                             'num_ctx': 4096}}, timeout=600)
            response.raise_for_status()
            body = response.json()
            # Save the actual response BEFORE parsing/validation. Completed
            # responses can be recovered after interruption without another call.
            archive_attempt(body, key(prompt), attempt + 1)
            masked = parsed_response(body, canonicalizer)
            return {'masked_hypothesis': masked, 'response_sha256': key(body), 'prompt_sha256': key(prompt)}
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            error = exc
            print(f'[HyDE {record["material_id"]} real retry {attempt+1}/3] {exc}', flush=True)
    raise RuntimeError('Real masked-query HyDE failed; completed records remain cached.') from error


def generate(packets, canonicalizer, model_digest, batch_size=8):
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / 'masked_hyde.sqlite3')
    db.execute('pragma journal_mode=DELETE')
    db.execute('create table if not exists responses (key text primary key, payload text not null)')
    db.execute('create table if not exists response_attempts (key text primary key, query_key text not null, payload text not null)')
    db.execute('create index if not exists response_attempts_query on response_attempts(query_key)')
    db.execute('create table if not exists normalized_responses (key text primary key, payload text not null)')
    db.commit()
    found, todo = {}, {}
    # Any repair that would alter an already-fitted development hypothesis must
    # stop; this recovery is not permission to retrain or silently mix policies.
    development_payloads = set()
    for role in ('validation', 'guard'):
        source = OUT / 'inputs' / (role + '.jsonl')
        if source.exists():
            development_payloads.update(json.loads(line)['payload_sha256']
                                        for line in source.read_text(encoding='utf-8').splitlines() if line.strip())
    def row_key(record):
        return key({'payload': record['payload_sha256'], 'model': model_digest,
                    'prompt_version': 'masked-independent-short-1', 'seed': 92026})
    def worker(k, record):
        def archive(body, prompt_sha256, attempt):
            payload = {'input_payload_sha256': record['payload_sha256'], 'model_digest': model_digest,
                       'prompt_sha256': prompt_sha256, 'response_sha256': key(body),
                       'attempt': attempt, 'body': body, 'source_input': 'own_common_masked_query_only'}
            writer = sqlite3.connect(OUT / 'masked_hyde.sqlite3', timeout=60)
            try:
                writer.execute('insert or ignore into response_attempts values (?,?,?)',
                               (key({'query': k, 'response': key(body)}), k, json.dumps(payload, ensure_ascii=False)))
                writer.commit()
            finally:
                writer.close()
        # Reuse a fully received real response even if the prior process died
        # between receiving it and storing its validated hypothesis.
        reader = sqlite3.connect(OUT / 'masked_hyde.sqlite3', timeout=60)
        try:
            attempts = reader.execute('select payload from response_attempts where query_key=? order by rowid desc', (k,)).fetchall()
        finally:
            reader.close()
        response = None
        for (payload,) in attempts:
            old = json.loads(payload)
            if old['input_payload_sha256'] != record['payload_sha256'] or old['model_digest'] != model_digest or key(old['body']) != old['response_sha256']:
                raise ValueError('Real HyDE response-attempt provenance failed.')
            try:
                masked = parsed_response(old['body'], canonicalizer)
            except (ValueError, KeyError, TypeError):
                continue
            response = {'masked_hypothesis': masked, 'response_sha256': old['response_sha256'],
                        'prompt_sha256': old['prompt_sha256']}
            break
        if response is None:
            response = request_one(record, canonicalizer, archive)
        masked = response['masked_hypothesis']
        value = {'input_payload_sha256': record['payload_sha256'], 'model_digest': model_digest,
                 'masked_hypothesis': masked, 'response_sha256': response['response_sha256'],
                 'prompt_sha256': response['prompt_sha256'], 'source_input': 'own_common_masked_query_only',
                  'cross_query_prompt_attention': False, 'synthetic': False,
                  'normalization_version': NORMALIZATION_VERSION}
        # Each worker owns its connection and commits before returning. Even
        # an interruption of the progress loop preserves completed answers.
        writer = sqlite3.connect(OUT / 'masked_hyde.sqlite3', timeout=60)
        try:
            writer.execute('insert or ignore into responses values (?,?)', (k, json.dumps(value, ensure_ascii=False)))
            writer.commit()
        finally:
            writer.close()
        return masked
    try:
        for record in packets:
            assert_packet(record)
            k = row_key(record)
            old = db.execute('select payload from responses where key=?', (k,)).fetchone()
            if old:
                value = json.loads(old[0])
                if value['input_payload_sha256'] != record['payload_sha256'] or value['model_digest'] != model_digest:
                    raise ValueError('Masked HyDE checkpoint provenance failed.')
                if value.get('source_input') != 'own_common_masked_query_only' or value.get('cross_query_prompt_attention') is not False or value.get('synthetic') is not False:
                    raise ValueError('Not a genuine independent masked-query HyDE checkpoint.')
                masked = validate_masked_hypothesis(value['masked_hypothesis'])
                if masked != value['masked_hypothesis']:
                    if record['payload_sha256'] in development_payloads:
                        raise ValueError('A frozen DEVELOPMENT hypothesis would change; automatic retraining is forbidden.')
                    # Preserve the old payload byte-for-byte in responses.
                    # Record stricter redaction as a separate append-only entry.
                    repaired = {**value, 'masked_hypothesis': masked,
                                'parent_payload_sha256': key(value), 'normalization_version': NORMALIZATION_VERSION}
                    previous = db.execute('select payload from normalized_responses where key=?', (k,)).fetchone()
                    if previous and json.loads(previous[0]) != repaired:
                        raise ValueError('Existing HyDE redaction receipt changed.')
                    if not previous:
                        db.execute('insert into normalized_responses values (?,?)', (k, json.dumps(repaired, ensure_ascii=False)))
                        db.commit()
                    print(f'[HyDE redaction] {record["material_id"]}: generated units masked; original response preserved.', flush=True)
                found[k] = masked
            else:
                todo[k] = record
        waiting = list(todo.items())
        workers = min(2, batch_size)
        print(f'[HyDE] {len(found)} unique queries cached; {len(waiting)} missing; {workers} independent requests in parallel.', flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(total=len(waiting), desc='STRICT masked HyDE', unit='query') as progress:
            for begin in range(0, len(waiting), batch_size):
                jobs = {pool.submit(worker, k, record): (k, record) for k, record in waiting[begin:begin+batch_size]}
                failures = []
                for future in as_completed(jobs):
                    k, record = jobs[future]
                    try:
                        found[k] = future.result()
                    except Exception as exc:
                        failures.append(record['material_id'] + ': ' + str(exc))
                    progress.update(1)
                if failures:
                    raise RuntimeError('Some genuine HyDE requests failed; all other completed answers preserved: ' + failures[0])
        return [found[row_key(record)] for record in packets]
    finally:
        db.close()
