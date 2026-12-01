"""Narrow preselection reader repair. Old frozen code/archive stay unchanged."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import zipfile

import numpy as np
from tqdm import tqdm
from textedge_router.common import ROOT, sha256, read_json
import true_lockbox_final as core

OUT = ROOT / 'results/real_research/jarvis_external_lockbox'
VERSION = 'jarvis-json-nonfinite-reader-repair-v1'
PATTERN = re.compile(rb'"|\\|-?Infinity|NaN')
DELIMITERS = b' \t\r\n,:[]{}'


def sanitize(source, destination):
    """Replace only nonstandard numeric tokens outside JSON string literals.

    No target or numeric value is interpreted. Literal strings such as the
    chemical formula "NaN" remain byte-for-byte identical. No value becomes 0.
    """
    quoted, escaped, previous, carry = False, False, None, b''
    counts = Counter()
    with tqdm(desc='Repair JSON transport syntax only', unit='B', unit_scale=True) as progress:
        while True:
            chunk = source.read(1024 * 1024)
            final = not chunk
            buffer = carry + chunk
            limit = len(buffer) if final else max(0, len(buffer) - 32)
            position, cursor, parts = 0, 0, []
            if escaped and limit:
                position, escaped = 1, False
            while position < limit:
                match = PATTERN.search(buffer, position)
                if match is None or match.start() >= limit:
                    break
                if match.end() > limit:
                    limit = match.start()
                    break
                token = match.group()
                if token == b'"':
                    quoted = not quoted
                elif token == b'\\' and quoted:
                    position = match.end() + 1
                    if match.end() == limit:
                        escaped = True
                    continue
                elif not quoted and token in (b'NaN', b'Infinity', b'-Infinity'):
                    before = buffer[match.start()-1] if match.start() else previous
                    after = buffer[match.end()] if match.end() < len(buffer) else None
                    if (before is None or before in DELIMITERS) and (after is None or after in DELIMITERS):
                        parts.extend((buffer[cursor:match.start()], b'null'))
                        cursor = match.end()
                        counts[token.decode('ascii')] += 1
                position = match.end()
            parts.append(buffer[cursor:limit])
            destination.write(b''.join(parts))
            if limit:
                previous = buffer[limit-1]
            carry = buffer[limit:]
            progress.update(limit)
            if final:
                if carry or quoted or escaped:
                    raise ValueError('Truncated/unterminated source JSON; do not invent a closing token.')
                return dict(counts)


def definition():
    path = OUT / 'reader_repair_definition.json'
    value = {'version': VERSION, 'adapter': str(Path(__file__).resolve()),
        'adapter_sha256': sha256(__file__),
        'launcher_sha256': sha256(ROOT / 'run_external_lockbox_resume.ps1'),
        'source_sha256': sha256(OUT / 'source.zip'),
        'original_source_commit_sha256': sha256(OUT / 'source_commit.json'),
        'frozen_models_sha256': sha256(OUT / 'frozen_models.json'),
        'selection_protocol_sha256': sha256(OUT / 'acquisition_protocol.json'),
        'rule': 'outside-string NaN/Infinity/-Infinity -> JSON null; finite input geometry required',
        'models_thresholds_seeds_unchanged': True, 'selection_targets_or_errors_used': False}
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Frozen reader repair source/definition changed.')
    else:
        forbidden = ['lockbox_protocol.json', 'all_predictions_frozen.json', 'labels_requested.json',
                     'labels.csv', 'evaluation_full_statistics.json', 'selection_progress.json']
        if any((OUT / name).exists() for name in forbidden):
            raise ValueError('This reader repair is only authorized before cohort selection/predictions/labels.')
        core.save(path, value)
    return value


def repaired_archive():
    definition()
    source = OUT / 'source.zip'
    target = OUT / 'reader_input.zip'
    receipt = OUT / 'reader_input_commit.json'
    if target.exists() and receipt.exists():
        old = read_json(receipt)
        if old['sha256'] != sha256(target) or old['source_sha256'] != sha256(source):
            raise ValueError('Committed reader archive changed.')
        return target
    temporary = OUT / 'reader_input.zip.tmp'
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                                                           allowZip64=True) as repaired:
        names = [n for n in original.namelist() if n.endswith('.json')]
        if len(names) != 1:
            raise ValueError('Unexpected archive members; no reader repair guessed.')
        with original.open(names[0]) as inp, repaired.open(names[0], 'w', force_zip64=True) as out:
            counts = sanitize(inp, out)
    temporary.replace(target)
    core.save(receipt, {'version': VERSION, 'sha256': sha256(target), 'source_sha256': sha256(source),
        'numeric_token_replacements': counts, 'original_archive_preserved': True,
        'finite_numbers_and_all_string_values_unchanged': True})
    return target


def check_geometry(path):
    """Quarantine malformed structural inputs, never replace atoms/coordinates."""
    with sqlite3.connect(path) as db:
        db.execute('create table if not exists reader_invalid_geometry(jid text primary key,atoms text,reason text)')
        for mid, encoded in db.execute('select jid,atoms from inputs').fetchall():
            atoms = json.loads(encoded)
            try:
                matrix = np.asarray(atoms['lattice_mat'], dtype=float)
                coordinates = np.asarray(atoms['coords'], dtype=float)
                elements = atoms['elements']
                def no_null(value):
                    return value is not None and (all(no_null(v) for v in value) if isinstance(value, list) else True)
                valid = (no_null(atoms['lattice_mat']) and no_null(atoms['coords']) and matrix.shape == (3, 3)
                    and len(elements) > 0 and coordinates.shape == (len(elements), 3)
                    and np.isfinite(matrix).all() and np.isfinite(coordinates).all()
                    and np.linalg.matrix_rank(matrix) == 3
                    and all(isinstance(e, str) and e for e in elements))
            except (KeyError, ValueError, TypeError):
                valid = False
            if not valid:
                db.execute('insert or ignore into reader_invalid_geometry values (?,?,?)',
                           (mid, encoded, 'source geometry missing/nonfinite/wrong shape; no imputation'))
                db.execute('delete from inputs where jid=?', (mid,))
        db.commit()
        rejected = dict(db.execute('select jid,reason from reader_invalid_geometry'))
        core.save(OUT / 'reader_geometry_audit.json', {'version': VERSION, 'quarantined': rejected,
            'retained': db.execute('select count(*) from inputs').fetchone()[0],
            'uses_targets_or_predictions': False})


def bind_repair():
    path = OUT / 'lockbox_protocol.json'
    if not path.exists():
        return
    value = read_json(path)
    new_files = [Path(__file__), ROOT / 'run_external_lockbox_resume.ps1',
        OUT / 'reader_repair_definition.json', OUT / 'reader_input_commit.json', OUT / 'reader_geometry_audit.json']
    wanted = {str(p.resolve()): sha256(p) for p in new_files}
    if 'reader_repair' in value:
        if value['reader_repair'] != wanted:
            raise ValueError('Bound reader repair changed after cohort selection.')
        return
    if (OUT / 'all_predictions_frozen.json').exists() or (OUT / 'labels_requested.json').exists():
        raise ValueError('Cannot amend reader provenance after prediction locking.')
    value['reader_repair'] = wanted
    value['artifacts'].update(wanted)
    core.save(path, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'predict', 'labels', 'score', 'report'))
    parser.add_argument('--helper', required=True)
    args = parser.parse_args()
    definition()
    import jarvis_external_lockbox as driver
    original_run = subprocess.run
    def run(command, *positional, **keywords):
        if (isinstance(command, (list, tuple)) and len(command) == 5 and
                Path(str(command[1])).resolve() == driver.WORKER.resolve() and command[2] == 'extract'):
            if Path(str(command[3])).resolve() != (OUT / 'source.zip').resolve():
                raise ValueError('Reader adapter only accepts the originally committed source archive.')
            replacement = list(command)
            replacement[3] = str(repaired_archive())
            result = original_run(replacement, *positional, **keywords)
            check_geometry(Path(command[4]))
            return result
        return original_run(command, *positional, **keywords)
    subprocess.run = run
    sys.argv = [str(Path(driver.__file__)), args.phase, '--helper', args.helper]
    try:
        if args.phase != 'prepare':
            bind_repair()
        driver.main()
        if args.phase == 'prepare':
            bind_repair()
        elif args.phase == 'score':
            path = OUT / 'evaluation_full_statistics.json'
            report = read_json(path)
            report['provenance']['input_reader_repair'] = {
                'definition_sha256': sha256(OUT / 'reader_repair_definition.json'),
                'transport_repair': read_json(OUT / 'reader_input_commit.json'),
                'geometry_audit': read_json(OUT / 'reader_geometry_audit.json'),
                'original_frozen_models_unchanged': True}
            core.save(path, report)
            core.save(OUT / 'external_score_commit.json', {'sha256': sha256(path)})
            core.save(OUT / 'evaluation_full_statistics.json.sha256.json', {
                'sha256': sha256(path), 'prediction_lock_sha256': sha256(OUT / 'all_predictions_frozen.json'),
                'frozen_models_sha256': sha256(OUT / 'frozen_models.json')})
    finally:
        subprocess.run = original_run


if __name__ == '__main__':
    main()
