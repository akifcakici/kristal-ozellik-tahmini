"""Finish the frozen directness study on the full eligible inventory.

The original screening receipt and 1,600-input protocol are retained. This
amendment uses only the input ledger and is bound into the prediction context.
"""
import argparse
from contextlib import closing, nullcontext
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
import time

from filelock import FileLock
from threadpoolctl import threadpool_limits

from overnight_confirmation_guard import keep_awake
from . import confirmation as study
from v9_pure_equal_router.common import key, read, save, sha, verify


def registered_runtime():
    out = study.OUT
    verify(read(out/'registration.json')['artifacts'])
    state = read(out/'protocol.json')
    verify(state['pins'])
    current = study.alignment.completed.band.version_snapshot()
    original = state['environment']
    if current != original:
        parity = read(out/'python_patch_parity.json')
        if (original['python'] != '3.12.14' or current != {**original, 'python': '3.12.16'}
                or parity['runtime'] != current or parity['cached_rows'] != 8
                or not all(0 <= parity[k] <= 1e-6 for k in ('llmprop_max_difference', 'graph_max_difference'))):
            raise ValueError('Runtime differs from the tested Python patch update.')
        packet = study.prior.OUT/'inference/final.npz'
        expected = read(study.prior.OUT/'final_prediction_lock.json')['artifacts'][str(packet)]
        if parity['cached_packet_sha256'] != expected or sha(packet) != expected:
            raise ValueError('Runtime parity reference differs from the prior prediction lock.')
    return state


def prepare_cohort():
    out = study.OUT
    cohort_path = out/'cohorts_blind.json'
    amendment_path = out/'inventory_exhaustion_amendment.json'
    if cohort_path.exists():
        amendment = read(amendment_path)
        if read(cohort_path)['amendment_sha256'] != sha(amendment_path):
            raise ValueError('Inventory amendment differs from the locked cohort.')
        verify(amendment['pins'])
        return amendment

    study.unopened()
    if (out/'prediction_lock.json').exists() or (out/'predictions.npz').exists():
        raise ValueError('Amendment must precede predictions.')
    state = study.registered()
    order = read(out/'candidate_plan.json')['ordered_paths']
    status = read(out/'input_screen_status.json')
    if status['inventory_exhausted'] is not True or status['completed'] is not False or status['target_access'] is not False:
        raise ValueError('An exhausted, label-blind inventory is required.')
    marker_path = out/'input_screen_started.json'
    marker = read(marker_path)
    if marker['target_access'] is not False or marker['registration_sha256'] != sha(out/'registration.json'):
        raise ValueError('Screening receipt does not match the registration.')
    verify(marker['reference_sha256'])
    ledger = out/'input_checkpoints.sqlite3'
    audit = out/'structure_audit.sqlite3'
    for path in (ledger, audit):
        study.archive.require_standalone_archive(path)
    with closing(study.archive.read_archive(ledger)) as db:
        decisions = [(entry, json.loads(raw)) for entry, raw in db.execute('select entry,data from decisions order by rowid')]
    if [entry for entry, _ in decisions] != order or status['checked'] != len(order):
        raise ValueError('Screening ledger must cover the entire registered inventory in order.')
    rows = [row for entry, row in decisions if row['accepted'] is True]
    if len(rows) != status['accepted'] or not 0 < len(rows) < state['sample_size_inputs']:
        raise ValueError('Screening receipt and eligible count disagree.')
    for entry, row in decisions:
        if row['accepted'] and (row['entry'] != entry or row['masked_sha256'] != hashlib.sha256(row['packet']['masked_description'].encode()).hexdigest()):
            raise ValueError('Accepted input differs from its ledger entry.')

    runtime = study.alignment.completed.band.version_snapshot()
    files = [Path(__file__).resolve(), ledger, audit, marker_path, out/'input_screen_status.json',
             out/'registration.json', out/'protocol.json']
    if runtime != state['environment']:
        files.append(out/'python_patch_parity.json')
    amendment = {'original_sample_size': state['sample_size_inputs'], 'actual_sample_size': len(rows),
                 'candidates_checked': len(order), 'new_targets_accessed': False,
                 'runtime': runtime,
                 'rule': 'Use every eligible input from the exhausted registered inventory, in ledger order. No model, metric, class rule or decision threshold changes.',
                 'pins': {str(p): sha(p) for p in files}}
    if amendment_path.exists():
        if read(amendment_path) != amendment:
            raise ValueError('Incomplete amendment record differs.')
    else:
        save(amendment_path, amendment)
    cohorts = {'final': rows}
    save(cohort_path, {'cohorts': cohorts, 'cohorts_key': key(cohorts), 'screening_sha256': sha(marker_path),
                       'amendment_sha256': sha(amendment_path)})
    print(f"[inputs locked] {len(rows)} of {state['sample_size_inputs']} planned; all {len(order)} candidates screened.", flush=True)
    return amendment


def run(phase):
    amendment = prepare_cohort()
    if amendment['runtime'] != study.alignment.completed.band.version_snapshot():
        raise ValueError('Runtime changed after the inventory amendment.')
    original_report = study.write_report

    def amended_report(evaluation):
        evaluation['inventory_amendment'] = {k: amendment[k] for k in ('original_sample_size', 'actual_sample_size', 'candidates_checked')}
        evaluation['inventory_amendment']['sha256'] = sha(study.OUT/'inventory_exhaustion_amendment.json')
        save(study.OUT/'evaluation.json', evaluation)
        path = original_report(evaluation)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f"\nİlk hedef {amendment['original_sample_size']} girdiydi. Kayıtlı {amendment['candidates_checked']} adayın "
                         f"tamamı tarandı ve bulunan {amendment['actual_sample_size']} uygun kristalin tamamı, hedef etiketleri açılmadan önce değerlendirmeye alındı. "
                         "Doğrudan/dolaylı ölçütlerinin örnek sayısı, pozitif band aralığı ve açık sınıf etiketi koşullarını karşılayan alt kümeye aittir.\n")
        return path

    with patch.object(study, 'COUNT', amendment['actual_sample_size']), patch.object(study, 'write_report', amended_report):
        study.cohort()
        if phase == 'prepare':
            return
        if phase == 'status':
            study.status()
            return
        study.predict()
        for attempt in range(11):
            try:
                study.score()
                return
            except study.archive.ArchiveUnavailable:
                if attempt == 10:
                    raise
                delay = min(60*(attempt+1), 300)
                print(f'[transport paused] Retry {attempt+1}/10 in {delay}s; checkpoints retained.', flush=True)
                time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'all', 'status'))
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    awake = keep_awake() if args.phase == 'all' else nullcontext()
    with FileLock(str(study.OUT/'run.lock'), timeout=0), threadpool_limits(limits=4), awake, patch.object(study, 'registered', registered_runtime):
        run(args.phase)


if __name__ == '__main__':
    main()
