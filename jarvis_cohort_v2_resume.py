"""Transparent input-only cohort amendment; every fitted model stays frozen.

The original fixed-count stress cohort could supply only 23 independent rows.
Before ANY predictions/labels, define stress as the 100 highest occupied-atom
inputs surviving the same strict structural audit. No threshold is selected
using predictions, losses or target volumes. Historical files are preserved.
"""
import argparse
from contextlib import closing
from pathlib import Path
import sys
import sqlite3

import pandas as pd
from textedge_router.common import ROOT, sha256, read_json
import true_lockbox_final as core

OUT = ROOT / 'results/real_research/jarvis_external_lockbox'
VERSION = 'jarvis-input-only-cohort-amendment-v2'


def amendment():
    target = OUT / 'cohort_amendment_v2.json'
    old = read_json(OUT / 'acquisition_protocol.json')
    rule = {'version': VERSION, 'adapter_sha256': sha256(__file__),
        'launcher_sha256': sha256(ROOT / 'run_external_lockbox_cohorts_v2.ps1'),
        'old_acquisition_protocol_sha256': sha256(OUT / 'acquisition_protocol.json'),
        'frozen_models_sha256': sha256(OUT / 'frozen_models.json'),
        'old_stress_minimum_atoms': old['stress_minimum_occupied_atoms'],
        'new_stress_rule': '100 largest occupied-atom inputs after the unchanged strict structural audit; descending atoms then fixed seed/ID hash',
        'new_stress_minimum_atom_count_guaranteed': False,
        'other_cohorts': 'unchanged known-composition standard and novel-composition OOD, each 100; disjoint; stress selected first',
        'model_weights_and_router_thresholds_changed': False,
        'targets_predictions_or_errors_used_for_amendment': False,
        'reason': 'Original 120 stress candidates yielded 23 independent inputs; 97 structural equivalents were excluded.',
        'old_23_description_caches_preserved': True,
        'v1_structure_registry_preserved': True,
        'selection_registry': 'separate v2 clone; reselect by descending occupied atoms using cached equivalence checks'}
    if target.exists():
        if read_json(target) != rule:
            raise ValueError('The preregistered v2 cohort definition changed.')
    else:
        forbidden = ('lockbox_protocol.json', 'inference_protocol.json', 'all_predictions_frozen.json',
                     'labels_requested.json', 'labels.csv', 'evaluation_full_statistics.json')
        if any((OUT / name).exists() for name in forbidden):
            raise ValueError('Cohort amendment is allowed only before model predictions and labels.')
        failure = read_json(OUT / 'eligibility_report.json')
        if (failure.get('status') != 'insufficient_external_cohort' or
                failure.get('cohort') != 'structural_stress' or failure.get('accepted') != 23 or
                failure.get('rejections') != {'equivalent_structure': 97}):
            raise ValueError('This narrow amendment does not match the recorded input-only eligibility stop.')
        backup = OUT / 'cohort_v1_records'
        backup.mkdir(exist_ok=True)
        for name in ('eligibility_report.json', 'selection_progress.json'):
            source = OUT / name
            dest = backup / name
            if dest.exists() and dest.read_bytes() != source.read_bytes():
                raise ValueError('The historical v1 eligibility record changed.')
            if not dest.exists():
                dest.write_bytes(source.read_bytes())
        core.save(target, rule)
    return rule


def bind():
    path = OUT / 'lockbox_protocol.json'
    if not path.exists():
        return
    protocol = read_json(path)
    files = {str(p.resolve()): sha256(p) for p in (Path(__file__),
        ROOT / 'run_external_lockbox_cohorts_v2.ps1', OUT / 'cohort_amendment_v2.json',
        OUT / 'cohort_v1_records/eligibility_report.json', OUT / 'cohort_v1_records/selection_progress.json')}
    repair_record = OUT / 'cohort_v2_sqlite_close_repair.json'
    if repair_record.exists():
        files[str(repair_record.resolve())] = sha256(repair_record)
    if 'cohort_amendment_v2' in protocol:
        if protocol['cohort_amendment_v2'] != files:
            raise ValueError('Frozen cohort-amendment provenance changed.')
        return
    if (OUT / 'all_predictions_frozen.json').exists():
        raise ValueError('Cannot amend cohort provenance after predictions.')
    protocol['cohort_amendment_v2'] = files
    protocol['artifacts'].update(files)
    protocol['source'] = dict(protocol['source'])
    protocol['source']['selection'] = read_json(OUT / 'cohort_amendment_v2.json')['new_stress_rule']
    protocol['source']['supersedes_stress_cohort_only'] = True
    core.save(path, protocol)


NOTE = ('Stres örneklemi protokol v2: Eski sabit atom eşiğiyle 120 adaydan yalnızca 23 yapı '
        'ayrık kaldığından, model tahminleri ve hedefler açılmadan stres örneklemi değiştirilmiştir. '
        'Yeni tanım, aynı katı yapı denetimini geçen atom sayısı en yüksek 100 girdidir. '
        'Bu bir örneklem tanımı değişikliğidir; donmuş router eşikleri veya model katsayıları '
        'değiştirilmemiştir. Eski yüksek-atom eşiği deneyinin birebir tekrarı olarak sunulmaz.\n\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('prepare', 'predict', 'labels', 'score', 'report'))
    p.add_argument('--helper', required=True)
    args = p.parse_args()
    amendment()
    import jarvis_external_lockbox as driver
    import jarvis_reader_resume as reader
    old_freeze = driver.freeze_acquisition
    old_references = driver._reference_registry
    old_sort = pd.DataFrame.sort_values
    calls = 0
    def freeze(*a, **kw):
        original = old_freeze(*a, **kw)
        result = dict(original)
        # Eligibility of stress candidates only; model gate policy untouched.
        result['stress_minimum_occupied_atoms'] = 0.
        return result
    def sort(frame, by, *a, **kw):
        nonlocal calls
        if isinstance(by, str) and by == 'rank' and {'material_id', 'n_atoms', 'comp'}.issubset(frame.columns):
            first = calls == 0
            calls += 1
            if first:
                return old_sort(frame, ['n_atoms', 'rank'], ascending=[False, True], kind='stable')
        return old_sort(frame, by, *a, **kw)
    def references(out, protocol, snapshot):
        # Preserve all v1 references, descriptions and comparison checkpoints.
        # A new selection needs an empty selected-owner set so its ordering is
        # actually descending atoms, not inherited from the old hash order.
        path = OUT / 'structure_audit_cohort_v2.sqlite3'
        from publication_integrity import StructureRegistry
        if not path.exists():
            original = old_references(out, protocol, snapshot)
            temporary = path.with_name(path.name + '.copy.tmp')
            try:
                print('[cache] Clone structure audit for v2; preserve all prior comparison checkpoints.', flush=True)
                # Connection.__exit__ commits/rolls back but does not close.
                # Explicit closing releases the Windows file handle and flushes
                # SQLite journal/WAL state BEFORE replacing the temporary file.
                with closing(sqlite3.connect(temporary)) as db:
                    original.db.backup(db)
                    db.execute("delete from structures where owner like 'external_jarvis:%'")
                    db.commit()
            finally:
                original.close()
            temporary.replace(path)
        return StructureRegistry(path)
    if args.phase == 'prepare':
        driver.freeze_acquisition = freeze
        driver._reference_registry = references
        pd.DataFrame.sort_values = sort
    else:
        bind()
    sys.argv = [str(ROOT / 'jarvis_reader_resume.py'), args.phase, '--helper', args.helper]
    try:
        reader.main()
        if args.phase == 'prepare':
            bind()
        elif args.phase == 'score':
            path = OUT / 'evaluation_full_statistics.json'
            result = read_json(path)
            result['provenance']['input_only_cohort_amendment_v2'] = read_json(OUT / 'cohort_amendment_v2.json')
            inputs = core.table(OUT / 'cohorts/structural_stress/structure_audit_inputs.csv')
            from physics_volume_features import cell_metadata
            counts = [cell_metadata(r.formula, r.cif_structure, r.description)['n_atoms'] for r in inputs.itertuples()]
            result['provenance']['stress_occupied_atom_range'] = [min(counts), max(counts)]
            core.save(path, result)
            core.save(OUT / 'external_score_commit.json', {'sha256': sha256(path)})
            core.save(OUT / 'evaluation_full_statistics.json.sha256.json', {
                'sha256': sha256(path), 'prediction_lock_sha256': sha256(OUT / 'all_predictions_frozen.json'),
                'frozen_models_sha256': sha256(OUT / 'frozen_models.json')})
        elif args.phase == 'report':
            for path in (OUT / 'JARVIS_EXTERNAL_REPORT.md', ROOT / 'FRIDAY_ADVISOR_REPORT.md'):
                text = path.read_text(encoding='utf-8')
                anchor = '## 5. Tamamlanmış Bağımsız Dış Kaynak Doğrulaması — JARVIS-DFT\n\n'
                if anchor not in text:
                    raise ValueError('Report anchor missing; cohort amendment must not be omitted.')
                if NOTE not in text:
                    path.write_text(text.replace(anchor, anchor + NOTE, 1), encoding='utf-8')
            note_path = OUT / 'jarvis_cohort_v2_note.tex'
            note_path.write_text(
                '\\par\\smallskip\\noindent Stress cohort v2: the 100 largest occupied-atom inputs '
                'surviving the unchanged structure-overlap audit; no fixed minimum of 64 atoms is claimed. '
                'This input-only amendment preceded model predictions and labels; model parameters and router thresholds remained frozen.\n',
                encoding='utf-8')
            bundle = OUT / 'jarvis_tables.tex'
            text = bundle.read_text(encoding='utf-8')
            inclusion = '\\input{jarvis_cohort_v2_note.tex}'
            if inclusion not in text:
                bundle.write_text(text + '\n' + inclusion + '\n', encoding='utf-8')
    finally:
        driver.freeze_acquisition = old_freeze
        driver._reference_registry = old_references
        pd.DataFrame.sort_values = old_sort


if __name__ == '__main__':
    main()
