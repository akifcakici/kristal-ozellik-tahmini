"""New-source, frozen volume evaluation. Never tune on the external outcomes."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm
from filelock import FileLock
from threadpoolctl import threadpool_limits
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

import true_lockbox_final as core
from true_lockbox_acquisition import freeze_acquisition, _reference_registry
from true_lockbox_predict import predict_lockbox
from physics_volume_features import cell_metadata
from publication_integrity import composition_key, target_text_present, MATCH_SETTINGS
from textedge_router.common import ROOT, read_json, sha256
from true_lockbox_report import _md, _latex, _metric_ci

OUT = ROOT / 'results/real_research/jarvis_external_lockbox'
WORKER = ROOT / 'jarvis_lockbox_worker.py'
FILE_ID = 38521619
META = 'https://api.figshare.com/v2/articles/6815699/versions/10'
RELEASE = 'JARVIS-DFT:dft_3d:file-38521619'


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Frozen external definition changed: ' + str(path))
    else:
        core.save(path, value)
    return value


def download(out):
    meta_path = out / 'figshare_metadata.json'
    if not meta_path.exists():
        response = requests.get(META, timeout=90)
        response.raise_for_status()
        core.save(meta_path, response.json())
    files = [f for f in read_json(meta_path)['files'] if int(f['id']) == FILE_ID]
    if len(files) != 1:
        raise ValueError('Official pinned JARVIS file not found in source metadata.')
    info = files[0]
    path = out / 'source.zip'
    if not path.exists():
        partial = out / 'source.zip.part'
        start = partial.stat().st_size if partial.exists() else 0
        with requests.get(info['download_url'], headers={'Range': 'bytes=' + str(start) + '-'} if start else {},
                          stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            append = start > 0 and response.status_code == 206
            with partial.open('ab' if append else 'wb') as stream, tqdm(total=int(info['size']),
                    initial=start if append else 0, unit='B', unit_scale=True, desc='Official JARVIS source') as progress:
                for block in response.iter_content(1024 * 1024):
                    if block:
                        stream.write(block)
                        progress.update(len(block))
        partial.replace(path)
    if path.stat().st_size != int(info['size']):
        raise ValueError('Source download length mismatch; retain partial work.')
    md5 = hashlib.md5()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            md5.update(block)
    expected = info.get('computed_md5') or info.get('supplied_md5')
    if not expected or md5.hexdigest() != expected:
        raise ValueError('Official source checksum mismatch.')
    freeze(out / 'source_commit.json', {'file_id': FILE_ID, 'metadata_sha256': sha256(meta_path),
        'archive_sha256': sha256(path), 'md5': expected, 'release': RELEASE})
    return path


def prepare(out, helper):
    frozen = core.frozen_models(out)
    # Extend only this NEW experiment manifest, before any download or selection.
    extra = {str(p.resolve()): sha256(p) for p in (Path(__file__), WORKER, ROOT / 'run_external_lockbox_final.ps1')}
    marker = out / 'external_definition.json'
    versions = json.loads(subprocess.check_output([str(helper), str(WORKER), 'versions'], text=True))
    definition = {'source': RELEASE, 'metadata_url': META, 'file_id': FILE_ID, 'code': extra,
        'helper_versions': versions, 'seed': 731, 'cohort_sizes': {c: 100 for c in core.COHORTS},
        'labels': 'determinant of unmodified source relaxed input-cell lattice, only after prediction lock',
        'selection': 'formula + occupied atoms only; train threshold unchanged; no supercells',
        'overlap_audit': 'scale-invariant structure matching against all auditable previous structures',
        'source_archive': 'bulk contains outcomes; ingestion projects jid and atoms only; outcomes not selected or used',
        'description': 'real local Robocrystallographer; separate frozen dependency environment'}
    freeze(marker, definition)
    if not all(frozen['artifacts'].get(k) == v for k, v in extra.items()):
        if (out / 'acquisition_protocol.json').exists():
            raise ValueError('New source implementation was not frozen before acquisition.')
        frozen['artifacts'].update(extra)
        core.save(out / 'frozen_models.json', frozen)
    protocol = freeze_acquisition(ROOT, out, frozen['artifacts'])
    if (out / 'lockbox_protocol.json').exists():
        return core.input_protocol(out)
    archive = download(out)
    subprocess.run([str(helper), str(WORKER), 'extract', str(archive), str(out / 'source_inputs.sqlite3')], check=True)
    snapshot = read_json(out / 'seen_ids.json')
    seen = set(snapshot['seen_ids'])
    comps = read_json(out / 'development_compositions.json')
    known, development = set(comps['train']), set(comps['train_and_development'])
    candidates, atoms_map = [], {}
    with sqlite3.connect(out / 'source_inputs.sqlite3') as db:
        for jid, encoded in db.execute('select jid,atoms from inputs'):
            if jid in seen:
                continue
            atoms = json.loads(encoded)
            try:
                structure = Structure(atoms['lattice_mat'], atoms['elements'], atoms['coords'],
                    coords_are_cartesian=atoms.get('cartesian', False))
                formula = structure.composition.reduced_formula
                comp = composition_key(formula)
                n = float(structure.composition.num_atoms)
            except (ValueError, KeyError, TypeError):
                continue
            candidates.append({'material_id': jid, 'formula': formula, 'comp': comp, 'n_atoms': n})
            atoms_map[jid] = atoms
    frame = pd.DataFrame(candidates)
    if frame.empty:
        raise ValueError('No new JARVIS input structures survived source validation.')
    definitions = {'structural_stress': frame.n_atoms >= protocol['stress_minimum_occupied_atoms'],
        'composition_ood': ~frame.comp.isin(development), 'standard': frame.comp.isin(known)}
    registry = _reference_registry(out, protocol, snapshot)
    try:
        try:
            from pymatgen.core.structure_matcher import StructureMatcher, ElementComparator
        except ImportError:
            from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
        registry.matcher = StructureMatcher(**{**MATCH_SETTINGS, 'scale': True}, comparator=ElementComparator())
        registry.settings = json.dumps({**MATCH_SETTINGS, 'scale': True, 'comparator': 'ElementComparator'}, sort_keys=True)
        used, selected, reject = set(), {}, Counter()
        for cohort in protocol['priority']:
            owner = 'external_jarvis:' + cohort
            saved = list(registry.db.execute('select mid,cif from structures where owner=?', (owner,)))
            ids = sorted([r[0] for r in saved], key=lambda mid: core.digest([731, cohort, mid]))
            used.update(ids)
            subset = frame.loc[definitions[cohort]].copy()
            subset['rank'] = subset.material_id.map(lambda mid: core.digest([731, cohort, mid]))
            for record in tqdm(subset.sort_values('rank').itertuples(index=False), total=len(subset), desc='External input audit ' + cohort):
                if len(ids) == 100:
                    break
                mid = record.material_id
                if mid in used:
                    continue
                atoms = atoms_map[mid]
                structure = Structure(atoms['lattice_mat'], atoms['elements'], atoms['coords'],
                    coords_are_cartesian=atoms.get('cartesian', False))
                cif = '\n'.join(l for l in str(CifWriter(structure, symprec=None)).splitlines()
                                if not l.lstrip().startswith('_cell_volume')) + '\n'
                meta = cell_metadata(record.formula, cif, '')
                if not meta['valid']:
                    reject['cell_metadata'] += 1
                    continue
                row = SimpleNamespace(material_id=mid, formula=record.formula, cif_structure=cif,
                    description='Structure fingerprint ' + core.digest(atoms))
                passed, reason, _ = registry.accept(row)
                if not passed:
                    reject[reason] += 1
                    continue
                desc_dir = out / 'descriptions'
                desc_dir.mkdir(exist_ok=True)
                atom_path, text_path = desc_dir / (mid + '.atoms.json'), desc_dir / (mid + '.json')
                error_path = desc_dir / (mid + '.error.json')
                if error_path.exists():
                    reject['description_unavailable'] += 1
                    continue
                if not text_path.exists():
                    core.save(atom_path, atoms)
                    try:
                        subprocess.run([str(helper), str(WORKER), 'describe', str(atom_path), str(text_path)],
                                       check=True, timeout=240, capture_output=True)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                        core.save(error_path, {'error': str(error), 'input_sha256': sha256(atom_path)})
                        reject['description_unavailable'] += 1
                        continue
                description = read_json(text_path)['description']
                if not isinstance(description, str) or len(description.strip()) < 80 or target_text_present(description):
                    reject['description_quality'] += 1
                    continue
                row.description = description.strip()
                passed, reason, _ = registry.accept(row)
                if not passed:
                    reject[reason] += 1
                    continue
                registry.add_row(row, owner)
                registry.db.commit()
                core.save(desc_dir / (mid + '.input.json'), vars(row))
                ids.append(mid)
                used.add(mid)
            selected[cohort] = ids
            core.save(out / 'selection_progress.json', {'selected': selected, 'rejections': dict(reject)})
            if len(ids) != 100:
                core.save(out / 'eligibility_report.json', {'status': 'insufficient_external_cohort',
                    'cohort': cohort, 'accepted': len(ids), 'rejections': dict(reject), 'no_labels_used': True})
                raise ValueError('Source does not provide the predeclared 100 eligible ' + cohort + ' rows; no silent replacement.')
        artifacts, cohort_info, all_rows = {}, {}, []
        for cohort, ids in selected.items():
            rows = pd.DataFrame([read_json(out / 'descriptions' / (mid + '.input.json')) for mid in ids])
            directory = out / 'cohorts' / cohort
            directory.mkdir(parents=True, exist_ok=True)
            blind, audit = directory / (cohort + '_blind.csv'), directory / 'structure_audit_inputs.csv'
            rows[['material_id', 'formula', 'description']].to_csv(blind, index=False)
            rows[['material_id', 'formula', 'description', 'cif_structure']].to_csv(audit, index=False)
            artifacts.update({str(p.resolve()): sha256(p) for p in (blind, audit)})
            cohort_info[cohort] = {'rows': 100, 'blind_path': str(blind), 'structure_inputs_path': str(audit)}
            rows['cohort'] = cohort
            all_rows.append(rows)
            for mid in ids:
                geometry = out / 'descriptions' / (mid + '.atoms.json')
                artifacts[str(geometry.resolve())] = sha256(geometry)
        pd.concat(all_rows).to_csv(out / 'inputs.csv', index=False)
        assert len(used) == 300 and not used & seen
        core.save(out / 'inclusion_audit.json', {'ids': selected, 'scale_invariant_structure_audit': True,
            'prior_id_overlap': 0, 'target_used': False, 'rejections': dict(reject)})
        for p in (out / 'inputs.csv', marker, out / 'source_commit.json', out / 'inclusion_audit.json',
                  out / 'seen_ids.json', out / 'acquisition_protocol.json'):
            artifacts[str(p.resolve())] = sha256(p)
        core.save(out / 'lockbox_protocol.json', {'status': 'inputs_frozen', 'release': RELEASE, 'rows': 300,
            'cohorts': cohort_info, 'artifacts': artifacts, 'strict_prior_seen_id_overlap': 0,
            'structure_audit_passed': True, 'source': definition})
    finally:
        registry.close()
    return core.input_protocol(out)


def labels(out):
    lock_path = out / 'all_predictions_frozen.json'
    lock = read_json(lock_path)
    core.verify(lock['artifacts'])
    if lock.get('all_four_models_frozen_before_labels') is not True:
        raise ValueError('All four models must be frozen before reference-volume calculation.')
    core.input_protocol(out)
    freeze(out / 'labels_requested.json', {'prediction_lock_sha256': sha256(lock_path), 'source': RELEASE})
    rows = core.table(out / 'inputs.csv')
    if len(rows) != 300:
        raise ValueError('Expected exactly 300 selected IDs.')
    records = []
    for mid in rows.material_id:
        geometry = out / 'descriptions' / (mid + '.atoms.json')
        committed = read_json(out / 'lockbox_protocol.json')['artifacts']
        if committed.get(str(geometry.resolve())) != sha256(geometry):
            raise ValueError('Selected source geometry changed after input selection.')
        atoms = read_json(geometry)
        volume = float(abs(np.linalg.det(np.asarray(atoms['lattice_mat'], float))))
        records.append({'material_id': mid, 'volume': volume})
    path = out / 'labels.csv'
    if path.exists():
        committed = read_json(out / 'labels_manifest.json')
        if committed['sha256'] != sha256(path) or committed['prediction_lock_sha256'] != sha256(lock_path):
            raise ValueError('Committed external references changed.')
        return
    pd.DataFrame(records).to_csv(path, index=False)
    core.save(out / 'labels_manifest.json', {'sha256': sha256(path), 'release': RELEASE,
        'prediction_lock_sha256': sha256(lock_path), 'definition': 'absolute determinant of unmodified JARVIS relaxed input-cell lattice (angstrom^3)'})


def render(report, out):
    metrics, comparisons, ci, ci_rows = [], [], [], []
    for cohort, result in report['cohorts'].items():
        for method, values in result['properties']['volume'].items():
            metrics.append([cohort, method, 100, *[f'{values[k]:.5f}' for k in ('MAE', 'RMSE', 'R2', 'MedAE')]])
            for metric in ('MAE', 'RMSE', 'R2', 'MedAE'):
                ci_rows.append([cohort, method, metric, f'{values[metric]:.5f}', _metric_ci(result, method, metric)])
        for name, stat in result['statistics'].items():
            test = stat['primary_cluster_paired_tests']
            comparisons.append([cohort, name, f'{stat["gain_percent"]:.3f}', stat['gain_percent_ci95'],
                                test.get('wilcoxon_p_holm'), test.get('paired_t_p_holm')])
            ci.append([cohort, name, stat['metric_ci95'], stat['baseline_metric_ci95'], stat['improvement_ci95']])
    mh = ['Cohort', 'Model', 'N', 'MAE Å³', 'RMSE Å³', 'R²', 'MedAE Å³']
    th = ['Cohort', 'Contrast', 'Gain %', 'Gain CI95 %', 'Wilcoxon Holm p', 'Paired-t Holm p']
    note = ('Gerçek JARVIS-DFT dış kaynak, 300 kristal; dört model donmuştur. '
        'Hedef, değiştirilmemiş kaynak gevşetilmiş hücre matrisinin determinantıdır; deneysel hacim değildir. '
        'Toplu kaynak arşivi hedefler içerir; seçim yalnızca jid/atoms alanlarının ayrı projeksiyonunu kullanmıştır. '
        'Hedef hacim hesaplaması bütün tahminler kilitlendikten sonra yapılmıştır. '
        'CIF geometrisinden hacim hesaplanabilse de bu determinant modellerin girdisi değildir. '
        'Açıklamalar gerçek Robocrystallographer ile yerelde üretilmiştir; üretici ve DFT kaynağı değişimi dağılım kaymasıdır. '
        'Eski MP çalışması keşifsel kalır. N=100/rejim ve bilinmeyen ön eğitim maruziyeti sınırlamaları sürer. '
        'CI95 bileşim-grubu bootstrap (2000), noktasal; mutlak hata farkları için 24-test Holm ailesi. '
        'Olumsuz/anlamsız sonuçlar gizlenmez ve bu kümede yeni ayar yapılmaz.')
    section = '## 5. Tamamlanmış Bağımsız Dış Kaynak Doğrulaması — JARVIS-DFT\n\n' + note + '\n\n'
    section += _md(mh, metrics) + '\n\n' + _md(th, comparisons) + '\n\n'
    ch = ['Cohort', 'Model', 'Metric', 'Estimate', 'CI95']
    section += '### Tüm hacim metriklerinin CI95 kayıtları\n\n' + _md(ch, ci_rows) + '\n\n'
    section += '### Donmuş protokol ve kaynak izleri\n\n```json\n' + json.dumps(report['provenance'], indent=2) + '\n```\n\n'
    (out / 'JARVIS_EXTERNAL_REPORT.md').write_text(section, encoding='utf-8')
    table_names = []
    for filename, headers, values in [('jarvis_metrics.tex', mh, metrics), ('jarvis_comparisons.tex', th, comparisons),
                                      ('jarvis_ci95.tex', ch, ci_rows)]:
        (out / filename).write_text(_latex(headers, values, 'Frozen JARVIS-DFT external volume evaluation', 'tab:' + filename[:-4]), encoding='utf-8')
        table_names.append(filename)
    (out / 'jarvis_tables.tex').write_text('\n'.join('\\input{' + name + '}' for name in table_names), encoding='utf-8')
    (out / 'jarvis_ci95.json').write_text(json.dumps(ci, indent=2), encoding='utf-8')
    root_report = ROOT / 'FRIDAY_ADVISOR_REPORT.md'
    original = root_report.read_bytes()
    backup = out / ('FRIDAY.before_jarvis.' + hashlib.sha256(original).hexdigest()[:12] + '.md')
    if not backup.exists():
        backup.write_bytes(original)
    previous = original.decode('utf-8')
    match = re.search(r'(?ms)^## 5\..*?(?=^## 6\.|\Z)', previous)
    if not match:
        raise ValueError('Advisor Section 5 missing; independent report retained.')
    root_report.write_bytes((previous[:match.start()] + section + previous[match.end():]).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'predict', 'labels', 'score', 'report'))
    parser.add_argument('--helper', type=Path, required=True)
    args = parser.parse_args()
    out = core.safe_output(OUT)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        if args.phase == 'prepare':
            prepare(out, args.helper)
        else:
            frozen = core.frozen_models(out)
            definition = read_json(out / 'external_definition.json')
            core.verify(definition['code'])
            if args.phase == 'predict':
                predict_lockbox(out, core.input_protocol(out), frozen)
            elif args.phase == 'labels':
                labels(out)
            elif args.phase == 'score':
                report = core.score(out, frozen)
                report['lockbox']['scope'] = 'New JARVIS-DFT source, audited local structure/ID independence'
                report['lockbox']['labels_acquired_after_all_model_predictions'] = 'reference volume calculated after locks; bulk archive downloaded earlier'
                report['provenance']['source_reference'] = 'https://doi.org/10.6084/m9.figshare.6815699'
                report['provenance']['source_commit'] = read_json(out / 'source_commit.json')
                report['provenance']['target'] = 'Determinant of source relaxed lattice, not experimental measurement'
                core.save(out / 'evaluation_full_statistics.json', report)
                core.save(out / 'external_score_commit.json', {'sha256': sha256(out / 'evaluation_full_statistics.json')})
                core.save(out / 'evaluation_full_statistics.json.sha256.json', {
                    'sha256': sha256(out / 'evaluation_full_statistics.json'),
                    'prediction_lock_sha256': sha256(out / 'all_predictions_frozen.json'),
                    'frozen_models_sha256': sha256(out / 'frozen_models.json')})
            else:
                path = out / 'evaluation_full_statistics.json'
                if read_json(out / 'external_score_commit.json')['sha256'] != sha256(path):
                    raise ValueError('External score checksum changed.')
                core.verify(read_json(out / 'all_predictions_frozen.json')['artifacts'])
                render(read_json(path), out)
                print('[complete]', ROOT / 'FRIDAY_ADVISOR_REPORT.md', flush=True)


if __name__ == '__main__':
    main()
