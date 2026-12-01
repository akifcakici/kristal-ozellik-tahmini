"""Input-only, quota-stopped JARVIS cohort preparation; no work on import.

The caller holds both the new run lock and the old run lock. All expensive
operations below are performed only when the human starts the saved pipeline.
Historical model, data, description and structure-audit files stay read-only.
"""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import shutil
import sqlite3
import subprocess
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifWriter

from physics_volume_features import cell_metadata
from publication_integrity import (StructureRegistry, MATCH_SETTINGS, composition_key,
    target_text_present, text_key)
from textedge_router.common import ROOT, read_json, sha256


VERSION = 'jarvis-quota-selection-v1'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
PRIORITY = ('structural_stress', 'composition_ood', 'standard')
QUOTA = 200
SEED = 731
INPUTS = ('material_id', 'formula', 'description', 'cif_structure')
MATCH = {**MATCH_SETTINGS, 'scale': True, 'comparator': 'ElementComparator'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode('utf-8')).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        allow_nan=False, default=str), encoding='utf-8')
    temporary.replace(path)
    return value


def verify(files):
    for name, expected in files.items():
        if not Path(name).is_file() or sha256(name) != expected:
            raise ValueError('Frozen quota input changed: ' + name)


def frozen_json(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError('Frozen quota protocol changed: ' + str(path))
    else:
        save(path, value)


def copy_verified(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise ValueError('New input cache differs from its original: ' + str(target))
        return
    temporary = target.with_name(target.name + '.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(target)


class QuotaRegistry(StructureRegistry):
    """Same bidirectional matcher, faster exact lookup and unique CIF references.

    Deduplication only removes repeated comparisons to the SAME normalized CIF.
    All original rows remain in the cloned registry. Any recorded reference
    parse error still fails closed. Rejection witnesses must still exist.
    """
    def __init__(self, path):
        super().__init__(path)
        try:
            from pymatgen.core.structure_matcher import StructureMatcher, ElementComparator
        except ImportError:
            from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
        self.matcher = StructureMatcher(**{k: v for k, v in MATCH.items() if k != 'comparator'},
                                        comparator=ElementComparator())
        self.settings = json.dumps(MATCH, sort_keys=True)
        self.db.execute('create index if not exists quota_mid_lookup on structures(mid)')
        self.db.execute('create index if not exists quota_cif_comp on structures(comp,cif_hash)')
        self.db.execute('create index if not exists quota_positive_pair on comparisons(a,settings,result)')
        self.db.commit()
        self.pairs_computed = 0
        self.pairs_cached = 0
        self.last_witness = None

    def has_witness(self, cif_hash):
        return bool(cif_hash and self.db.execute(
            'select 1 from structures where cif_hash=? limit 1', (cif_hash,)).fetchone())

    def accept(self, row):
        self.last_witness = None
        comp, desc, ch = composition_key(row.formula), text_key(row.description), text_key(row.cif_structure)
        for column, value in (('mid', str(row.material_id)), ('desc_hash', desc), ('cif_hash', ch)):
            duplicate = self.db.execute('select mid,cif_hash from structures where ' + column + '=? limit 1', (value,)).fetchone()
            if duplicate:
                self.last_witness = duplicate[1]
                return False, 'id_or_exact_input_duplicate', duplicate[0]
        if target_text_present(row.description):
            return False, 'explicit_target_in_description', None
        # A true cached comparison is a complete rejection proof, provided the
        # exact witness structure is still present in this monotonic registry.
        witness = self.db.execute('''select s.mid,s.cif_hash from comparisons c
            join structures s on s.cif_hash=c.b
            where c.a=? and c.settings=? and c.result=1 limit 1''', (ch, self.settings)).fetchone()
        if witness:
            self.pairs_cached += 1
            self.last_witness = witness[1]
            return False, 'equivalent_structure', witness[0]
        try:
            query = self._parse(row.cif_structure)
        except Exception as error:
            return False, 'candidate_structure_unreadable:' + type(error).__name__, None
        actual = ''.join(str(e) + str(n) for e, n in query.composition.get_el_amt_dict().items())
        if composition_key(actual) != comp:
            return False, 'formula_structure_mismatch', None
        # MIN(parsed) selects one real parsed representation. MAX(error) keeps
        # the original fail-closed behavior if ANY duplicate reference failed.
        refs = self.db.execute('''select min(mid),cif_hash,min(cif),min(parsed),max(error)
            from structures where comp=? group by cif_hash order by cif_hash''', (comp,)).fetchall()
        for mid, other_hash, cif, parsed, error in refs:
            if error:
                self.last_witness = other_hash
                return False, 'reference_structure_unreadable', mid
            cached = self.db.execute('select result from comparisons where a=? and b=? and settings=?',
                                     (ch, other_hash, self.settings)).fetchone()
            if cached:
                self.pairs_cached += 1
                if cached[0]:
                    self.last_witness = other_hash
                    return False, 'equivalent_structure', mid
                continue
            try:
                reference = Structure.from_dict(json.loads(parsed)) if parsed else self._parse(cif)
                if not parsed:
                    self.db.execute('update structures set parsed=? where cif_hash=? and parsed is null',
                                    (json.dumps(reference.as_dict()), other_hash))
                match = bool(self.matcher.fit(query, reference) or self.matcher.fit(reference, query))
                self.pairs_computed += 1
            except Exception as exc:
                self.db.execute('update structures set error=? where cif_hash=?',
                                (type(exc).__name__, other_hash))
                self.db.commit()
                self.last_witness = other_hash
                return False, 'unresolved_structure_comparison', mid
            self.db.execute('insert or replace into comparisons values (?,?,?,?)',
                            (ch, other_hash, self.settings, int(match)))
            if match:
                self.last_witness = other_hash
                return False, 'equivalent_structure', mid
        return True, 'accepted', None


def clone_registry(output, prior):
    target = output / 'structure_audit_quota.sqlite3'
    if target.exists():
        return QuotaRegistry(target)
    choices = [prior / 'structure_audit_cohort_v2.sqlite3', prior / 'structure_audit.sqlite3']
    source = next((p for p in choices if p.is_file()), None)
    if source is None:
        raise FileNotFoundError('No previous structure-audit checkpoint was found; do not silently rebuild it.')
    temporary = target.with_name(target.name + '.copy.tmp')
    print('[cache] Snapshot existing structure references/comparisons; original database is read-only.', flush=True)
    with closing(sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True)) as old:
        with closing(sqlite3.connect(temporary)) as new:
            old.backup(new)
            new.commit()
    temporary.replace(target)
    save(output / 'structure_checkpoint_origin.json', {
        'source': str(source.resolve()), 'source_opened_read_only': True,
        'copied_at_utc': datetime.now(timezone.utc).isoformat(),
        'selected_rows_and_comparison_cache_preserved': True})
    return QuotaRegistry(target)


def candidate_catalog(db, source, context, known, development, seen):
    db.executescript('''create table if not exists catalog(mid text primary key,formula text,comp text,
        n_atoms real,input_hash text,rank_standard text,rank_ood text,rank_stress text);
        create table if not exists catalog_meta(signature text primary key,complete integer);
        create table if not exists known_compositions(comp text primary key);
        create table if not exists development_compositions(comp text primary key);
        create table if not exists decisions(cohort text,mid text,input_hash text,context text,
            reason text,witness text,other_mid text,primary key(cohort,mid));
        create table if not exists selected(cohort text,mid text,position integer,input_hash text,
            primary key(cohort,mid));''')
    old = db.execute('select signature,complete from catalog_meta').fetchone()
    if old and old[0] != context:
        raise ValueError('Candidate catalog input definition changed.')
    if old and old[1]:
        print('[cache] Cheap formula/atom-count catalog restored; no structure matching.', flush=True)
        return
    db.executemany('insert or ignore into known_compositions values (?)', ((v,) for v in known))
    db.executemany('insert or ignore into development_compositions values (?)', ((v,) for v in development))
    db.execute('insert or ignore into catalog_meta values (?,0)', (context,))
    total = source.execute('select count(*) from inputs').fetchone()[0]
    for i, (mid, encoded) in enumerate(tqdm(source.execute('select jid,atoms from inputs order by jid'),
            total=total, desc='Input-only formula/count catalog (no matcher)', unit='input')):
        if mid in seen:
            continue
        atoms = json.loads(encoded)
        try:
            elements = atoms['elements']
            if not elements:
                continue
            formula = Composition(Counter(elements)).reduced_formula
            comp = composition_key(formula)
            count = float(len(elements))
        except (ValueError, TypeError, KeyError):
            continue
        db.execute('insert or ignore into catalog values (?,?,?,?,?,?,?,?)',
            (mid, formula, comp, count, digest(atoms), digest([SEED, 'standard', mid]),
             digest([SEED, 'composition_ood', mid]), digest([SEED, 'structural_stress', mid])))
        if (i + 1) % 1000 == 0:
            db.commit()
    db.execute('update catalog_meta set complete=1 where signature=?', (context,))
    db.commit()


def raw_atoms(source, mid):
    row = source.execute('select atoms from inputs where jid=?', (mid,)).fetchone()
    if row is None:
        raise ValueError('Accepted/checkpoint material absent from genuine source: ' + mid)
    return json.loads(row[0])


def copy_old_selected(output, prior, registry, catalog, source):
    """Restore accepted checkpoints without rerunning matcher or Robocrys."""
    for cohort in COHORTS:
        owners = ('external_jarvis:' + cohort, 'quota_600:' + cohort)
        rows = registry.db.execute('select mid,cif,desc_hash from structures where owner in (?,?)', owners).fetchall()
        by_id = {mid: (cif, desc) for mid, cif, desc in rows}
        existing = {mid for (mid,) in catalog.execute('select mid from selected where cohort=?', (cohort,))}
        for mid in by_id:
            meta = catalog.execute('select formula,input_hash,n_atoms from catalog where mid=?', (mid,)).fetchone()
            if meta is None:
                raise ValueError('Previously accepted input is now excluded/invalid: ' + mid)
            formula, input_hash, _ = meta
            atoms = raw_atoms(source, mid)
            if digest(atoms) != input_hash:
                raise ValueError('Previously accepted source geometry changed.')
            local = output / 'descriptions' / (mid + '.input.json')
            if local.exists():
                row = read_json(local)
            else:
                old = prior / 'descriptions' / (mid + '.input.json')
                if old.exists():
                    row = read_json(old)
                else:
                    description_path = prior / 'descriptions' / (mid + '.json')
                    if not description_path.exists():
                        raise ValueError('Accepted old description checkpoint is unavailable: ' + mid)
                    row = {'material_id': mid, 'formula': formula, 'cif_structure': by_id[mid][0],
                           'description': read_json(description_path)['description'].strip()}
            if row['cif_structure'] != by_id[mid][0] or text_key(row['description']) != by_id[mid][1] or row['formula'] != formula:
                raise ValueError('Accepted old structure/text checkpoint differs: ' + mid)
            save(local, row)
            save(output / 'descriptions' / (mid + '.atoms.json'), atoms)
            save(output / 'descriptions' / (mid + '.json'), {'description': row['description']})
            if mid not in existing:
                position = catalog.execute('select count(*) from selected where cohort=?', (cohort,)).fetchone()[0]
                catalog.execute('insert into selected values (?,?,?,?)', (cohort, mid, position, input_hash))
        catalog.commit()


def prepare_quota(output: Path, prior: Path, helper: Path, frozen: dict) -> dict:
    """Select at most 200/cohort; retain actual clean counts if the pool exhausts.

    `frozen` is the parent's preselection frozen-model/code manifest. A prior
    run which already opened inference/labels is rejected rather than expanded
    and relabelled as a new untouched experiment. No API downloads occur here.
    """
    output, prior, helper = Path(output).resolve(), Path(prior).resolve(), Path(helper).resolve()
    if output == prior or output in prior.parents or prior in output.parents:
        raise ValueError('Use a distinct new quota output directory.')
    output.mkdir(parents=True, exist_ok=True)
    forbidden = ('inference_protocol.json', 'all_predictions_frozen.json', 'labels_requested.json',
                 'labels.csv', 'evaluation_full_statistics.json')
    if any((prior / name).exists() for name in forbidden):
        raise ValueError('Prior external inference/labels already opened; refuse silent expansion of an exposed lockbox.')
    if not helper.is_file():
        raise FileNotFoundError('The installed isolated Robocrystallographer environment is required.')
    if frozen['artifacts'].get(str(Path(__file__).resolve())) != sha256(__file__):
        raise ValueError('Quota selector code was not frozen before input selection.')
    definition_path = output / 'quota_definition.json'
    source_path = prior / 'source_inputs.sqlite3'
    snapshot_path = prior / 'seen_ids.json'
    composition_path = prior / 'development_compositions.json'
    snapshot, compositions = read_json(snapshot_path), read_json(composition_path)
    definition = {'version': VERSION, 'requested_cohorts': {name: QUOTA for name in COHORTS},
        'source_projection_sha256': sha256(source_path), 'source_commit_sha256': sha256(prior / 'source_commit.json'),
        'prior_seen_sha256': sha256(snapshot_path), 'composition_definition_sha256': sha256(composition_path),
        'frozen_models_signature': digest(frozen), 'seed': SEED, 'priority': list(PRIORITY),
        'matcher': MATCH, 'cohort_policy': 'retain prior accepted disjoint input-only prefixes; then quota expansion',
        'stress_order': 'descending actual source occupied-atom count, fixed seed/ID hash ties',
        'other_orders': 'fixed cohort seed/ID hash; standard train-known composition, OOD absent train/development',
        'early_stop': 'break immediately once a cohort has 200 fully accepted rows; no full-pool audit required',
        'exhausted_pool': 'report all clean rows if 2..199; 0/1 is an explicit blocked cohort, never fake 600',
        'selection_uses_targets_or_model_outputs': False,
        'helper': str(helper), 'helper_versions': read_json(prior / 'external_definition.json')['helper_versions']}
    frozen_json(definition_path, definition)
    committed_path = output / 'lockbox_protocol.json'
    if committed_path.exists():
        protocol = read_json(committed_path)
        verify(protocol['artifacts'])
        print('[cache] Quota cohorts already frozen; no selection or matcher work.', flush=True)
        return protocol
    for name in ('seen_ids.json', 'development_compositions.json', 'source_commit.json'):
        copy_verified(prior / name, output / name)
    save(output / 'acquisition_protocol.json', {'version': VERSION, 'source': 'already committed real JARVIS inputs',
        'prior': str(prior), 'output': str(output), 'definition_sha256': sha256(definition_path),
        'frozen_files': frozen['artifacts'], 'labels_requested': False,
        'source_archive': 'bulk archive contains properties; selection uses projected jid/atoms only'})
    reference_signature = digest({'references': snapshot['reference_csvs'], 'matcher': MATCH,
        'prior_seen': definition['prior_seen_sha256'], 'selection_definition': digest(definition)})
    known, development, seen = set(compositions['train']), set(compositions['train_and_development']), set(snapshot['seen_ids'])
    registry = clone_registry(output, prior)
    try:
        for path, expected in snapshot['reference_csvs'].items():
            row = registry.db.execute('select digest from sources where owner=?', ('prior:' + str(Path(path).resolve()),)).fetchone()
            if row is None or row[0] != expected:
                raise ValueError('Cloned structure references lack the frozen historical source: ' + path)
        from true_lockbox_acquisition import _normal
        reference_ids = {_normal(mid) for (mid,) in registry.db.execute('select distinct mid from structures')}
        missing = set(snapshot.get('model_exposed_ids', ())) - reference_ids
        if missing:
            save(output / 'historical_structure_coverage.json', {'status': 'blocked_unresolved_prior_structures',
                'unresolved_model_exposed_ids': sorted(missing), 'structure_audit_passed': False})
            raise ValueError('Previously model-exposed structures are not all auditable; do not weaken overlap exclusion.')
        with closing(sqlite3.connect(source_path.as_uri() + '?mode=ro', uri=True)) as source, \
                closing(sqlite3.connect(output / 'selection_state.sqlite3')) as state:
            state.execute('pragma journal_mode=WAL')
            state.execute('pragma synchronous=FULL')
            context = digest(definition)
            candidate_catalog(state, source, context, known, development, seen)
            copy_old_selected(output, prior, registry, state, source)
            all_initial = state.execute('select cohort,mid from selected').fetchall()
            if len({mid for _, mid in all_initial}) != len(all_initial):
                raise ValueError('Accepted checkpoint cohorts overlap.')
            used = {mid for _, mid in all_initial}
            selected, diagnostics = {}, {}
            for cohort in PRIORITY:
                ids = [mid for (mid,) in state.execute('select mid from selected where cohort=? order by position', (cohort,))]
                if len(ids) > QUOTA:
                    raise ValueError('Accepted checkpoint exceeds the fixed quota.')
                sql = {'structural_stress': 'select c.* from catalog c order by c.n_atoms desc,c.rank_stress',
                    'composition_ood': 'select c.* from catalog c left join development_compositions d on d.comp=c.comp where d.comp is null order by c.rank_ood',
                    'standard': 'select c.* from catalog c join known_compositions k on k.comp=c.comp order by c.rank_standard'}[cohort]
                examined, cached_rejections, rejected = 0, 0, Counter()
                started = time.monotonic()
                print('[quota]', cohort, 'accepted', len(ids), '/', QUOTA,
                      '; matcher stops at quota; candidate-pool length is not the progress total.', flush=True)
                with tqdm(total=QUOTA, initial=len(ids), desc='Accepted ' + cohort, unit='accepted') as progress:
                    if len(ids) < QUOTA:
                        for record in state.execute(sql):
                            # Guard BEFORE raw input parsing, description or matcher.
                            if len(ids) >= QUOTA:
                                break
                            mid, formula, comp, count, input_hash, *_ = record
                            if mid in used:
                                continue
                            examined += 1
                            old = state.execute('select input_hash,context,reason,witness,other_mid from decisions where cohort=? and mid=?',
                                                (cohort, mid)).fetchone()
                            if old and old[0] == input_hash and old[1] == reference_signature:
                                if not old[3] or registry.has_witness(old[3]):
                                    cached_rejections += 1
                                    rejected[old[2]] += 1
                                    progress.set_postfix(checked=examined, cached=cached_rejections, pairs=registry.pairs_computed)
                                    continue
                            atoms = raw_atoms(source, mid)
                            if digest(atoms) != input_hash:
                                raise ValueError('Candidate geometry changed after input cataloging.')
                            try:
                                structure = Structure(atoms['lattice_mat'], atoms['elements'], atoms['coords'],
                                    coords_are_cartesian=atoms.get('cartesian', False))
                                cif = '\n'.join(line for line in str(CifWriter(structure, symprec=None)).splitlines()
                                    if not line.lstrip().startswith('_cell_volume')) + '\n'
                                meta = cell_metadata(formula, cif, '')
                                valid = bool(meta['valid'] and abs(float(meta['n_atoms']) - count) < 1e-8)
                            except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
                                valid = False
                            row = SimpleNamespace(material_id=mid, formula=formula,
                                description='Structure fingerprint ' + input_hash,
                                cif_structure=cif if valid else '')
                            if not valid:
                                accepted, reason, other = False, 'invalid_source_cell_metadata', None
                                registry.last_witness = None
                            else:
                                accepted, reason, other = registry.accept(row)
                            registry.db.commit()  # retain negative pair checkpoints too
                            if accepted:
                                descriptions = output / 'descriptions'
                                descriptions.mkdir(exist_ok=True)
                                atom_path, text_path = descriptions / (mid + '.atoms.json'), descriptions / (mid + '.json')
                                save(atom_path, atoms)
                                prior_text = prior / 'descriptions' / (mid + '.json')
                                prior_atoms = prior / 'descriptions' / (mid + '.atoms.json')
                                if not text_path.exists() and prior_text.exists() and prior_atoms.exists():
                                    if digest(read_json(prior_atoms)) != input_hash:
                                        raise ValueError('Cached old description belongs to another source geometry.')
                                    copy_verified(prior_text, text_path)
                                error_path = descriptions / (mid + '.error.json')
                                prior_error = prior / 'descriptions' / (mid + '.error.json')
                                if not text_path.exists() and not error_path.exists() and prior_error.exists() and prior_atoms.exists():
                                    old_error = read_json(prior_error)
                                    same_geometry = digest(read_json(prior_atoms)) == input_hash
                                    same_failure_input = (old_error.get('input_sha256') == sha256(prior_atoms) or
                                                          old_error.get('source_input_hash') == input_hash)
                                    if same_geometry and same_failure_input:
                                        copy_verified(prior_error, error_path)
                                if not text_path.exists() and not error_path.exists():
                                    try:
                                        subprocess.run([str(helper), str(ROOT / 'jarvis_lockbox_worker.py'), 'describe',
                                            str(atom_path), str(text_path)], check=True, timeout=240, capture_output=True)
                                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                                        save(error_path, {'source_input_hash': input_hash, 'error': str(error)})
                                if text_path.exists():
                                    description = read_json(text_path).get('description')
                                    if isinstance(description, str) and len(description.strip()) >= 80 and not target_text_present(description):
                                        row.description = description.strip()
                                        accepted, reason, other = registry.accept(row)
                                        registry.db.commit()
                                    else:
                                        accepted, reason, other = False, 'description_input_quality', None
                                        registry.last_witness = None
                                else:
                                    accepted, reason, other = False, 'real_description_unavailable', None
                                    registry.last_witness = None
                                if accepted:
                                    save(descriptions / (mid + '.input.json'), vars(row))
                                    registry.add_row(row, 'quota_600:' + cohort)
                                    registry.db.commit()
                                    state.execute('insert into selected values (?,?,?,?)', (cohort, mid, len(ids), input_hash))
                                    state.commit()
                                    ids.append(mid)
                                    used.add(mid)
                                    progress.update(1)
                            if not accepted:
                                rejected[reason] += 1
                                state.execute('insert or replace into decisions values (?,?,?,?,?,?,?)',
                                    (cohort, mid, input_hash, reference_signature, reason, registry.last_witness, other))
                                state.commit()
                            progress.set_postfix(checked=examined, cached=cached_rejections, pairs=registry.pairs_computed)
                            save(output / 'selection_progress.json', {'requested_per_cohort': QUOTA,
                                'current_cohort': cohort, 'accepted': {**{k: len(v) for k, v in selected.items()}, cohort: len(ids)},
                                'checked_this_resume': examined, 'cached_rejections': cached_rejections,
                                'new_matcher_pairs_this_resume': registry.pairs_computed,
                                'elapsed_seconds_this_cohort': time.monotonic() - started,
                                'labels_or_predictions_used': False})
                            # Immediate stop: no next candidate/fit/description call.
                            if len(ids) >= QUOTA:
                                break
                selected[cohort] = ids
                diagnostics[cohort] = {'accepted': len(ids), 'quota': QUOTA,
                    'quota_reached': len(ids) == QUOTA, 'pool_exhausted': len(ids) < QUOTA,
                    'checked_this_resume': examined, 'cached_rejections': cached_rejections,
                    'rejection_reasons_this_resume': dict(rejected)}
            if any(len(ids) < 2 for ids in selected.values()):
                save(output / 'eligibility_report.json', {'status': 'blocked_insufficient_clean_cohort',
                    'cohorts': diagnostics, 'no_targets_opened': True, 'requested_total': 600,
                    'actual_total': sum(map(len, selected.values()))})
                raise ValueError('At least two real independent rows per declared cohort are needed; clean counts preserved, never padded.')
            files, cohort_info, combined = {}, {}, []
            for cohort in COHORTS:
                ids = selected[cohort]
                rows = pd.DataFrame([read_json(output / 'descriptions' / (mid + '.input.json')) for mid in ids])
                directory = output / 'cohorts' / cohort
                directory.mkdir(parents=True, exist_ok=True)
                blind = directory / (cohort + '_blind.csv')
                audit = directory / 'structure_audit_inputs.csv'
                rows[list(INPUTS[:3])].to_csv(blind, index=False)
                rows[list(INPUTS)].to_csv(audit, index=False)
                files.update({str(path.resolve()): sha256(path) for path in (blind, audit)})
                for mid in ids:
                    geometry = output / 'descriptions' / (mid + '.atoms.json')
                    files[str(geometry.resolve())] = sha256(geometry)
                cohort_info[cohort] = {'rows': len(rows), 'blind_path': str(blind.resolve()),
                                      'structure_inputs_path': str(audit.resolve())}
                rows['cohort'] = cohort
                combined.append(rows)
            inputs = output / 'inputs.csv'
            pd.concat(combined, ignore_index=True).to_csv(inputs, index=False)
            if len(used) != sum(map(len, selected.values())) or used & seen:
                raise ValueError('Final cohort ID overlap or prior-seen contamination.')
            inclusion = output / 'inclusion_audit.json'
            save(inclusion, {'selected_ids': selected, 'cohorts': diagnostics,
                'strict_prior_seen_id_overlap': 0, 'structure_audit_passed': True,
                'matcher': MATCH, 'comparison_deduplication': 'identical normalized CIF only',
                'reference_parse_errors': 'fail closed', 'labels_or_model_scores_used_for_selection': False})
            for path in (inputs, inclusion, definition_path, output / 'seen_ids.json',
                         output / 'acquisition_protocol.json', output / 'source_commit.json',
                         output / 'development_compositions.json', output / 'structure_checkpoint_origin.json'):
                files[str(path.resolve())] = sha256(path)
            result = {'version': VERSION, 'status': 'inputs_frozen',
                'release': read_json(prior / 'source_commit.json')['release'],
                'requested_rows': 600, 'rows': len(used), 'cohorts': cohort_info,
                'full_600_completed': len(used) == 600, 'labels_requested': False,
                'strict_prior_seen_id_overlap': 0, 'structure_audit_passed': True,
                'artifacts': files, 'selection_definition': definition,
                'frozen_utc': datetime.now(timezone.utc).isoformat()}
            save(output / 'eligibility_report.json', {'status': 'inputs_frozen', 'cohorts': diagnostics,
                'requested_total': 600, 'actual_total': len(used), 'no_targets_opened': True})
            save(committed_path, result)
            print('[freeze] Input quotas complete:', {c: len(selected[c]) for c in COHORTS},
                  '; total', len(used), '; all matcher work stops.', flush=True)
            return result
    finally:
        registry.close()
