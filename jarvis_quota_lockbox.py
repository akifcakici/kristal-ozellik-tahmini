"""Quota-limited, checkpointed 200/200/200 JARVIS evaluation; no fitting.

The user starts each phase. This module never executes work on import.
Scientific parameters are frozen before selection; all four models' outputs
precede reference-volume calculation. Source/model artifacts stay unchanged.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse
import importlib.metadata
import json
import sys

import numpy as np
import pandas as pd
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from textedge_router.common import ROOT, read_json, sha256
from textedge_router.split_keys import composition_key
from publication_metrics import measures, paired_statistics
from true_lockbox_final import save, digest, verify, table, safe_output
from jarvis_quota_selection import prepare_quota
from jarvis_quota_inference import (predict_quota, labels_quota,
    validate_quota_protocol, validate_quota_predictions)
from jarvis_quota_report import render_quota

VERSION = 'jarvis-quota-lockbox600-v1'
PRIOR = ROOT / 'results/real_research/jarvis_external_lockbox'
OUT = ROOT / 'results/real_research/jarvis_lockbox_600'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
METHODS = ('LLM_Prop', 'llmprop_physics_control', 'V3', 'V4')
CONTRASTS = (('V4_vs_LLM_Prop', 'LLM_Prop', 'V4'),
             ('V4_vs_V3', 'V3', 'V4'),
             ('llmprop_physics_control_vs_LLM_Prop', 'LLM_Prop', 'llmprop_physics_control'),
             ('V4_vs_llmprop_physics_control', 'llmprop_physics_control', 'V4'))
BOOTSTRAP = 2000
SEED = 731


def frozen_sources(output):
    target = output / 'frozen_models.json'
    if target.exists():
        value = read_json(target)
        if value.get('version') != VERSION:
            raise ValueError('Unsupported frozen quota experiment version.')
        verify(value['artifacts'])
        for name, version in value['packages'].items():
            if importlib.metadata.version(name) != version:
                raise ValueError('Frozen model package version changed: ' + name)
        return value
    old_path = PRIOR / 'frozen_models.json'
    old = read_json(old_path)
    verify(old['artifacts'])
    for name, version in old['packages'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('Frozen model package version changed: ' + name)
    value = deepcopy(old)
    value.update({'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'cohort_sizes': {name: 200 for name in COHORTS}, 'requested_total': 600,
        'actual_counts_rule': '200/cohort, or all clean inputs if deterministic input-only pool exhausts; never pad',
        'prior_frozen_model_manifest_sha256': sha256(old_path),
        'prior_experiment': str(PRIOR.resolve()), 'bootstrap': BOOTSTRAP, 'seed': SEED,
        'fit_or_threshold_selection': False,
        'source': 'JARVIS-DFT genuine relaxed structures; original immutable source file 38521619',
        'target_access_rule': 'reference-cell determinant calculated only after every four-model prediction is frozen',
        'other_properties': 'volume-only external evaluation; no new band-gap/AUC claim',
        'selection_rule': 'stress descending occupied-atom count then seed/ID hash; OOD and standard fixed seed/ID hash',
        'primary_comparisons': [name for name, _, _ in CONTRASTS],
        'holm_family': '24 declared tests; undefined p-values stay undefined, valid tests adjusted conservatively within family of 24'})
    paths = [old_path, *[ROOT / name for name in (
        'jarvis_quota_lockbox.py', 'jarvis_quota_selection.py', 'jarvis_quota_inference.py',
        'jarvis_quota_report.py', 'run_external_lockbox_600.ps1')]]
    for path in paths:
        value['artifacts'][str(path.resolve())] = sha256(path)
    save(target, value)
    return value


def protocol(output):
    value = read_json(output / 'lockbox_protocol.json')
    validate_quota_protocol(output, value)
    return value


def holm_declared(results, family_size=24):
    """Conservative Holm within the predeclared family; never invent a p-value."""
    entries = []
    for cohort in results.values():
        for stat in cohort['statistics'].values():
            tests = stat.get('primary_cluster_paired_tests', {})
            for name in ('wilcoxon_p', 'paired_t_p'):
                p = tests.get(name)
                if p is not None:
                    if not np.isfinite(p) or not 0 <= p <= 1:
                        raise ValueError('Invalid primary test p-value.')
                    entries.append((float(p), tests, name + '_holm'))
                else:
                    tests[name + '_holm'] = None
    if len(entries) > family_size:
        raise ValueError('Observed tests exceed the preregistered family.')
    entries.sort(key=lambda item: item[0])
    previous = 0.
    for rank, (p, owner, name) in enumerate(entries):
        previous = max(previous, min(1., p * (family_size - rank)))
        owner[name] = previous
    return len(entries)


def score_quota(output, frozen):
    p = protocol(output)
    sizes, lock = validate_quota_predictions(output, p)
    label_path = output / 'labels.csv'
    label_manifest = read_json(output / 'labels_manifest.json')
    lock_path = output / 'all_predictions_frozen.json'
    if (label_manifest['sha256'] != sha256(label_path) or
            label_manifest['prediction_lock_sha256'] != sha256(lock_path) or
            label_manifest['input_protocol_sha256'] != sha256(output / 'lockbox_protocol.json') or
            label_manifest['release'] != p['release']):
        raise ValueError('Reference volumes do not match all frozen quota predictions.')
    labels = table(label_path, ('material_id', 'volume')).set_index('material_id')
    if len(labels) != sum(sizes.values()):
        raise ValueError('Complete labels for the actual frozen cohort sizes are required.')
    results, all_ids = {}, set()
    for cohort in COHORTS:
        directory = output / 'cohorts' / cohort
        blind_path, pred_path = directory / f'{cohort}_blind.csv', directory / 'predictions.csv'
        blind, pred = table(blind_path), table(pred_path)
        if blind.material_id.tolist() != pred.material_id.tolist():
            raise ValueError('Frozen quota scoring row order differs.')
        n = sizes[cohort]
        if len(pred) != n or all_ids & set(pred.material_id):
            raise ValueError('Overlapping/incomplete quota cohort.')
        all_ids.update(pred.material_id)
        y = pd.to_numeric(labels.loc[pred.material_id, 'volume'], errors='coerce').to_numpy(float)
        values = {name: pd.to_numeric(pred[name + '::volume'], errors='raise').to_numpy(float) for name in METHODS}
        if not np.isfinite(y).all() or not (y > 0).all() or any(not np.isfinite(a).all() for a in values.values()):
            raise ValueError('Incomplete quota labels/predictions; do not drop or substitute rows.')
        groups = blind.formula.map(composition_key).to_numpy(str)
        statistics = {}
        for name, baseline, challenger in tqdm(CONTRASTS, desc=cohort + ' frozen quota statistics'):
            signature = digest({'version': VERSION, 'labels_sha256': sha256(label_path),
                'prediction_lock_sha256': sha256(lock_path), 'prediction_sha256': sha256(pred_path),
                'input_sha256': sha256(blind_path), 'groups': groups.tolist(),
                'bootstrap': BOOTSTRAP, 'seed': SEED, 'contrast': name,
                'frozen_models_sha256': sha256(output / 'frozen_models.json')})
            checkpoint = output / 'statistics' / (cohort + '_' + name + '.json')
            if checkpoint.exists():
                saved = read_json(checkpoint)
                if saved['signature'] != signature or saved['statistics_sha256'] != digest(saved['statistics']):
                    raise ValueError('Quota statistical checkpoint changed.')
                stat = saved['statistics']
            else:
                stat = paired_statistics(y, values[baseline], values[challenger], groups,
                                         bootstrap=BOOTSTRAP, seed=SEED)
                save(checkpoint, {'signature': signature, 'statistics': stat, 'statistics_sha256': digest(stat)})
            if stat.get('status') != 'complete' or stat.get('n') != n:
                raise ValueError('Incomplete quota paired comparison.')
            statistics[name] = stat
        results[cohort] = {'rows': n, 'evaluation_status': 'frozen external-source lockbox; input-only quota expansion',
            'properties': {'volume': {name: measures(y, a) for name, a in values.items()}},
            'statistics': statistics}
    if all_ids != set(labels.index):
        raise ValueError('Reference rows differ from the complete locked evaluation inventory.')
    valid_tests = holm_declared(results)
    verify(frozen['artifacts'])
    verify(lock['artifacts'])
    report = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'cohorts': results, 'protocol': p, 'holm_family_size': 24, 'holm_valid_tests': valid_tests,
        'lockbox': {'status': 'complete', 'requested_total': 600, 'rows': sum(sizes.values()),
            'cohort_sizes': sizes, 'full_requested_quota_reached': all(n == 200 for n in sizes.values()),
            'independent_lockbox_completed': True, 'structure_audit_passed': True,
            'strict_prior_seen_id_overlap': 0, 'models_refitted': False,
            'source': 'JARVIS-DFT, scale-invariant structural overlap exclusions',
            'blindness_scope': 'local recorded experimental history; unknown released-model pretraining remains unresolved'},
        'statistical_protocol': {'bootstrap': BOOTSTRAP, 'seed': SEED, 'unit': 'reduced composition',
            'declared_holm_family': 24, 'available_test_p_values': valid_tests,
            'undefined_tests': 'remain null; no false significance/equivalence claim',
            'CI95': 'pointwise percentile intervals; not simultaneous',
            'tests': 'cluster-average paired absolute-error differences; Wilcoxon symmetry assumption applies'},
        'provenance': {'frozen_models_sha256': sha256(output / 'frozen_models.json'),
            'prediction_lock_sha256': sha256(lock_path), 'input_protocol_sha256': sha256(output / 'lockbox_protocol.json'),
            'labels_sha256': sha256(label_path), 'labels_manifest_sha256': sha256(output / 'labels_manifest.json'),
            'source_release': p['release'], 'prior_manifest_sha256': frozen['prior_frozen_model_manifest_sha256'],
            'target_definition': 'absolute determinant of unchanged source relaxed lattice; not experimental volume',
            'reference_access': 'bulk source archive existed earlier; only input projection used in selection; target calculation follows prediction lock'},
        'limitations': ['Previously observed 2000 MP rows remain exploratory.',
            'Cohort size and input-only stress definition changed before predictions/labels; old fixed-atom stress replication is not claimed.',
            'More rows do not guarantee sufficient power for every effect or a positive gain.',
            'No-RAG control cannot uniquely isolate RAG versus Qwen/model/gating contributions.',
            'Actual smaller cohorts are reported when the usable input pool is exhausted.',
            'Band-gap and direct/indirect were not newly evaluated in this volume-only lockbox.']}
    path = output / 'evaluation_full_statistics.json'
    save(path, report)
    save(output / 'score_commit.json', {'sha256': sha256(path),
        'prediction_lock_sha256': sha256(lock_path), 'frozen_models_sha256': sha256(output / 'frozen_models.json')})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'predict', 'labels', 'score', 'report'))
    parser.add_argument('--helper', type=Path, required=True)
    args = parser.parse_args()
    output = safe_output(OUT)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        frozen = frozen_sources(output)
        if args.phase == 'prepare':
            try:
                with FileLock(str(PRIOR / 'run.lock'), timeout=1):
                    prepare_quota(output, PRIOR, args.helper.resolve(), frozen)
            except Timeout as error:
                raise RuntimeError('The previous JARVIS run is still active. Stop it with Ctrl+C, then resume this command; caches are preserved.') from error
        elif args.phase == 'predict':
            predict_quota(output, protocol(output), frozen)
        elif args.phase == 'labels':
            labels_quota(output, protocol(output), frozen)
        elif args.phase == 'score':
            score_quota(output, frozen)
        else:
            path = output / 'evaluation_full_statistics.json'
            committed = read_json(output / 'score_commit.json')
            if (committed['sha256'] != sha256(path) or
                    committed['prediction_lock_sha256'] != sha256(output / 'all_predictions_frozen.json') or
                    committed['frozen_models_sha256'] != sha256(output / 'frozen_models.json')):
                raise ValueError('Completed quota evaluation integrity changed.')
            validate_quota_predictions(output, protocol(output))
            render_quota(read_json(path), output)
            print('[complete]', path, flush=True)
            print('[complete]', ROOT / 'FRIDAY_ADVISOR_REPORT.md', flush=True)


if __name__ == '__main__':
    main()
