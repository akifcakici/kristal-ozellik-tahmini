"""Preregistered true-unused MP lockbox; run phases in separate processes.

No model is fitted. Target acquisition is a separate phase after the four
frozen methods' predictions for all 300 rows have been committed and hashed.
An insufficient fresh MP inventory is a scientific stop, not a reason to
relax the original novelty definition or to reuse the exposed 2,000 rows.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import sys
import warnings

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from advisor_physics_control import verify_control
from physics_volume_router import verify_policy
from publication_metrics import measures, paired_statistics, holm_adjust
from textedge_router.common import ROOT, read_json, sha256
from textedge_router.split_keys import composition_key


VERSION = 'true-untouched-lockbox-final-v1'
OUT = ROOT / 'results/real_research/true_lockbox_final'
PUBLICATION = ROOT / 'results/real_research/publication_benchmark_mp_fresh'
V4 = ROOT / 'results/real_research/physics_v4'
CONTROL = ROOT / 'results/real_research/final_advisor/control'
DEV = ROOT / 'results/real_research/semantic_v2'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
METHODS = ('LLM_Prop', 'llmprop_physics_control', 'V3', 'V4')
CONTRASTS = (('V4_vs_LLM_Prop', 'LLM_Prop', 'V4'),
             ('V4_vs_V3', 'V3', 'V4'),
             ('llmprop_physics_control_vs_LLM_Prop', 'LLM_Prop', 'llmprop_physics_control'),
             ('V4_vs_llmprop_physics_control', 'llmprop_physics_control', 'V4'))
BOOTSTRAP = 2000
SEED = 731


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    temporary.replace(path)
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def verify(files):
    for name, expected in files.items():
        if not Path(name).is_file() or sha256(name) != expected:
            raise ValueError('Frozen true-lockbox input changed: ' + name)


def table(path, columns=None):
    rows = pd.read_csv(path, usecols=None if columns is None else list(columns),
                       dtype=str, keep_default_na=False, na_filter=False)
    if 'material_id' not in rows or rows.material_id.eq('').any() or rows.material_id.duplicated().any():
        raise ValueError('Invalid/duplicate material identities: ' + str(path))
    return rows


def safe_output(path):
    path = Path(path).resolve()
    root = (ROOT / 'results/real_research').resolve()
    if root not in path.parents:
        raise ValueError('True lockbox must use a separate directory under results/real_research.')
    for protected in (PUBLICATION, V4, CONTROL.parent, DEV, root / 'semantic_v3', root / 'textedge_public'):
        protected = protected.resolve()
        if path == protected or path in protected.parents or protected in path.parents:
            raise ValueError('True-lockbox output overlaps protected research data.')
    return path


def frozen_models(output):
    """Freeze scientific definitions, all real model artifacts and code first."""
    destination = output / 'frozen_models.json'
    if destination.exists():
        frozen = read_json(destination)
        if frozen.get('version') != VERSION:
            raise ValueError('Unsupported frozen final-lockbox version.')
        verify(frozen['artifacts'])
        for name, version in frozen['packages'].items():
            if importlib.metadata.version(name) != version:
                raise ValueError('Frozen lockbox runtime package changed: ' + name)
        return frozen
    verify_policy(V4)
    verify_control(CONTROL)
    old = read_json(PUBLICATION / 'protocol.json')
    # This includes real checkpoints, tokenizers, training/source inventories,
    # fixed v3 models, embedding weights/revision, residual models and code.
    artifacts = dict(old['frozen_files'])
    artifacts.update(read_json(V4 / 'router_policy_frozen.json')['artifacts'])
    artifacts.update(read_json(V4 / 'source_manifest.json')['sources'])
    artifacts.update(read_json(CONTROL / 'control_policy_frozen.json')['artifacts'])
    paths = [PUBLICATION / 'protocol.json', V4 / 'router_policy_frozen.json',
        V4 / 'train_physics.npz', V4 / 'train_physics.npz.json',
        CONTROL / 'control_policy_frozen.json',
        CONTROL.parent / 'evaluation_full_statistics.json',
        CONTROL.parent / 'FRIDAY_ADVISOR_REPORT.md',
        DEV / 'train_dense.npy', DEV / 'train_dense.npy.json',
        DEV / 'hyde_trigger.json', DEV / 'llmprop_residual_train.csv',
        DEV / 'residual_train_dense.npy', DEV / 'residual_train_blind.csv',
        DEV / 'residual_train_labels.csv', *sorted(DEV.glob('residual_*.joblib'))]
    paths += [ROOT / name for name in ('true_lockbox_final.py', 'true_lockbox_acquisition.py',
        'true_lockbox_predict.py', 'true_lockbox_report.py', 'run_true_lockbox_final.ps1',
        'advisor_physics_control.py', 'collect_mp_publication.py', 'publication_integrity.py',
        'publication_metrics.py', 'semantic_encoder.py', 'qwen_research_cache.py',
        'physics_volume_features.py', 'physics_volume_runtime.py', 'physics_volume_router.py',
        'textedge_router/common.py', 'textedge_router/official_llmprop.py')]
    print('[freeze] Verify real model/code sources before any new MP request.', flush=True)
    for path in tqdm(paths, desc='True lockbox frozen artifacts'):
        actual = sha256(path)
        previous = artifacts.get(str(path.resolve()))
        if previous is not None and previous != actual:
            raise ValueError('Earlier frozen artifact changed: ' + str(path))
        artifacts[str(path.resolve())] = actual
    verify(artifacts)
    return save(destination, {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'artifacts': artifacts, 'v4_output': str(V4.resolve()), 'control_output': str(CONTROL.resolve()),
        'qwen_model_digest': old['qwen_model_digest'],
        'packages': {name: importlib.metadata.version(name) for name in
            ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'transformers', 'sentence-transformers',
             'joblib', 'pymatgen', 'pymatgen-core')},
        'cohort_sizes': {name: 100 for name in COHORTS}, 'seed': SEED, 'bootstrap': BOOTSTRAP,
        'fit_or_threshold_selection': False, 'target': 'volume in input-cell angstrom^3',
        'other_properties': 'not newly evaluated; no new band-gap/AUC claim',
        'primary_comparisons': [name for name, _, _ in CONTRASTS],
        'holm_family': '3 cohorts x 4 declared comparisons x 2 primary tests = 24',
        'novelty': 'exclude all recorded prior downloaded/prepared/screened IDs, including old API inventory IDs',
        'target_access_rule': 'API volume requested only after all four methods/all 300 predictions are frozen',
        'selection_rule': 'input formula/occupied-cell atom count only; no target/error/model proxy selection',
        'conclusion_rule': 'report every cohort regardless of sign, confidence interval or significance',
        'pretraining_limitation': 'Unknown released-model pretraining exposure cannot be certified absent.'})


def input_protocol(output):
    value = read_json(output / 'lockbox_protocol.json')
    verify(value['artifacts'])
    if value.get('status') != 'inputs_frozen' or not value.get('structure_audit_passed'):
        raise ValueError('A completed input-only structure audit and frozen 300-row selection are required.')
    if value.get('strict_prior_seen_id_overlap') != 0:
        raise ValueError('Previously seen material ID in the proposed untouched lockbox.')
    if set(value['cohorts']) != set(COHORTS) or any(int(value['cohorts'][name]['rows']) != 100 for name in COHORTS):
        raise ValueError('Lockbox must have exactly 100/100/100 rows; never silently downsample.')
    return value


def score(output, frozen):
    """Sole target-value reader after independently completed API label phase."""
    protocol = input_protocol(output)
    lock_path = output / 'all_predictions_frozen.json'
    lock = read_json(lock_path)
    verify(lock['artifacts'])
    labels_path = output / 'labels.csv'
    label_manifest = read_json(output / 'labels_manifest.json')
    if (label_manifest['prediction_lock_sha256'] != sha256(lock_path) or
            label_manifest['sha256'] != sha256(labels_path) or
            label_manifest['release'] != protocol['release']):
        raise ValueError('Labels do not match the committed predictions and pinned MP release.')
    labels = table(labels_path, ('material_id', 'volume')).set_index('material_id')
    if len(labels) != 300:
        raise ValueError('Exactly 300 committed labels are required; do not replace difficult/missing rows.')
    results, family = {}, {}
    all_ids = set()
    for cohort in COHORTS:
        directory = output / 'cohorts' / cohort
        blind_path = directory / f'{cohort}_blind.csv'
        prediction_path = directory / 'predictions.csv'
        inputs = table(blind_path, ('material_id', 'formula', 'description'))
        pred = table(prediction_path)
        if len(pred) != 100 or pred.material_id.tolist() != inputs.material_id.tolist():
            raise ValueError('Lockbox input/prediction row mismatch.')
        ids = set(inputs.material_id)
        if ids & all_ids:
            raise ValueError('The three lockbox cohorts overlap.')
        all_ids.update(ids)
        y = pd.to_numeric(labels.loc[pred.material_id, 'volume'], errors='coerce').to_numpy(float)
        values = {method: pd.to_numeric(pred[method + '::volume'], errors='raise').to_numpy(float) for method in METHODS}
        if not np.isfinite(y).all() or not (y > 0).all() or any(not np.isfinite(v).all() for v in values.values()):
            raise ValueError('Incomplete labels/predictions; retain fixed cohort and stop rather than drop rows.')
        groups = inputs.formula.map(composition_key).to_numpy(str)
        statistics = {}
        for name, baseline, challenger in tqdm(CONTRASTS, desc=cohort + ' true lockbox statistics'):
            checkpoint = output / 'statistics' / (cohort + '_' + name + '.json')
            signature = digest({'prediction_sha256': sha256(prediction_path), 'label_sha256': sha256(labels_path),
                'input_sha256': sha256(blind_path), 'groups': groups.tolist(),
                'prediction_lock_sha256': sha256(lock_path), 'contrast': name, 'bootstrap': BOOTSTRAP, 'seed': SEED,
                'frozen_models_sha256': sha256(output / 'frozen_models.json')})
            if checkpoint.exists():
                old = read_json(checkpoint)
                if old['signature'] != signature or old['statistics_sha256'] != digest(old['statistics']):
                    raise ValueError('True lockbox statistical checkpoint changed.')
                stat = old['statistics']
            else:
                stat = paired_statistics(y, values[baseline], values[challenger], groups,
                                         bootstrap=BOOTSTRAP, seed=SEED)
                save(checkpoint, {'signature': signature, 'statistics': stat, 'statistics_sha256': digest(stat)})
            if stat.get('status') != 'complete' or stat.get('n') != 100:
                raise ValueError('Incomplete lockbox statistics; no selective reporting.')
            statistics[name] = stat
        results[cohort] = {'rows': 100, 'evaluation_status': 'prospectively frozen local untouched external lockbox',
            'properties': {'volume': {method: measures(y, value) for method, value in values.items()}},
            'statistics': statistics}
        family[cohort] = {'properties': {'volume': statistics}}
    if all_ids != set(labels.index):
        raise ValueError('Label inventory does not exactly match the 300 frozen predictions.')
    family_size = holm_adjust(family)
    if family_size != 24:
        raise ValueError('The preregistered 24-test lockbox family is incomplete.')
    def supported(cohort, contrast):
        stat = results[cohort]['statistics'][contrast]
        interval = stat.get('improvement_ci95', {}).get('MAE')
        tests = stat.get('primary_cluster_paired_tests', {})
        return bool(interval is not None and interval[0] > 0 and
            tests.get('wilcoxon_p_holm') is not None and tests['wilcoxon_p_holm'] < .05 and
            tests.get('paired_t_p_holm') is not None and tests['paired_t_p_holm'] < .05)
    verify(frozen['artifacts'])
    verify(lock['artifacts'])
    report = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'cohorts': results, 'protocol': protocol, 'holm_family_size': family_size,
        'lockbox': {'status': 'complete', 'rows': 300, 'cohort_sizes': {name: 100 for name in COHORTS},
            'independent_lockbox_completed': True, 'strict_prior_seen_id_overlap': 0,
            'structure_audit_passed': True, 'model_and_threshold_refit': False,
            'scope': 'local recorded history; same Materials Project source, not a different laboratory/source',
            'historical_exposure_snapshot': str(output / 'seen_ids.json'),
            'labels_acquired_after_all_model_predictions': True},
        'provenance': {'frozen_models_sha256': sha256(output / 'frozen_models.json'),
            'prediction_lock_sha256': sha256(lock_path), 'labels_sha256': sha256(labels_path),
            'labels_manifest_sha256': sha256(output / 'labels_manifest.json'),
            'input_protocol_sha256': sha256(output / 'lockbox_protocol.json'),
            'acquisition_protocol_sha256': sha256(output / 'acquisition_protocol.json'),
            'v4_policy_sha256': sha256(V4 / 'router_policy_frozen.json'),
            'control_policy_sha256': sha256(CONTROL / 'control_policy_frozen.json'),
            'source_release': protocol['release']},
        'statistical_protocol': {'bootstrap': BOOTSTRAP, 'unit': 'reduced composition', 'seed': SEED,
            'tests': 'two-sided cluster-mean absolute-error Wilcoxon and paired t; Holm family 24',
            'CI95': 'pointwise composition-cluster percentile intervals, not simultaneous intervals'},
        'publication_readiness': {'local_untouched_validation_completed': True,
            'v4_mae_superiority_vs_llmprop_supported': {name: supported(name, 'V4_vs_LLM_Prop') for name in COHORTS},
            'v4_mae_superiority_vs_no_rag_control_supported': {
                name: supported(name, 'V4_vs_llmprop_physics_control') for name in COHORTS},
            'positive_result_guaranteed': False, 'released_model_pretraining_exposure_ruled_out': False,
            'unique_rag_causal_effect_isolated': False, 'journal_acceptance_guaranteed': False},
        'limitations': ['Only 100 crystals per stratum; independence and power are different questions.',
            'Released model pretraining exposure is unknown; local novelty is not a guarantee about pretraining.',
            'Input structure/text derived from MP calculations; not a formula-only prospective task.',
            'Frozen no-RAG control tests a specified comparator, not unique causal attribution to one RAG channel.',
            'Same source database as training may retain common DFT/data-generation biases.',
            'Negative or inconclusive gains must be reported; no new tuning on this lockbox.']}
    path = output / 'evaluation_full_statistics.json'
    save(path, report)
    save(output / 'evaluation_full_statistics.json.sha256.json', {'sha256': sha256(path),
        'prediction_lock_sha256': sha256(lock_path), 'frozen_models_sha256': sha256(output / 'frozen_models.json')})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'predict', 'labels', 'score', 'report'))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    output = safe_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter('error', InconsistentVersionWarning)
    with FileLock(str(output / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        frozen = frozen_models(output)
        if args.phase == 'prepare':
            from true_lockbox_acquisition import freeze_acquisition, acquire_inputs, AcquisitionEligibilityError
            freeze_acquisition(ROOT, output, frozen['artifacts'])
            try:
                acquire_inputs(output)
            except AcquisitionEligibilityError as error:
                print('[scientific stop]', str(error), flush=True)
                print('[preserved] No previous result/report/policy was overwritten.', flush=True)
                return 3
        elif args.phase == 'predict':
            from true_lockbox_predict import predict_lockbox
            predict_lockbox(output, input_protocol(output), frozen)
        elif args.phase == 'labels':
            from true_lockbox_acquisition import fetch_labels
            input_protocol(output)
            lock_path = output / 'all_predictions_frozen.json'
            verify(read_json(lock_path)['artifacts'])
            fetch_labels(output, lock_path)
        elif args.phase == 'score':
            score(output, frozen)
        else:
            from true_lockbox_report import render_true_lockbox
            path = output / 'evaluation_full_statistics.json'
            committed = read_json(output / 'evaluation_full_statistics.json.sha256.json')
            if (committed['sha256'] != sha256(path) or
                    committed['prediction_lock_sha256'] != sha256(output / 'all_predictions_frozen.json') or
                    committed['frozen_models_sha256'] != sha256(output / 'frozen_models.json')):
                raise ValueError('Completed true-lockbox evaluation checksum changed.')
            verify(read_json(output / 'all_predictions_frozen.json')['artifacts'])
            render_true_lockbox(read_json(path), output)
            print('[complete]', ROOT / 'FRIDAY_ADVISOR_REPORT.md', flush=True)
            print('[complete]', path, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
