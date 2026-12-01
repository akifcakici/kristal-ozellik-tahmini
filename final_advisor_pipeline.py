"""Add an honest no-RAG control and advisor report without changing frozen v4.

Run by the user, never on import. Candidate labels are opened only after every
new control prediction is locked. The existing MP inventory is audited for
prior *whole-pool* screening; leftover does not automatically mean untouched.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import warnings

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from advisor_physics_control import control_features, fit_control, predict_control, verify_control
from advisor_lockbox_audit import audit_lockbox
from advisor_report import write_advisor_report
from physics_volume_router import verify_policy
from publication_metrics import measures, paired_statistics, holm_adjust
from textedge_router.common import ROOT, read_json, sha256
from textedge_router.split_keys import composition_key


VERSION = 'final-advisor-controls-v1'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
INPUTS = ('material_id', 'formula', 'description', 'cif_structure')
DEV = ROOT / 'results/real_research/semantic_v2'
DEFAULT_PUBLICATION = ROOT / 'results/real_research/publication_benchmark_mp_fresh'
DEFAULT_V4 = ROOT / 'results/real_research/physics_v4'
DEFAULT_OUTPUT = ROOT / 'results/real_research/final_advisor'
BOOTSTRAP = 2000
SEED = 731


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode('utf-8')).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    temporary.replace(path)
    return value


def csv(path, columns=None):
    # Literal chemical formula NaN must never become a missing value.
    result = pd.read_csv(path, usecols=None if columns is None else list(columns),
        dtype=str, keep_default_na=False, na_filter=False)
    if 'material_id' not in result or result.material_id.eq('').any() or result.material_id.duplicated().any():
        raise ValueError('Empty/duplicate material identities: ' + str(path))
    return result


def verify(files):
    for name, expected in files.items():
        if not Path(name).is_file() or sha256(name) != expected:
            raise ValueError('Frozen advisor input changed: ' + name)


def safe_output(output, publication, v4):
    output = output.resolve()
    root = (ROOT / 'results/real_research').resolve()
    if root not in output.parents:
        raise ValueError('Advisor output must be a new child of results/real_research.')
    for old in (publication.resolve(), v4.resolve(), DEV.resolve(),
                (root / 'semantic_v3').resolve(), (root / 'textedge_public').resolve()):
        if output == old or output in old.parents or old in output.parents:
            raise ValueError('Advisor output overlaps a protected existing cache.')
    return output


def source_protocol(publication, v4, output):
    """Hash existing data/code without accessing candidate target values."""
    policy = verify_policy(v4)
    v4_lock = read_json(v4 / 'all_predictions_frozen.json')
    verify(v4_lock['artifacts'])
    original = read_json(v4 / 'evaluation_full_statistics.json')
    if (original['policy_sha256'] != sha256(v4 / 'router_policy_frozen.json') or
            original['prediction_lock_sha256'] != sha256(v4 / 'all_predictions_frozen.json')):
        raise ValueError('Existing full statistics do not match the frozen v4 predictions.')
    p = read_json(publication / 'protocol.json')
    if original['original_publication_protocol_sha256'] != sha256(publication / 'protocol.json'):
        raise ValueError('V4 and supplied publication protocols differ.')
    # Also bind the publication prediction files and selected scientific inputs.
    verify(read_json(publication / 'all_predictions_frozen.json')['artifacts'])
    paths = [v4 / 'evaluation_full_statistics.json', v4 / 'all_predictions_frozen.json',
        v4 / 'router_policy_frozen.json', v4 / 'source_manifest.json',
        publication / 'protocol.json', publication / 'all_predictions_frozen.json',
        publication / 'exposure_ledger.json', publication / 'eligibility_report.json',
        Path(p['candidate_source'])]
    for split in ('validation', 'guard'):
        paths += [DEV / f'{split}_blind.csv', DEV / f'{split}_labels.csv', DEV / f'llmprop_{split}.csv']
    for split in COHORTS:
        paths += [v4 / f'{split}_predictions.csv',
            publication / 'cohorts' / split / f'{split}_blind.csv']
    paths += [ROOT / name for name in ('final_advisor_pipeline.py', 'advisor_physics_control.py',
        'advisor_lockbox_audit.py', 'advisor_report.py', 'run_final_advisor.ps1',
        'physics_volume_features.py', 'physics_volume_router.py', 'publication_metrics.py',
        'publication_integrity.py', 'textedge_router/composition.py', 'textedge_router/split_keys.py',
        'textedge_router/structured_predictor.py')]
    files = {}
    for path in tqdm(paths, desc='Advisor source fingerprints'):
        actual = sha256(path)
        expected = p.get('frozen_files', {}).get(str(path.resolve()))
        if expected is not None and actual != expected:
            raise ValueError('Original publication artifact was changed: ' + str(path))
        files[str(path.resolve())] = actual
    protocol = {'version': VERSION, 'sources': files,
        'v4_policy_sha256': sha256(v4 / 'router_policy_frozen.json'),
        'v4_prediction_lock_sha256': sha256(v4 / 'all_predictions_frozen.json'),
        'original_v4_full_statistics_sha256': sha256(v4 / 'evaluation_full_statistics.json'),
        'sealed_labels_source': p['sealed_labels_source'], 'sealed_labels_sha256': p['sealed_labels_sha256'],
        'candidate_source': p['candidate_source'],
        'fit': 'validation only; composition-grouped CV', 'selection': 'guard development only',
        'exposed_cohorts_status': 'exploratory after prior outcomes motivated v4',
        'control': 'LLM-Prop plus input-only composition/occupied-cell/radius/symmetry; no RAG/Qwen/HyDE',
        'primary_new_contrasts': ['llmprop_physics_control_vs_LLM_Prop', 'V4_vs_llmprop_physics_control'],
        'combined_holm_family': '3 cohorts x 4 contrasts x 2 primary tests = 24',
        'bootstrap': BOOTSTRAP, 'seed': SEED, 'bootstrap_unit': 'reduced composition',
        'selection_uses_candidate_labels_or_errors': False,
        'v4_refit_or_parameter_changes': False, 'new_llm_embedding_download_calls': 0,
        'packages': {name: importlib.metadata.version(name) for name in
            ('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib', 'pymatgen', 'pymatgen-core')}}
    target = output / 'protocol.json'
    if target.exists():
        if read_json(target) != protocol:
            raise ValueError('Advisor protocol changed after freezing; original caches remain intact.')
    else:
        save(target, protocol)
    return protocol, original


def development(split, output):
    rows = csv(DEV / f'{split}_blind.csv', INPUTS)
    baseline = csv(DEV / f'llmprop_{split}.csv', ('material_id', 'prediction_volume')).set_index('material_id')
    if not set(rows.material_id).issubset(baseline.index):
        raise ValueError('Genuine development baseline is incomplete.')
    rows['baseline_volume'] = pd.to_numeric(baseline.loc[rows.material_id, 'prediction_volume'], errors='raise').to_numpy()
    feature = control_features(rows, output / 'features' / f'{split}_physics_control.npz')
    labels = csv(DEV / f'{split}_labels.csv', ('material_id', 'volume')).set_index('material_id')
    y = pd.to_numeric(labels.loc[rows.material_id, 'volume'], errors='coerce').to_numpy(float)
    return feature, y


def locked_predictions(publication, v4, output, protocol, policy, control_dir):
    """All controls are written and frozen before opening any held-out labels."""
    lock_path = output / 'all_predictions_frozen.json'
    if lock_path.exists():
        lock = read_json(lock_path)
        verify(lock['artifacts'])
        if lock['protocol_sha256'] != sha256(output / 'protocol.json'):
            raise ValueError('Advisor prediction lock/protocol mismatch.')
        print('[cache] All control predictions already frozen; no new prediction work.', flush=True)
        return lock
    if (output / 'control/evaluation_started.json').exists():
        raise ValueError('Cannot create new predictions after advisor scoring started.')
    candidates = csv(protocol['candidate_source'], INPUTS).set_index('material_id')
    control_ids = set(policy['validation_ids']) | set(policy['guard_ids'])
    artifact_paths = [output / 'protocol.json', control_dir / 'control_policy_frozen.json',
                      output / 'lockbox/untouched_lockbox_audit.json']
    for split in COHORTS:
        blind_path = publication / 'cohorts' / split / f'{split}_blind.csv'
        blind = csv(blind_path, INPUTS[:3])
        ids = blind.material_id.tolist()
        if set(ids) & control_ids:
            raise ValueError('Control development/evaluation ID contamination.')
        actual = candidates.loc[ids]
        if actual.formula.tolist() != blind.formula.tolist() or actual.description.tolist() != blind.description.tolist():
            raise ValueError('Physics-control CIF source differs from the frozen blind texts.')
        source_prediction = csv(v4 / f'{split}_predictions.csv').set_index('material_id')
        if source_prediction.index.tolist() != ids:
            raise ValueError('Existing v4 and control evaluation row order differs.')
        rows = blind.copy()
        rows['cif_structure'] = actual.cif_structure.to_numpy()
        rows['baseline_volume'] = pd.to_numeric(source_prediction['LLM_Prop::volume'], errors='raise').to_numpy()
        features = control_features(rows, output / 'features' / f'{split}_physics_control.npz')
        prediction = predict_control(features, control_dir, policy)
        # Preserve every original decimal token, including unchanged class scores.
        result = source_prediction.loc[ids].reset_index()
        result['llmprop_physics_control::volume'] = prediction
        path = output / f'{split}_predictions.csv'
        temporary = path.with_name(path.name + '.tmp')
        result.to_csv(temporary, index=False, float_format='%.17g')
        temporary.replace(path)
        input_path = output / f'{split}_blind.csv'
        temporary = input_path.with_name(input_path.name + '.tmp')
        blind.to_csv(temporary, index=False)
        temporary.replace(input_path)
        artifact_paths += [path, input_path, output / 'features' / f'{split}_physics_control.npz',
                          Path(str(output / 'features' / f'{split}_physics_control.npz') + '.json')]
        print('[predict]', split, len(ids), 'rows: frozen v4 retained; no-RAG control added.', flush=True)
    artifacts = {str(path.resolve()): sha256(path) for path in artifact_paths}
    return save(lock_path, {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': sha256(output / 'protocol.json'), 'artifacts': artifacts,
        'evaluation_labels_read': False, 'all_new_control_predictions_precede_scoring': True,
        'v4_unchanged': True, 'lockbox': 'see immutable input-only audit; no fabricated untouched cohort'})


def score(output, protocol, original, control_policy, lockbox):
    lock_path = output / 'all_predictions_frozen.json'
    lock = read_json(lock_path)
    verify(lock['artifacts'])
    verify(protocol['sources'])
    if lock['protocol_sha256'] != sha256(output / 'protocol.json'):
        raise ValueError('Control prediction lock changed.')
    label_path = Path(protocol['sealed_labels_source'])
    if sha256(label_path) != protocol['sealed_labels_sha256']:
        raise ValueError('Original sealed candidate labels changed.')
    save(output / 'control/evaluation_started.json', {'prediction_lock_sha256': sha256(lock_path),
        'control_policy_sha256': sha256(output / 'control/control_policy_frozen.json'),
        'role': 'prevent fitting or new predictions after this held-out label access'})
    # This is the sole held-out target-value reader in this pipeline.
    labels = csv(label_path, ('material_id', 'volume')).set_index('material_id')
    cohorts, family = {}, {}
    for split in COHORTS:
        pred_path = output / f'{split}_predictions.csv'
        pred = csv(pred_path)
        inputs = csv(output / f'{split}_blind.csv', INPUTS[:3])
        if pred.material_id.tolist() != inputs.material_id.tolist():
            raise ValueError('Frozen scoring inputs/predictions differ.')
        y = pd.to_numeric(labels.loc[pred.material_id, 'volume'], errors='coerce').to_numpy(float)
        if not np.isfinite(y).all():
            raise ValueError('Held-out labels incomplete; do not silently shrink evaluation.')
        groups = inputs.formula.map(composition_key).to_numpy(str)
        values = {method: pd.to_numeric(pred[method + '::volume'], errors='raise').to_numpy(float)
            for method in ('LLM_Prop', 'V3', 'V4', 'llmprop_physics_control')}
        if any(not np.isfinite(array).all() for array in values.values()):
            raise ValueError('Nonfinite prediction; no evaluation row may be dropped.')
        tests = deepcopy(original['volume_statistics'][split]['properties']['volume'])
        contrasts = (('llmprop_physics_control_vs_LLM_Prop', 'LLM_Prop', 'llmprop_physics_control'),
                     ('V4_vs_llmprop_physics_control', 'llmprop_physics_control', 'V4'))
        for name, baseline, challenger in tqdm(contrasts, desc=split + ' control statistics'):
            checkpoint = output / 'statistics' / (split + '_' + name + '.json')
            signature = digest({'version': VERSION, 'prediction_sha256': sha256(pred_path),
                'labels_sha256': protocol['sealed_labels_sha256'], 'groups': groups.tolist(),
                'contrast': name, 'bootstrap': BOOTSTRAP, 'seed': SEED,
                'protocol_sha256': sha256(output / 'protocol.json')})
            if checkpoint.exists():
                old = read_json(checkpoint)
                if old['signature'] != signature:
                    raise ValueError('Statistics checkpoint inputs changed.')
                stats = old['statistics']
                if old.get('statistics_sha256') != digest(stats):
                    raise ValueError('Statistics checkpoint content changed.')
            else:
                stats = paired_statistics(y, values[baseline], values[challenger], groups,
                                          bootstrap=BOOTSTRAP, seed=SEED)
                save(checkpoint, {'signature': signature, 'statistics': stats, 'statistics_sha256': digest(stats)})
            if stats.get('n') != len(y) or stats.get('status') != 'complete':
                raise ValueError('Incomplete paired control statistics.')
            tests[name] = stats
        # Reapply one 24-test family to old + new contrasts in the augmented copy.
        # Original v4 JSON and its 12-test-family values remain byte-for-byte intact.
        family[split] = {'properties': {'volume': tests}}
        cohorts[split] = {'rows': len(y), 'evaluation_status': protocol['exposed_cohorts_status'],
            'properties': {'volume': {method: measures(y, prediction) for method, prediction in values.items()}},
            'statistics': tests}
    family_size = holm_adjust(family)
    if family_size != 24:
        raise ValueError('Declared augmented Holm family must contain exactly 24 primary tests.')
    report = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'original_v4': original, 'cohorts': cohorts, 'control_policy': control_policy,
        'lockbox': lockbox, 'protocol': protocol, 'holm_family_size': family_size,
        'audit': {'v4_policy_and_predictions_unchanged': True,
            'control_fit_labels': 'validation only; guard development selection',
            'test_targets_used_for_new_fit_or_selection': False,
            'all_control_predictions_frozen_before_new_scoring': True,
            'no_rag_control_uses_neighbors_hyde_qwen': False,
            'no_rag_control_does_not_read_train_target_donors': True,
            'uses_cif_volume_lattice_density_or_determinant_as_feature': False,
            'exposed_2000_are_exploratory': True,
            'additional_metadata_budget_control_added': True,
            'unknown_released_model_pretraining_exposure': 'cannot be ruled out by local audit',
            'independent_lockbox_completed': False,
            'publication_readiness': 'independent untouched validation remains unresolved',
            'neighbor_only_causality': 'not isolated: v4 also differs in Qwen flags, model/gating and donor features',
            'historical_6_87_percent_exact_replication': False},
        'provenance': {'protocol_sha256': sha256(output / 'protocol.json'),
            'prediction_lock_sha256': sha256(lock_path),
            'original_v4_full_statistics_sha256': protocol['original_v4_full_statistics_sha256'],
            'new_llm_calls': 0, 'new_embedding_calls': 0, 'downloads': 0,
            'statistical_note': 'CI95 are pointwise composition-cluster percentile intervals; '
                'Holm covers 24 reported tests, not prior architecture adaptation.'}}
    result_path = output / 'evaluation_full_statistics.json'
    save(result_path, report)
    save(output / 'evaluation_full_statistics.json.sha256.json', {
        'sha256': sha256(result_path), 'prediction_lock_sha256': sha256(lock_path),
        'protocol_sha256': sha256(output / 'protocol.json')})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publication', type=Path, default=DEFAULT_PUBLICATION)
    parser.add_argument('--v4', type=Path, default=DEFAULT_V4)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    publication, v4 = args.publication.resolve(), args.v4.resolve()
    output = safe_output(args.output, publication, v4)
    output.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter('error', InconsistentVersionWarning)
    with FileLock(str(output / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        print('[1/6] Verify frozen v4/source files; existing caches stay read-only.', flush=True)
        protocol, original = source_protocol(publication, v4, output)
        if args.report_only:
            result_path = output / 'evaluation_full_statistics.json'
            result_digest = read_json(output / 'evaluation_full_statistics.json.sha256.json')
            if (result_digest['sha256'] != sha256(result_path) or
                    result_digest['prediction_lock_sha256'] != sha256(output / 'all_predictions_frozen.json') or
                    result_digest['protocol_sha256'] != sha256(output / 'protocol.json')):
                raise ValueError('Completed advisor evaluation checksum changed.')
            report = read_json(result_path)
            verify(read_json(output / 'all_predictions_frozen.json')['artifacts'])
        else:
            print('[2/6] Strict untouched-candidate audit; never select using targets/errors.', flush=True)
            lockbox = audit_lockbox(publication, output / 'lockbox', v4)
            if lockbox.get('selected_ids') or lockbox.get('selected') or lockbox.get('selected_rows', 0):
                # This audited source was wholly screened before. An unexpected
                # nonempty selection indicates changed provenance, not permission
                # to label it untouched or invent cached predictions.
                raise ValueError('Unexpected unused IDs in the already screened source; review provenance before evaluating.')
            if lockbox.get('status') != 'unavailable_no_untouched_candidates':
                raise ValueError('Untouched-source audit is unresolved; do not manufacture independent validation.')
            print('[3/6] Fit no-RAG physics control on validation/guard only.', flush=True)
            validation, vy = development('validation', output)
            guard, gy = development('guard', output)
            control_dir = output / 'control'
            policy = fit_control(validation, vy, guard, gy, control_dir)
            verify_control(control_dir, policy)
            print('[4/6] Predict all 2000 controls, preserve existing v4, then lock.', flush=True)
            locked_predictions(publication, v4, output, protocol, policy, control_dir)
            print('[5/6] Paired composition-cluster statistics; per-contrast disk checkpoints.', flush=True)
            report = score(output, protocol, original, policy, lockbox)
        print('[6/6] Write advisor report and LaTeX tables, including unresolved findings.', flush=True)
        write_advisor_report(report, output, ROOT / 'FRIDAY_ADVISOR_REPORT.md')
        print('[complete]', output / 'evaluation_full_statistics.json', flush=True)
        print('[complete]', ROOT / 'FRIDAY_ADVISOR_REPORT.md', flush=True)
        print('[honesty] Existing inventory cannot establish an untouched lockbox; see report.', flush=True)


if __name__ == '__main__':
    main()
