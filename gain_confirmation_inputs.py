"""Freeze the pooled gain recipe and screen a fresh label-blind cohort.

Only model preparation and input screening are implemented here. No prospective
band-gap request, expert inference or scoring is permitted by these phases.
"""
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import argparse
import sqlite3
import json

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import gain_calibration_research as gain
import target_domain_gain_research as domain
import screen_router_prospective as screener
import aflow_rest_safe_router as archive
from expert_selection import policy as shared
from competence_selection.policy import baseline_weights
from v9_pure_equal_router.common import ROOT, read, save, sha, key, verify

OUT = ROOT/'results/real_research/fresh_gain_confirmation'
PRIOR = ROOT/'results/real_research/router_prospective_bandgap'
QUOTA = {'train_formula_seen': 600, 'train_formula_unseen': 600}
SEED = 'fresh-gain-confirmation-archive-order'
PRIMARY_CONTROLS = (*shared.EXPERTS, 'pooled_row_static', 'pooled_group_static',
                    'aflow_row_static', 'aflow_group_static', 'equal_mean')


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True))


def candidate_plan(b):
    prior = read(PRIOR/'candidate_plan.json')
    verify({str(archive.OUT/'archive_inventory.json'): prior['inventory_sha256'],
            str(archive.OUT/'input_checkpoints.sqlite3'): prior['rest_decisions_sha256']})
    with readonly(PRIOR/'input_checkpoints.sqlite3') as db:
        previous = [(p, json.loads(d)) for p, d in db.execute('select entry,data from decisions')]
    consumed = {p for p, _ in previous}
    remaining = sorted(set(prior['ordered_paths'])-consumed, key=lambda p: (key([SEED, p]), p))
    if len(remaining) < sum(QUOTA.values()):
        raise ValueError('Insufficient uninspected archive paths; no old inputs substituted.')
    return {**prior, 'ordered_paths': remaining,
            'excluded_paths': sorted(set(prior['excluded_paths']) | consumed),
            'legacy_ids': sorted(set(prior['legacy_ids']) | {d['mid'] for _, d in previous if d.get('mid')}),
            'development_ids': sorted(set(b['ids'].tolist())),
            'development_compositions': sorted(set(b['groups'].tolist())),
            'prior_screening_sha256': sha(PRIOR/'input_checkpoints.sqlite3'),
            'previously_inspected_paths_excluded': len(consumed)}


def verify_registration():
    status = read(OUT/'registration_status.json')
    if status['status'] != 'policy_and_candidate_order_frozen':
        raise ValueError('No frozen model and input order.')
    verify(status['artifacts'])
    protocol = read(OUT/'protocol.json'); verify(protocol['code_pins'])
    return protocol


def prepare():
    if (OUT/'registration_status.json').exists():
        verify_registration(); print('[frozen] Existing registration verified; no refit.', flush=True); return
    b, pins = gain.load_development()
    verify(read(domain.OUT/'score_commit.json')['artifacts'])
    verify(read(domain.OUT/'protocol.json')['pins'])
    af = shared.take(b, np.flatnonzero(b['domain'] == 'aflow'))
    plan = candidate_plan(b)  # no new archive request
    code_files = [Path(__file__).resolve(), Path(gain.__file__), Path(domain.__file__),
                  Path(screener.__file__), Path(archive.__file__), domain.OUT/'score_commit.json']
    protocol = {'question': 'Does frozen dynamic selection outperform every single expert and strong static mixtures on new AFLOW structures?',
                'target': 'band_gap', 'evaluation_design': 'prospective; new inputs and targets collected after model freeze',
                'test_quota': QUOTA, 'max_paths': len(plan['ordered_paths']), 'order_seed': SEED,
                'model_recipe': 'Pooled pairwise-gain model with AFLOW inner roles matched, additional MP groups split separately; same recipe as pooled control in matched development study.',
                'development_rows': len(b['y']), 'aflow_development_rows': len(af['y']),
                'primary_comparators': list(PRIMARY_CONTROLS),
                'primary_metric': 'MAE; all 1200 rows, equal seen/unseen strata.',
                'success_rule': 'Positive one-sided Bonferroni .05/11 composition-bootstrap lower bounds against all eleven non-dynamic controls, plus Holm paired cluster-swap p < .05.',
                'bootstrap_draws': 10000, 'randomization_draws': 10000,
                'secondary_comparators': ['Frozen linear-soft dynamic model'],
                'sample_size': '1200 fixed before new target access; larger than previous 400-row test; no guaranteed power or guaranteed superiority.',
                'eligibility': ['Exclude every path previously screened, including rejected candidates.',
                                'Exclude prior/development IDs and every development composition, including the opened 400 rows.',
                                'Use the full TRAIN registry only for seen/unseen input stratification.',
                                'Original input-only availability/geometry/structure/masked-text checks; never request Egap values.'],
                'target_access': False, 'refit_after_target_access': False,
                'future_stage_gate': 'Prediction and scoring code must be registered before prediction/target opening. This driver provides no label-opening phase.',
                'code_pins': {**pins, **{str(p.resolve()): sha(p) for p in code_files}}}
    registered = OUT/'protocol.json'
    if registered.exists() and read(registered) != protocol:
        raise ValueError('Partial registration differs; preserved for inspection.')
    if not registered.exists(): save(registered, protocol)
    context = key(protocol)
    path = OUT/'frozen_models.joblib'; receipt_path = OUT/'training_receipt.json'
    if path.exists():
        receipt = read(receipt_path)
        if receipt['context'] != context or receipt['model_sha256'] != sha(path):
            raise ValueError('Partial model provenance mismatch.')
    else:
        print('[prepare] Fitting fixed pooled recipe on exposed development rows; no new target access.', flush=True)
        _, parts = domain.paired_training_partitions(af, b)
        with patch.object(gain, 'split_three', lambda _: parts):
            candidate, metadata = gain.train(b)
        if not candidate.enabled:
            save(OUT/'development_guard_blocked.json', metadata)
            raise ValueError('Full-development guard rejected dynamic activation. Screening not started; inspect development_guard_blocked.json.')
        pooled_static = baseline_weights(b, 'band_gap')
        aflow_static = baseline_weights(af, 'band_gap')
        linear = shared.train(b, 'band_gap')
        bundle = {'candidate': candidate, 'linear_dynamic_control': linear,
                  'pooled_static': pooled_static, 'aflow_static': aflow_static,
                  'expert_order': list(shared.EXPERTS), 'protocol_sha256': sha(registered)}
        temporary = path.with_suffix('.tmp'); joblib.dump(bundle, temporary, compress=3); temporary.replace(path)
        save(receipt_path, {'context': context, 'model_sha256': sha(path), 'guard': metadata,
                            'new_test_targets_accessed': False})
    candidate_file = OUT/'candidate_plan.json'
    if candidate_file.exists() and read(candidate_file) != plan:
        raise ValueError('Fixed candidate order changed; preserved.')
    if not candidate_file.exists(): save(candidate_file, plan)
    verify(protocol['code_pins'])
    save(OUT/'registration_status.json', {'status': 'policy_and_candidate_order_frozen',
         'artifacts': {str(p): sha(p) for p in (registered, path, receipt_path, candidate_file)},
         'test_inputs_requested': False, 'test_labels_opened': False,
         'registered_candidate_paths': len(plan['ordered_paths']), 'quota': QUOTA})
    print('[frozen] Model, eleven static/expert controls and fresh candidate order locked. No new inputs or labels requested.', flush=True)


def screen(budget):
    protocol = verify_registration()
    if any((OUT/p).exists() for p in ('final_labels_opened.json', 'sealed_targets', 'evaluation.json')):
        raise ValueError('Target access already occurred; input screening cannot restart.')
    # The original input-screening implementation stays byte-for-byte intact.
    with FileLock(str(archive.PRIOR/'study.lock'), timeout=0), FileLock(str(archive.OUT/'study.lock'), timeout=0):
        with patch.object(screener, 'OUT', OUT), patch.object(screener, 'QUOTA', protocol['test_quota']):
            screener.screen(budget if budget > 0 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('prepare', 'screen', 'status'))
    ap.add_argument('--max-new-entries', type=int, default=0)
    args = ap.parse_args()
    if args.max_new_entries < 0: raise ValueError('Negative screening budget.')
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        if args.phase == 'prepare': prepare()
        elif args.phase == 'screen': screen(args.max_new_entries)
        else:
            frozen = (OUT/'registration_status.json').exists()
            if frozen: verify_registration()
            print(json.dumps({'frozen_registration_verified': frozen,
                  'screen': read(OUT/'input_screen_status.json') if (OUT/'input_screen_status.json').exists() else None,
                  'new_targets_opened': (OUT/'final_labels_opened.json').exists()}, indent=2))


if __name__ == '__main__':
    try: main()
    except archive.ArchiveUnavailable as exc:
        print('[transport paused; checkpoints retained]', exc, flush=True)
        raise SystemExit(75)
