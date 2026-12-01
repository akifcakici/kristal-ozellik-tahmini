"""Post-score descriptive audit; never refit, reselect or rewrite evaluations."""
from collections import Counter
from contextlib import closing
import csv
import sqlite3

import numpy as np

from verify_expert_selection import ROOT, read, sha, verify
from v9_pure_equal_router.common import key, save

OUT = ROOT/'results/real_research/prospective_expert_comparison'
BLIND = ROOT/'results/real_research/router_prospective_bandgap'


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True))


def main():
    commit = read(OUT/'score_commit.json')
    verify(commit['artifacts']); verify(commit['target_checkpoints'])
    protocol = read(OUT/'protocol.json'); verify(protocol['pins'])
    evaluation = read(OUT/'evaluation.json')
    screening = read(BLIND/'input_screen_started.json')
    verify(screening['reference_sha256'])
    plan = read(BLIND/'cohorts_blind.json'); rows = plan['cohorts']['final']
    if plan['screening_sha256'] != sha(BLIND/'input_screen_started.json') or plan['cohorts_key'] != key(plan['cohorts']):
        raise ValueError('Input screening lock mismatch.')
    candidate_plan = read(BLIND/'candidate_plan.json')
    with readonly(BLIND/'input_checkpoints.sqlite3') as db:
        decisions = [(entry, __import__('json').loads(raw)) for entry, raw in db.execute('select entry,data from decisions order by rowid')]
    if [e for e, _ in decisions] != candidate_plan['ordered_paths'][:len(decisions)]:
        raise ValueError('Registered candidate order was changed.')
    accepted = [d for _, d in decisions if d.get('accepted')]
    if accepted != rows:
        raise ValueError('Accepted blind cohort differs from screening decisions.')
    train_audit = ROOT/'results/real_research/fair_router_v6/selected_structure_audit.sqlite3'
    with readonly(train_audit) as db:
        train = list(db.execute('select mid,comp from structures where owner=?', ('v6_train',)))
    train_ids, train_groups = {i for i, _ in train}, {g for _, g in train}
    if len(train_ids) != 125098:
        raise ValueError('Full TRAIN registry row count changed.')
    inferred = Counter('train_formula_seen' if r['source_group'] in train_groups else 'train_formula_unseen' for r in rows)
    registered = Counter(r['stratum'] for r in rows)
    if inferred != registered or dict(inferred) != {'train_formula_seen': 200, 'train_formula_unseen': 200}:
        raise ValueError('Seen/unseen strata do not match the full TRAIN registry.')
    candidate_ids = {r['mid'] for r in rows}
    forbidden = set(candidate_plan['legacy_ids']) | set(candidate_plan['development_ids'])
    composition_overlap = {r['source_group'] for r in rows} & set(candidate_plan['development_compositions'])
    if candidate_ids & (train_ids | forbidden) or composition_overlap:
        raise ValueError('TRAIN/development/prior identity or development composition overlap.')
    with readonly(BLIND/'structure_audit.sqlite3') as db:
        final_count = db.execute("select count(*) from structures where owner='prospective'").fetchone()[0]
        exact_reference = db.execute("""select count(distinct q.mid) from structures q join structures r on q.cif_hash=r.cif_hash
                                      where q.owner='prospective' and r.owner!='prospective'""").fetchone()[0]
        equivalent = db.execute("""select count(*) from comparisons c join structures q on q.cif_hash=c.a
                                 where q.owner='prospective' and c.result=1""").fetchone()[0]
        errors = db.execute("select count(*) from structures where owner='prospective' and error is not null and error!=''").fetchone()[0]
    if final_count != 400 or exact_reference or equivalent or errors:
        raise ValueError('Cached structural eligibility audit failed.')
    with np.load(OUT/'final_predictions.npz', allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    names = read(OUT/'final_prediction_lock.json')['methods']; index = {k: i for i, k in enumerate(names)}
    y = np.array([read(BLIND/'sealed_targets'/(mid.split(':', 1)[1]+'.json'))['band_gap'] for mid in p['ids']])
    baseline = p['predictions'][:, index['best_single']]
    chosen = p['predictions'][:, index['selected']]
    active = p['active']; delta = abs(y-baseline)-abs(y-chosen)
    if not np.allclose(chosen[~active], baseline[~active], rtol=0, atol=1e-12):
        raise ValueError('Inactive prospective rows differ from their frozen fallback.')
    route = {'active': int(active.sum()), 'inactive': int((~active).sum()),
             'improved': int((active & (delta > 1e-10)).sum()),
             'worsened': int((active & (delta < -1e-10)).sum()),
             'tied': int((active & (abs(delta) <= 1e-10)).sum()),
             'mean_active_loss_reduction': float(delta[active].mean()) if active.any() else None,
             'active_expert_counts': dict(zip(protocol['expert_order'] if 'expert_order' in protocol else
                                             ('llmprop', 'vector', 'hybrid', 'graph', 'hyde', 'structured'),
                                             np.bincount(p['weights'][active].argmax(axis=1), minlength=6).astype(int).tolist()))}
    result = {'scope': 'Post-score descriptive audit only; no model/threshold/cohort changes.',
              'evaluation_sha256': sha(OUT/'evaluation.json'), 'screening_target_access': screening['target_access'],
              'candidate_order_verified': True, 'screened': len(decisions), 'accepted': len(accepted),
              'unique_ids': len(candidate_ids), 'unique_masked_descriptions': len({r['packet']['masked_description'] for r in rows}),
              'composition_groups': len({r['source_group'] for r in rows}), 'train_rows_verified': len(train_ids),
              'strata_verified_against_full_train': dict(inferred), 'train_identity_overlap': 0,
              'development_identity_overlap': 0, 'development_composition_overlap': 0,
              'exact_cif_reference_matches': exact_reference, 'cached_positive_final_structure_matches': equivalent,
              'structural_check_scope': 'Read-only checks of the preserved screening database; StructureMatcher was not rerun.',
              'route_audit': route, 'primary_success': evaluation['primary_success']}
    path = OUT/'post_score_audit.json'
    if path.exists() and read(path) != result:
        raise ValueError('Prior post-score audit changed; preserved.')
    if not path.exists():
        save(path, result)
    table = OUT/'all_methods.csv'
    with table.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['method', 'MAE', 'RMSE', 'R2', 'MedAE'])
        w.writeheader()
        for name, values in evaluation['result']['metrics'].items():
            w.writerow({'method': name, **values})
    files = [path, table, OUT/'score_commit.json', BLIND/'input_screen_started.json',
             BLIND/'input_checkpoints.sqlite3', BLIND/'structure_audit.sqlite3', __file__]
    save(OUT/'post_score_audit_commit.json', {'artifacts': {str(p): sha(p) for p in files}})
    print(__import__('json').dumps(result, indent=2))


if __name__ == '__main__':
    main()
