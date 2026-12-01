"""Read-only audit of development, prospective model/prediction locks and progress."""
from contextlib import closing
import json
import sqlite3

from verify_expert_selection import ROOT, read, sha, verify


def main():
    development = ROOT/'results/real_research/source_guarded_competence'
    p = read(development/'protocol.json')
    verify(p['pins']); verify(read(development/'score_commit.json')['artifacts'])
    folds = 0
    for target_lock in development.glob('*/all_predictions_frozen.json'):
        target = read(target_lock); verify(target['artifacts'])
        for path in target['artifacts']:
            verify(read(path)['artifacts'])
            folds += 1
    result = read(development/'evaluation.json')
    if result['status'] != 'completed_retrospective' or result['protocol_sha256'] != sha(development/'protocol.json'):
        raise ValueError('Invalid development result provenance.')
    summary = {'development_status': 'verified', 'development_source_hashes': len(p['pins']),
               'development_fold_locks': folds}
    out = ROOT/'results/real_research/prospective_expert_comparison'
    blind = ROOT/'results/real_research/router_prospective_bandgap'
    model = out/'model_lock.json'
    if model.exists():
        verify(read(model)['artifacts']); verify(read(out/'protocol.json')['pins'])
    lock = out/'final_prediction_lock.json'
    if lock.exists():
        verify(read(lock)['artifacts'])
    labels = (blind/'final_labels_opened.json').exists()
    if labels:
        if not lock.exists() or not (out/'pre_label_commit.json').exists():
            raise ValueError('Prospective labels were opened without the new prediction commitment.')
        access = read(out/'pre_label_commit.json')
        if access['prediction_lock_sha256'] != sha(lock):
            raise ValueError('Prospective access commitment mismatch.')
    committed = (out/'score_commit.json').exists()
    if committed:
        receipt = read(out/'score_commit.json')
        verify(receipt['artifacts']); verify(receipt['target_checkpoints'])
    progress = {'real_hypotheses_cached': 0, 'baseline_rows': {}, 'expert_batch_checkpoints': 0,
                'target_checkpoint_files': len(list((blind/'sealed_targets').glob('*.json')))}
    hypotheses = blind/'inference/masked_hyde.sqlite3'
    if hypotheses.exists():
        with closing(sqlite3.connect(hypotheses.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)) as db:
            names = {n for (n,) in db.execute("select name from sqlite_master where type='table'")}
            if 'responses' in names:
                progress['real_hypotheses_cached'] = db.execute('select count(*) from responses').fetchone()[0]
    for path in (blind/'inference/baseline_refresh/final').glob('*.jsonl'):
        with path.open(encoding='utf-8') as f:
            progress['baseline_rows'][path.stem] = sum(bool(line.strip()) for line in f)
    progress['expert_batch_checkpoints'] = len(list((blind/'inference/rows/final').glob('*.json')))
    summary['prospective'] = {'model_locked_verified': model.exists(), 'predictions_locked_verified': lock.exists(),
                              'labels_opened': labels, 'score_commit_verified': committed, **progress}
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
