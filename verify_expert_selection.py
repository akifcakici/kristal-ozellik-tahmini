"""Read-only verification of the complete study and its full prediction chain."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/real_research/dynamic_expert_selection'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def verify(mapping):
    for path, expected in mapping.items():
        if sha(path) != expected:
            raise ValueError('Artifact checksum mismatch: '+str(path))


def main():
    protocol = read(OUT/'protocol.json')
    verify(protocol['pins'])
    commit = read(OUT/'score_commit.json')
    expected_context = hashlib.sha256(json.dumps(protocol, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if commit['context'] != expected_context:
        raise ValueError('Commit context differs from the registered protocol.')
    verify(commit['artifacts'])
    folds = 0
    for panel in OUT.glob('*/all_predictions_frozen.json'):
        receipt = read(panel)
        if receipt['context'] != expected_context:
            raise ValueError('Panel context mismatch.')
        verify(receipt['artifacts'])
        for fold in receipt['artifacts']:
            lock = read(fold)
            if lock['context'] != expected_context or lock['held_labels_used_for_selection'] is not False:
                raise ValueError('Invalid prediction provenance.')
            verify(lock['artifacts'])
            folds += 1
    evaluation = read(OUT/'evaluation.json')
    if evaluation['protocol_sha256'] != sha(OUT/'protocol.json'):
        raise ValueError('Evaluation protocol mismatch.')
    if evaluation['status'] != 'completed_retrospective' or evaluation['prospective_targets_accessed'] is not False:
        raise ValueError('Unexpected evaluation status.')
    print(json.dumps({'status': 'verified', 'evaluation_design': evaluation['evaluation_design'],
                      'source_hashes_verified': len(protocol['pins']), 'fold_locks_verified': folds,
                      'panels': {t: len(p) for t, p in evaluation['targets'].items()},
                      'prospective_targets_accessed': False}, indent=2))


if __name__ == '__main__':
    main()
